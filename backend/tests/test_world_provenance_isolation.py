"""End-to-end integration tests for Codex R3 world provenance isolation fixes:

- P1-R3-04: `WorldService.delete_world()` (and `import_world_pack` overwrite) atomically purges
  deleted-world `window_bridge_summary:*` rows, bumps `window_bridge_invgen:*` & in-memory
  invalidation gen, cleans world-owned timeline rows without touching shared phone DMs or other
  worlds, and prevents ghost summaries or history from reappearing on same-ID world recreation.
- P2-R3-02 (DirectedSceneService): Direct-SQL `_persist()` writes stamp immutable `world_id`
  and `world_created_at` onto `phone:peer:*`, in-person turns, and directed reports so messages
  keep authoritative provenance even after `directed_scenes` rows are deleted.
- P2-R3-02 (BackstageService): Direct-SQL `maybe_run_backstage_theater()` writes resolve
  `rooms JOIN town_places` (falling back to `active_world_id`) and stamp immutable `world_id`
  and `world_created_at` onto every persisted backstage message.

All database & service paths run against real SQLite + real migrations + real services.
External LLM and Push dispatchers are explicitly marked `[STUB: LLM]` / `[STUB: Push]`.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable
from zoneinfo import ZoneInfo

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from httpx import ASGITransport, AsyncClient

from app.api import characters as characters_api
from app.api.chat import _compute_phone_unread_stats, _load_phone_read_cursors
from app.auth.service import AuthService
from app.chat.timeline_service import TimelineService
from app.chat.turn_orchestrator import TurnOrchestrator
from app.chat.window_summary import (
    WindowBridgeSummaryService,
    bridge_summary_config_key,
    filter_messages_by_world_provenance,
    get_mem_invalidation_gen,
    read_bridge_invalidation_gen,
)
from app.config import AppError, Settings
from app.db.crypto import SecretManager
from app.db.database import (
    Database,
    TIMELINE_SEQ_HWM_CONFIG_KEY,
    bump_world_switch_generation,
    get_world_switch_generation,
    utc_now_iso,
)
from app.db.migrations import BUILTIN_TIDE_TOWN_WORLD_ID, SCHEMA_VERSION, run_migrations
from app.image_gen import chat_image as chat_image_mod
from app.image_gen.chat_image import (
    compose_image_prompt_with_chat_main,
    generate_image_for_message,
)
from app.image_gen.service import ImageGenService
from app.image_gen.types import GeneratedImageBytes, ImageGenRequest, ImageGenResult
from app.llm.client import LLMClient, LLMResult
from app.llm.decision_client import DecisionAnswer, DecisionResult
from app.llm.wire_inspector import WireInspector
from app.prompt.composer import PromptComposer
from app.runtime import AppContainer
from app.world.backstage_service import BackstageService
from app.world.directed_scene_service import DirectedSceneService
from app.world.world_service import (
    WORLD_PACK_FORMAT,
    WORLD_PACK_SCHEMA_VERSION,
    WorldService,
)

TZ = ZoneInfo("Asia/Shanghai")


# ---------------------------------------------------------------------------
# Explicit External Stubs ([STUB: LLM / Push])
# ---------------------------------------------------------------------------


class _StubBridgeLLM:
    """[STUB: LLM] Captures prompts & returns deterministic summaries (with optional pause hook)."""

    def __init__(
        self,
        responses: list[str],
        *,
        on_call: Any = None,
    ) -> None:
        self._responses = list(responses)
        self._on_call = on_call
        self.calls: list[dict[str, Any]] = []

    async def complete(self, **kwargs: Any) -> LLMResult:
        self.calls.append(kwargs)
        call_num = len(self.calls)
        if self._on_call is not None:
            res = self._on_call(kwargs, call_num)
            if asyncio.iscoroutine(res):
                await res
        idx = min(call_num - 1, len(self._responses) - 1)
        return LLMResult(
            content=self._responses[idx],
            thought_content="",
            raw_reasoning="",
            trace_id=f"tr_bridge_{call_num}",
            provider_id="stub_prov",
            model_id="stub_model",
        )


class _StubDirectedLLM:
    """[STUB: LLM] Deterministic peer-dialogue, intent, and report narrator stub for DirectedSceneService."""

    def __init__(self, *, report_text: str | None = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self._report_text = report_text or "我刚刚帮你问过苏晴了，她说会在星塔大厅等你。"

    async def resolve_route(self, purpose: str) -> Any:
        return SimpleNamespace(purpose=purpose)

    async def complete(self, **kwargs: Any) -> LLMResult:
        self.calls.append(kwargs)
        call_num = len(self.calls)
        source = str((kwargs.get("manifest") or {}).get("source") or "")
        cid = str(kwargs.get("character_id") or "")
        if source == "directed_scene_intent":
            payload: dict[str, Any] = {
                "directed": True,
                "confidence": 0.95,
                "initiator_id": "char_a",
                "target_id": "char_b",
                "transport": "phone",
                "destination_room_id": None,
                "wake_target": False,
            }
        elif source == "directed_scene_report_narrate":
            payload = {
                "content": self._report_text,
            }
        elif cid == "char_a":
            payload = {
                "thought": "先转达一下消息",
                "content": "苏晴，你在星塔这边忙完没？",
                "continue": True,
            }
        else:
            payload = {
                "thought": "回复对方",
                "content": "刚忙完，我等会儿就在星塔大厅见面。",
                "continue": False,
            }
        return LLMResult(
            content=json.dumps(payload, ensure_ascii=False),
            thought_content="",
            raw_reasoning="",
            trace_id=f"tr_dir_{call_num}",
            provider_id="stub_prov",
            model_id="stub_model",
        )


class _StubDecisionClient:
    """[STUB: Decision] Captures state & answers directed-scene intent questions deterministically."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def has_active_decision_route(self, purpose: str = "decision_default") -> bool:
        return True

    async def decide(self, **kwargs: Any) -> DecisionResult:
        self.calls.append(kwargs)
        answers = {
            "is_delegation": DecisionAnswer(type="choice", choice="yes", confidence=0.95),
            "target_id": DecisionAnswer(type="choice", choice="char_b", confidence=0.95),
            "transport": DecisionAnswer(type="choice", choice="phone", confidence=0.92),
            "wake_target": DecisionAnswer(type="choice", choice="no", confidence=0.95),
            "initiator_id": DecisionAnswer(type="choice", choice="char_a", confidence=0.95),
        }
        requested = kwargs.get("questions") or {}
        return DecisionResult(
            answers={k: v for k, v in answers.items() if k in requested},
            model_id="stub-decision",
            provider_id="stub-dec-prov",
            protocol="decision_systemone",
            trace_id=f"tr_dec_{len(self.calls)}",
        )


class _StubBackstageLLM:
    """[STUB: LLM] Deterministic backstage theater JSON turn generator with optional mid-call hook."""

    def __init__(self, turns: list[dict[str, str]], *, on_call: Any = None) -> None:
        self._turns = list(turns)
        self._on_call = on_call
        self.calls: list[dict[str, Any]] = []

    async def complete(self, **kwargs: Any) -> LLMResult:
        self.calls.append(kwargs)
        if self._on_call is not None:
            res = self._on_call(kwargs, len(self.calls))
            if asyncio.iscoroutine(res):
                await res
        return LLMResult(
            content=json.dumps({"turns": self._turns}, ensure_ascii=False),
            thought_content="",
            raw_reasoning="",
            trace_id=f"tr_bs_{len(self.calls)}",
            provider_id="stub_prov",
            model_id="stub_model",
        )


class _StubPushDispatcher:
    """[STUB: Push] Records push notifications without network I/O."""

    def __init__(self) -> None:
        self.dispatches: list[dict[str, Any]] = []

    async def dispatch(self, **kwargs: Any) -> SimpleNamespace:
        self.dispatches.append(kwargs)
        return SimpleNamespace(ok=True, delivery_channel="native_ws", error=None)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_world_pack(
    world_id: str,
    *,
    name: str,
    place_id: str,
    room_id: str,
    room_name: str,
    bedroom_a_id: str,
    bedroom_b_id: str,
    visual_style_prompt: str = "",
) -> dict[str, Any]:
    world_meta: dict[str, Any] = {
        "id": world_id,
        "name": name,
        "badge_char": name[0],
        "subtitle": f"{name}测试世界",
        "genre_style": "slice_of_life",
        "theme_key": "warm_paper",
        "world_prompt": f"这是{name}的独立世界设定。",
        "home_place_id": place_id,
        "default_spawn_room_id": room_id,
        "user_bedroom_room_id": bedroom_a_id,
    }
    if visual_style_prompt:
        world_meta["visual_style_prompt"] = visual_style_prompt
    return {
        "format": WORLD_PACK_FORMAT,
        "schema_version": WORLD_PACK_SCHEMA_VERSION,
        "world": world_meta,
        "places": [
            {
                "id": place_id,
                "name": f"{name}主建筑",
                "category": "residential",
                "floors": [{"id": "1f", "name": "一层", "sort_order": 1}],
                "rooms": [
                    {
                        "id": room_id,
                        "floor_id": "1f",
                        "name": room_name,
                        "room_role": "living",
                    },
                    {
                        "id": bedroom_a_id,
                        "floor_id": "1f",
                        "name": f"{name}卧室A",
                        "room_role": "char_bedroom",
                    },
                    {
                        "id": bedroom_b_id,
                        "floor_id": "1f",
                        "name": f"{name}卧室B",
                        "room_role": "char_bedroom",
                    },
                ],
            }
        ],
    }


async def _init_db_and_chars(tmp_path: Path) -> tuple[Database, Settings]:
    settings = Settings(
        data_dir=tmp_path / "data",
        admin_password="ProvenanceTestPassword!2026",
    )
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    await run_migrations(db)

    now = utc_now_iso()
    async with db.write_transaction() as conn:
        await conn.execute(
            """
            INSERT INTO characters
              (id, name, short_bio, persona_text, default_routine_json, sort_order, enabled, created_at, updated_at)
            VALUES
              ('char_a', '林小晚', '细心室友', '林小晚温柔自然。', '{"wake_hour":7,"sleep_hour":23,"bedroom_room_id":"home_char_a_bedroom"}', 1, 1, ?, ?),
              ('char_b', '苏晴', '安静室友', '苏晴冷静温和。', '{"wake_hour":7,"sleep_hour":23,"bedroom_room_id":"home_char_b_bedroom"}', 2, 1, ?, ?)
            """,
            (now, now, now, now),
        )
        await conn.execute(
            """
            INSERT INTO character_states
              (character_id, room_id, activity_text, activity_basis, sleep_state, mood_updated_at, updated_at)
            VALUES
              ('char_a', 'home_living', '整理画册', 'planned', 'awake', ?, ?),
              ('char_b', 'home_living', '泡热茶', 'planned', 'awake', ?, ?)
            """,
            (now, now, now, now),
        )
    return db, settings


async def _set_window_anchor(db: Database, character_id: str, anchor_seq: int) -> None:
    now = utc_now_iso()
    await db.execute_write(
        """
        INSERT INTO character_window_anchors (character_id, anchor_seq, updated_at)
        VALUES (?, ?, ?)
        ON CONFLICT(character_id) DO UPDATE SET
          anchor_seq = excluded.anchor_seq,
          updated_at = excluded.updated_at
        """,
        (character_id, int(anchor_seq), now),
    )


# ===========================================================================
# 1. P1-R3-04: delete_world() purges bridge summaries & prevents ghost reuse
# ===========================================================================


@pytest.mark.asyncio
async def test_p1_r3_04_delete_world_purges_bridge_summaries_and_blocks_same_id_ghost_reuse(
    tmp_path: Path,
) -> None:
    """Deleting world_a purges its bridge summaries/invgen & world messages so same-ID recreation never revives them."""
    db, settings = await _init_db_and_chars(tmp_path)
    try:
        world_svc = WorldService(db=db, settings=settings)
        timeline = TimelineService(db=db, settings=settings)
        bridge_llm = _StubBridgeLLM(
            [
                "林小晚在旧世界里偷偷记下 SECRET_WORLD_A_DIARY_TOKEN_9911。",
                "苏晴在世界B里保存了 SURVIVING_WORLD_B_SUMMARY_7722。",
                "林小晚在全新重建的世界里重新打招呼。",
            ]
        )
        bridge_svc = WindowBridgeSummaryService(db=db, llm_client=bridge_llm)

        # 1. Import & activate World A (id='world_a') and World B (id='world_b')
        pack_a_v1 = _make_world_pack(
            "world_a",
            name="旧雾港",
            place_id="port_house",
            room_id="port_living",
            room_name="雾港客厅",
            bedroom_a_id="port_bed_a",
            bedroom_b_id="port_bed_b",
        )
        pack_b = _make_world_pack(
            "world_b",
            name="晴风谷",
            place_id="valley_lodge",
            room_id="valley_living",
            room_name="山谷木屋",
            bedroom_a_id="valley_bed_a",
            bedroom_b_id="valley_bed_b",
        )
        await world_svc.import_world_pack(pack_a_v1, activate=True)
        await world_svc.import_world_pack(pack_b, activate=False)

        # Persist World A messages + shared untagged DM
        m_a1 = await timeline.append_message(
            channel="in_person",
            room_key="room:port_living",
            room_id="port_living",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="旧雾港里的暗号是 SECRET_WORLD_A_DIARY_TOKEN_9911。",
        )
        m_a2 = await timeline.append_message(
            channel="in_person",
            room_key="room:port_living",
            room_id="port_living",
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="我记牢这个旧雾港暗号了。",
        )
        m_a_anchor = await timeline.append_message(
            channel="in_person",
            room_key="room:port_living",
            room_id="port_living",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="旧雾港的新话题。",
        )
        m_a_report = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            room_id=None,
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="旧雾港的定向私密汇报。",
            metadata={"directed_scene_id": "scene_old_a", "directed_report": True, "world_id": "world_a"},
        )
        m_shared_dm = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            room_id=None,
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="SHARED_DM_MUST_SURVIVE",
        )

        # Generate real World A bridge summary for char_a
        await _set_window_anchor(db, "char_a", m_a_anchor["seq"])
        sum_a = await bridge_svc.compress_evicted_messages(
            character_id="char_a",
            character_name="林小晚",
            evicted_messages=[m_a1, m_a2],
            new_anchor_seq=m_a_anchor["seq"],
            active_world_id="world_a",
        )
        assert sum_a is not None
        assert "SECRET_WORLD_A_DIARY_TOKEN_9911" in sum_a.summary
        assert sum_a.world_id == "world_a"

        # 2. Switch to World B, create World B room message & World B bridge summary for char_b
        await world_svc.activate_world("world_b")
        m_b1 = await timeline.append_message(
            channel="in_person",
            room_key="room:valley_living",
            room_id="valley_living",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_b"],
            content="WORLD_B_ROOM_MUST_SURVIVE",
        )
        m_b_anchor = await timeline.append_message(
            channel="in_person",
            room_key="room:valley_living",
            room_id="valley_living",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_b"],
            content="世界B的后续窗口。",
        )
        await _set_window_anchor(db, "char_b", m_b_anchor["seq"])
        sum_b = await bridge_svc.compress_evicted_messages(
            character_id="char_b",
            character_name="苏晴",
            evicted_messages=[m_b1],
            new_anchor_seq=m_b_anchor["seq"],
            active_world_id="world_b",
        )
        assert sum_b is not None
        assert "SURVIVING_WORLD_B_SUMMARY_7722" in sum_b.summary
        assert sum_b.world_id == "world_b"

        inv_gen_a_before = await read_bridge_invalidation_gen(db, "char_a")
        mem_gen_a_before = get_mem_invalidation_gen("char_a")

        # 3. Call real WorldService.delete_world("world_a")
        del_res = await world_svc.delete_world("world_a")
        assert del_res == {"deleted": True, "id": "world_a"}

        # Verify world_a summary is gone, invgen + mem_gen bumped, world_b summary & shared DM intact
        assert await db.fetchone(
            "SELECT 1 FROM system_config WHERE key = ?",
            (bridge_summary_config_key("char_a"),),
        ) is None
        assert await read_bridge_invalidation_gen(db, "char_a") > inv_gen_a_before
        assert get_mem_invalidation_gen("char_a") > mem_gen_a_before

        surviving_b = await bridge_svc.get_valid_summary(
            "char_b",
            active_world_id="world_b",
            current_window_first_seq=m_b_anchor["seq"],
        )
        assert surviving_b is not None
        assert "SURVIVING_WORLD_B_SUMMARY_7722" in surviving_b.summary

        # Old World A timeline messages cleaned; shared DM & World B messages preserved
        assert await timeline.get_message(m_a1["id"]) is None
        assert await timeline.get_message(m_a2["id"]) is None
        assert await timeline.get_message(m_a_report["id"]) is None
        assert await timeline.get_message(m_shared_dm["id"]) is not None
        assert await timeline.get_message(m_b1["id"]) is not None

        # 4. Recreate a brand-new world using the EXACT SAME ID "world_a" and activate it
        pack_a_v2 = _make_world_pack(
            "world_a",
            name="全新星海站",
            place_id="star_station",
            room_id="star_deck",
            room_name="观测甲板",
            bedroom_a_id="star_bed_a",
            bedroom_b_id="star_bed_b",
        )
        await world_svc.import_world_pack(pack_a_v2, activate=True)

        # (a) get_valid_summary MUST NOT inject the deleted world's summary
        ghost_check = await bridge_svc.get_valid_summary(
            "char_a",
            active_world_id="world_a",
            current_window_first_seq=None,
        )
        assert ghost_check is None

        # (b) Subsequent compression in recreated "world_a" MUST NOT merge old secret summary
        m_new1 = await timeline.append_message(
            channel="in_person",
            room_key="room:star_deck",
            room_id="star_deck",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="全新星海站的开场问候。",
        )
        m_new_anchor = await timeline.append_message(
            channel="in_person",
            room_key="room:star_deck",
            room_id="star_deck",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="全新星海站的新一轮。",
        )
        await _set_window_anchor(db, "char_a", m_new_anchor["seq"])
        calls_before = len(bridge_llm.calls)
        sum_a_new = await bridge_svc.compress_evicted_messages(
            character_id="char_a",
            character_name="林小晚",
            evicted_messages=[m_new1],
            new_anchor_seq=m_new_anchor["seq"],
            active_world_id="world_a",
        )
        assert sum_a_new is not None
        assert sum_a_new.revision == 1
        assert len(bridge_llm.calls) == calls_before + 1
        last_call = bridge_llm.calls[-1]
        sent_text = last_call["system_prompt"] + "\n" + "\n".join(
            str(m.get("content") or "") for m in last_call["messages"]
        )
        assert "SECRET_WORLD_A_DIARY_TOKEN_9911" not in sent_text

        # (c) History in recreated "world_a" has no old world messages and keeps shared DM
        hist = await timeline.get_visible_history_for_character(
            "char_a",
            active_world_id="world_a",
            dry_run=True,
        )
        hist_contents = [m["content"] for m in hist]
        assert not any("SECRET_WORLD_A_DIARY_TOKEN_9911" in c for c in hist_contents)
        assert not any("旧雾港" in c for c in hist_contents)
        assert "全新星海站的新一轮。" in hist_contents
    finally:
        await bridge_svc.shutdown()
        await db.close()


@pytest.mark.asyncio
async def test_p1_r3_04_overwrite_import_and_in_flight_delete_world_fence(
    tmp_path: Path,
) -> None:
    """Overwrite import purges old world summaries; delete_world blocks in-flight compression via invgen."""
    db, settings = await _init_db_and_chars(tmp_path)
    try:
        world_svc = WorldService(db=db, settings=settings)
        timeline = TimelineService(db=db, settings=settings)

        # Part A: Overwrite import purges stale bridge summary for the overwritten world
        pack_ow_v1 = _make_world_pack(
            "world_ow",
            name="旧覆盖世界",
            place_id="ow_p1",
            room_id="ow_room1",
            room_name="旧大厅",
            bedroom_a_id="ow_bed_a1",
            bedroom_b_id="ow_bed_b1",
        )
        await world_svc.import_world_pack(pack_ow_v1, activate=True)
        m_ow1 = await timeline.append_message(
            channel="in_person",
            room_key="room:ow_room1",
            room_id="ow_room1",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="旧版本机密 OVERWRITE_OLD_SECRET_4455。",
        )
        m_ow_anchor = await timeline.append_message(
            channel="in_person",
            room_key="room:ow_room1",
            room_id="ow_room1",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="旧版本后续。",
        )
        await _set_window_anchor(db, "char_a", m_ow_anchor["seq"])
        llm_ow = _StubBridgeLLM(["林小晚记得旧版本机密 OVERWRITE_OLD_SECRET_4455。"])
        bridge_ow = WindowBridgeSummaryService(db=db, llm_client=llm_ow)
        created_ow = await bridge_ow.compress_evicted_messages(
            character_id="char_a",
            character_name="林小晚",
            evicted_messages=[m_ow1],
            new_anchor_seq=m_ow_anchor["seq"],
            active_world_id="world_ow",
        )
        assert created_ow is not None

        inv_before_ow = await read_bridge_invalidation_gen(db, "char_a")
        pack_ow_v2 = _make_world_pack(
            "world_ow",
            name="新覆盖世界",
            place_id="ow_p2",
            room_id="ow_room2",
            room_name="新大厅",
            bedroom_a_id="ow_bed_a2",
            bedroom_b_id="ow_bed_b2",
        )
        await world_svc.import_world_pack(pack_ow_v2, overwrite_world_id="world_ow", activate=False)
        assert await read_bridge_invalidation_gen(db, "char_a") > inv_before_ow
        assert await bridge_ow.get_valid_summary(
            "char_a",
            active_world_id="world_ow",
            current_window_first_seq=None,
        ) is None

        # Part B: In-flight compression during delete_world is fenced even when world_svc has no bridge ref
        pack_race = _make_world_pack(
            "world_race",
            name="竞态世界",
            place_id="race_p",
            room_id="race_living",
            room_name="竞态客厅",
            bedroom_a_id="race_bed_a",
            bedroom_b_id="race_bed_b",
        )
        await world_svc.import_world_pack(pack_race, activate=True)
        m_r1 = await timeline.append_message(
            channel="in_person",
            room_key="room:race_living",
            room_id="race_living",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="竞态期间不应落盘的秘密 RACE_SECRET_8899。",
        )
        m_r_anchor = await timeline.append_message(
            channel="in_person",
            room_key="room:race_living",
            room_id="race_living",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="竞态后续。",
        )
        await _set_window_anchor(db, "char_a", m_r_anchor["seq"])

        llm_entered = asyncio.Event()
        release_llm = asyncio.Event()

        async def _pause_llm(_kwargs: dict[str, Any], _call_num: int) -> None:
            llm_entered.set()
            await release_llm.wait()

        llm_race = _StubBridgeLLM(
            ["竞态摘要 RACE_SECRET_8899。"],
            on_call=_pause_llm,
        )
        bridge_race = WindowBridgeSummaryService(db=db, llm_client=llm_race)
        inflight = asyncio.create_task(
            bridge_race.compress_evicted_messages(
                character_id="char_a",
                character_name="林小晚",
                evicted_messages=[m_r1],
                new_anchor_seq=m_r_anchor["seq"],
                active_world_id="world_race",
            )
        )
        await asyncio.wait_for(llm_entered.wait(), timeout=5.0)

        # Switch away and delete world_race while compression is mid-LLM (world_svc has no bridge_race reference)
        await world_svc.activate_world(BUILTIN_TIDE_TOWN_WORLD_ID)
        await world_svc.delete_world("world_race")
        release_llm.set()
        race_result = await asyncio.wait_for(inflight, timeout=5.0)
        assert race_result is None
        assert await db.fetchone(
            "SELECT 1 FROM system_config WHERE key = ?",
            (bridge_summary_config_key("char_a"),),
        ) is None

        await bridge_ow.shutdown()
        await bridge_race.shutdown()
    finally:
        await db.close()


# ===========================================================================
# 2. P2-R3-02 (DirectedSceneService): Immutable world_id & world_created_at
# ===========================================================================


@pytest.mark.asyncio
async def test_p2_r3_02_directed_scene_direct_sql_writes_immutable_world_provenance(
    tmp_path: Path,
) -> None:
    """DirectedSceneService stamps immutable world_id & world_created_at on peer, room, and report writes."""
    db, settings = await _init_db_and_chars(tmp_path)
    try:
        world_svc = WorldService(db=db, settings=settings)
        timeline = TimelineService(db=db, settings=settings)
        dir_llm = _StubDirectedLLM()
        push = _StubPushDispatcher()
        directed_svc = DirectedSceneService(
            db=db,
            settings=settings,
            llm_client=dir_llm,
            timeline_service=timeline,
            push_dispatcher=push,
        )

        pack_alpha = _make_world_pack(
            "world_alpha",
            name="星塔城",
            place_id="alpha_tower",
            room_id="alpha_hall",
            room_name="星塔大厅",
            bedroom_a_id="alpha_bed_a",
            bedroom_b_id="alpha_bed_b",
        )
        pack_beta = _make_world_pack(
            "world_beta",
            name="深海驿站",
            place_id="beta_dock",
            room_id="beta_hall",
            room_name="深海大厅",
            bedroom_a_id="beta_bed_a",
            bedroom_b_id="beta_bed_b",
        )
        await world_svc.import_world_pack(pack_alpha, activate=True)
        await world_svc.import_world_pack(pack_beta, activate=False)

        alpha_row = await db.fetchone("SELECT created_at FROM worlds WHERE id = 'world_alpha'")
        assert alpha_row is not None
        alpha_created_at = str(alpha_row["created_at"]).strip()
        assert alpha_created_at

        # Case A: Phone peer scene + phone DM report (user in different room -> report goes to phone:dm:char_a)
        await db.execute_write(
            "UPDATE character_states SET room_id = 'alpha_bed_a' WHERE character_id = 'char_a'"
        )
        await db.execute_write(
            "UPDATE character_states SET room_id = 'alpha_bed_b' WHERE character_id = 'char_b'"
        )
        await db.set_config("user_room_id", "alpha_hall")

        phone_res = await directed_svc.create_scene(
            initiator_id="char_a",
            target_id="char_b",
            directive="帮我给苏晴发消息问问她什么时候到星塔大厅",
            transport="phone",
            report_policy="always",
            max_turns=2,
            run_async=False,
        )
        assert phone_res["status"] == "completed"
        phone_sid = str(phone_res["scene_id"])
        phone_report = phone_res["report_message"]
        assert phone_report is not None
        assert phone_report["room_key"] == "phone:dm:char_a"

        # Case B: In-person same-room scene (user also in alpha_hall -> persists in-person room turns)
        await db.execute_write(
            "UPDATE character_states SET room_id = 'alpha_hall' WHERE character_id IN ('char_a', 'char_b')"
        )
        await db.set_config("user_room_id", "alpha_hall")

        room_res = await directed_svc.create_scene(
            initiator_id="char_a",
            target_id="char_b",
            directive="当面和苏晴确认一下今晚的星塔安排",
            transport="in_person",
            report_policy="auto",
            max_turns=2,
            run_async=False,
        )
        assert room_res["status"] == "completed"
        room_sid = str(room_res["scene_id"])

        # Case C: Phone peer scene where initiator & user share alpha_hall -> in-person directed report in room:alpha_hall
        await db.execute_write(
            "UPDATE character_states SET room_id = 'alpha_hall' WHERE character_id = 'char_a'"
        )
        await db.execute_write(
            "UPDATE character_states SET room_id = 'alpha_bed_b' WHERE character_id = 'char_b'"
        )
        await db.set_config("user_room_id", "alpha_hall")

        in_person_rep_res = await directed_svc.create_scene(
            initiator_id="char_a",
            target_id="char_b",
            directive="给苏晴发个消息确认一下明天早上几点汇合，问完直接告诉我",
            transport="phone",
            report_policy="always",
            max_turns=2,
            run_async=False,
        )
        assert in_person_rep_res["status"] == "completed"
        in_person_rep_sid = str(in_person_rep_res["scene_id"])
        room_report = in_person_rep_res["report_message"]
        assert room_report is not None
        assert room_report["channel"] == "in_person"
        assert room_report["room_key"] == "room:alpha_hall"

        # Inspect raw SQLite metadata_json across ALL persisted directed messages (peer, room, both reports)
        all_rows = await db.fetchall(
            """
            SELECT id, channel, room_key, room_id, metadata_json
            FROM timeline_messages
            ORDER BY seq ASC
            """
        )
        assert len(all_rows) >= 8  # >=2 phone:peer + 1 phone:dm report + >=2 room turns + >=2 phone:peer + 1 room report
        observed_room_keys = {str(r["room_key"]) for r in all_rows}
        assert f"phone:peer:{phone_sid}" in observed_room_keys
        assert f"phone:peer:{in_person_rep_sid}" in observed_room_keys
        assert "phone:dm:char_a" in observed_room_keys
        assert "room:alpha_hall" in observed_room_keys

        for row in all_rows:
            assert row["metadata_json"], f"missing metadata_json on id={row['id']} room_key={row['room_key']}"
            meta = json.loads(row["metadata_json"])
            assert meta.get("world_id") == "world_alpha", f"wrong world_id on row {dict(row)}"
            assert meta.get("world_created_at") == alpha_created_at, f"wrong world_created_at on row {dict(row)}"
            assert meta.get("directed_scene_id") in {phone_sid, room_sid, in_person_rep_sid}

        # Delete ALL directed_scenes rows -> messages MUST remain valid in world_alpha and rejected in world_beta
        await db.execute_write("DELETE FROM directed_scenes WHERE world_id = 'world_alpha'")
        assert await db.fetchone("SELECT 1 FROM directed_scenes WHERE world_id = 'world_alpha'") is None

        all_msgs = [await timeline.get_message(int(r["id"])) for r in all_rows]
        all_msgs_clean = [m for m in all_msgs if m is not None]
        assert len(all_msgs_clean) == len(all_rows)

        kept_same_world = await filter_messages_by_world_provenance(
            db,
            all_msgs_clean,
            "world_alpha",
            character_id="char_a",
            context="test_directed_same_world",
        )
        assert {m["id"] for m in kept_same_world} == {m["id"] for m in all_msgs_clean}

        kept_cross_world = await filter_messages_by_world_provenance(
            db,
            all_msgs_clean,
            "world_beta",
            character_id="char_a",
            context="test_directed_cross_world",
        )
        assert kept_cross_world == []

        # Also verify end-to-end via TimelineService.get_visible_history_for_character
        hist_alpha = await timeline.get_visible_history_for_character(
            "char_a",
            active_world_id="world_alpha",
            dry_run=True,
        )
        assert phone_report["id"] in {m["id"] for m in hist_alpha}
        assert room_report["id"] in {m["id"] for m in hist_alpha}

        hist_beta = await timeline.get_visible_history_for_character(
            "char_a",
            active_world_id="world_beta",
            dry_run=True,
        )
        assert hist_beta == []
    finally:
        await db.close()


# ===========================================================================
# 3. P2-R3-02 (BackstageService): Immutable world_id & world_created_at
# ===========================================================================


@pytest.mark.asyncio
async def test_p2_r3_02_backstage_direct_sql_writes_immutable_world_provenance(
    tmp_path: Path,
) -> None:
    """BackstageService stamps immutable world_id & world_created_at from rooms JOIN town_places."""
    db, settings = await _init_db_and_chars(tmp_path)
    try:
        world_svc = WorldService(db=db, settings=settings)
        timeline = TimelineService(db=db, settings=settings)

        pack_gamma = _make_world_pack(
            "world_gamma",
            name="云杉镇",
            place_id="gamma_square",
            room_id="gamma_cafe",
            room_name="云杉咖啡角",
            bedroom_a_id="gamma_bed_a",
            bedroom_b_id="gamma_bed_b",
        )
        pack_delta = _make_world_pack(
            "world_delta",
            name="砂砾港",
            place_id="delta_pier",
            room_id="delta_hall",
            room_name="港区大厅",
            bedroom_a_id="delta_bed_a",
            bedroom_b_id="delta_bed_b",
        )
        await world_svc.import_world_pack(pack_gamma, activate=True)
        await world_svc.import_world_pack(pack_delta, activate=False)

        gamma_row = await db.fetchone("SELECT created_at FROM worlds WHERE id = 'world_gamma'")
        assert gamma_row is not None
        gamma_created_at = str(gamma_row["created_at"]).strip()
        assert gamma_created_at

        await db.execute_write(
            "UPDATE character_states SET room_id = 'gamma_cafe', sleep_state = 'awake' "
            "WHERE character_id IN ('char_a', 'char_b')"
        )

        # Case A: Normal backstage theater in active world_gamma
        bs_llm = _StubBackstageLLM(
            [
                {"speaker_id": "char_a", "content": "云杉咖啡角今天烤了肉桂卷，闻着好香。"},
                {"speaker_id": "char_b", "content": "我正好带了手冲滤纸，待会儿一起尝尝。"},
                {"speaker_id": "char_a", "content": "好呀，留两块放到窗边桌上。"},
            ]
        )
        bs_svc = BackstageService(db=db, settings=settings, llm_client=bs_llm)
        base_dt = datetime(2026, 12, 10, 15, 0, tzinfo=TZ)
        res = await bs_svc.maybe_run_backstage_theater(now=base_dt)
        assert res["triggered"] is True
        assert res["room_id"] == "gamma_cafe"
        assert res["turn_count"] == 3

        for msg in res["messages"]:
            assert msg["metadata"] == {
                "world_id": "world_gamma",
                "world_created_at": gamma_created_at,
            }

        bs_rows = await db.fetchall(
            """
            SELECT id, channel, room_key, room_id, metadata_json
            FROM timeline_messages
            WHERE channel = 'backstage'
            ORDER BY seq ASC
            """
        )
        assert len(bs_rows) == 3
        for row in bs_rows:
            assert row["room_key"] == "backstage:gamma_cafe"
            assert row["room_id"] == "gamma_cafe"
            assert row["metadata_json"]
            meta = json.loads(row["metadata_json"])
            assert meta == {
                "world_id": "world_gamma",
                "world_created_at": gamma_created_at,
            }

        # Case B: Even if active_world_id switches to world_delta mid-LLM, rooms JOIN town_places
        # still pins the persisted backstage rows for gamma_cafe to world_gamma (never misattributed!).
        async def _switch_active_world_mid_llm(_kwargs: dict[str, Any], _call_num: int) -> None:
            await db.set_config("active_world_id", "world_delta")

        bs_llm_race = _StubBackstageLLM(
            [
                {"speaker_id": "char_a", "content": "雨点敲在云杉咖啡角的玻璃上真好听。"},
                {"speaker_id": "char_b", "content": "嗯，这会儿正好适合慢慢看画册。"},
            ],
            on_call=_switch_active_world_mid_llm,
        )
        bs_svc_race = BackstageService(db=db, settings=settings, llm_client=bs_llm_race)
        res_race = await bs_svc_race.maybe_run_backstage_theater(now=base_dt + timedelta(hours=2))
        assert res_race["triggered"] is True
        assert res_race["turn_count"] == 2
        race_ids = [int(m["id"]) for m in res_race["messages"]]
        for mid in race_ids:
            row = await db.fetchone("SELECT metadata_json FROM timeline_messages WHERE id = ?", (mid,))
            assert row is not None and row["metadata_json"]
            meta = json.loads(row["metadata_json"])
            assert meta == {
                "world_id": "world_gamma",
                "world_created_at": gamma_created_at,
            }

        # Case C: Deleting gamma_cafe (room_id -> NULL via ON DELETE SET NULL) preserves world_gamma
        # provenance and keeps world_delta / tide_town strictly isolated.
        await db.execute_write("DELETE FROM rooms WHERE id = 'gamma_cafe'")
        all_bs_msgs = [
            await timeline.get_message(int(r["id"]))
            for r in await db.fetchall("SELECT id FROM timeline_messages WHERE channel = 'backstage'")
        ]
        all_bs_clean = [m for m in all_bs_msgs if m is not None]
        assert len(all_bs_clean) == 5
        assert all(m["room_id"] is None for m in all_bs_clean)

        kept_gamma = await filter_messages_by_world_provenance(
            db,
            all_bs_clean,
            "world_gamma",
            character_id="char_a",
            context="test_backstage_same_world",
        )
        assert {m["id"] for m in kept_gamma} == {m["id"] for m in all_bs_clean}

        kept_delta = await filter_messages_by_world_provenance(
            db,
            all_bs_clean,
            "world_delta",
            character_id="char_a",
            context="test_backstage_cross_world",
        )
        assert kept_delta == []
    finally:
        await db.close()


# ===========================================================================
# 4. Codex R4 P1-R4-01: delete_world preserves ordinary proactive phone DMs
#    (with incidental room_id), their bookmarks, and reply references
# ===========================================================================


@pytest.mark.asyncio
async def test_p1_r4_01_delete_world_preserves_proactive_dm_bookmark_and_reply(
    tmp_path: Path,
) -> None:
    """Deleting world_a retains untagged proactive phone DMs (clearing room_id -> NULL), bookmarks, and replies."""
    db, settings = await _init_db_and_chars(tmp_path)
    try:
        world_svc = WorldService(db=db, settings=settings)
        timeline = TimelineService(db=db, settings=settings)

        pack_a = _make_world_pack(
            "world_a",
            name="旧雾港",
            place_id="port_house",
            room_id="port_living",
            room_name="雾港客厅",
            bedroom_a_id="port_bed_a",
            bedroom_b_id="port_bed_b",
        )
        pack_b = _make_world_pack(
            "world_b",
            name="晴风谷",
            place_id="valley_lodge",
            room_id="valley_living",
            room_name="山谷木屋",
            bedroom_a_id="valley_bed_a",
            bedroom_b_id="valley_bed_b",
        )
        await world_svc.import_world_pack(pack_a, activate=True)
        await world_svc.import_world_pack(pack_b, activate=False)

        # 1. Production-shape proactive phone DM: channel='phone', room_key='phone:dm:char_a',
        #    incidental room_id='port_living' (in World A), metadata=None.
        proactive_dm = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            room_id="port_living",
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="PROACTIVE_DM_MUST_SURVIVE_R401",
            is_proactive=True,
            metadata=None,
        )
        raw_dm_before = await db.fetchone(
            "SELECT room_id, metadata_json FROM timeline_messages WHERE id = ?",
            (proactive_dm["id"],),
        )
        assert raw_dm_before is not None
        assert raw_dm_before["room_id"] == "port_living"
        assert raw_dm_before["metadata_json"] is None

        # Bookmark the proactive DM and create a user reply quoting it
        bm_res = await timeline.toggle_bookmark(
            proactive_dm["id"],
            note="珍贵主动私信书签",
            bookmarked=True,
        )
        assert bm_res["bookmarked"] is True

        reply_msg = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            room_id=None,
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="收到你的主动私信啦",
            reply_to_message_id=proactive_dm["id"],
        )

        # Also create an ordinary shared phone:group message carrying incidental room_id='port_living'
        shared_group_msg = await timeline.append_message(
            channel="phone",
            room_key="phone:group",
            room_id="port_living",
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a", "char_b"],
            content="SHARED_GROUP_MUST_SURVIVE_R401",
            metadata=None,
        )

        # 2. World A-owned rows that MUST be deleted: in_person room msg, backstage msg,
        #    directed scene peer msg & directed report.
        m_room_a = await timeline.append_message(
            channel="in_person",
            room_key="room:port_living",
            room_id="port_living",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="WORLD_A_ROOM_MSG_DELETE_R401",
        )
        m_bs_a = await timeline.append_message(
            channel="backstage",
            room_key="backstage:port_living",
            room_id="port_living",
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a", "char_b"],
            content="WORLD_A_BACKSTAGE_DELETE_R401",
        )
        m_dir_report_a = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            room_id=None,
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="WORLD_A_DIRECTED_REPORT_DELETE_R401",
            metadata={"directed_scene_id": "scene_r401", "directed_report": True, "world_id": "world_a"},
        )
        now_iso = utc_now_iso()
        await db.execute_write(
            """
            INSERT INTO directed_scenes
              (scene_id, world_id, initiator_id, target_id, transport, room_id,
               directive, status, report_status, report_policy, report_reason,
               wake_target, source_message_id, source_room_key, report_message_id,
               error, payload_json, created_at, updated_at, expires_at)
            VALUES ('scene_r401', 'world_a', 'char_a', 'char_b', 'phone', NULL,
                    '问一下苏晴', 'completed', 'sent', 'always', '', 0, NULL, 'phone:dm:char_a', ?,
                    '', '{}', ?, ?, NULL)
            """,
            (m_dir_report_a["id"], now_iso, now_iso),
        )
        m_peer_a = await timeline.append_message(
            channel="phone",
            room_key="phone:peer:scene_r401",
            room_id=None,
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a", "char_b"],
            content="WORLD_A_PEER_MSG_DELETE_R401",
            metadata={"directed_scene_id": "scene_r401", "world_id": "world_a"},
        )

        # 3. Switch to World B and delete World A
        await world_svc.activate_world("world_b")
        del_res = await world_svc.delete_world("world_a")
        assert del_res == {"deleted": True, "id": "world_a"}

        # 4. Assert proactive DM & shared group survived with room_id -> NULL (FK ON DELETE SET NULL)
        dm_after = await timeline.get_message(proactive_dm["id"])
        assert dm_after is not None
        assert dm_after["content"] == "PROACTIVE_DM_MUST_SURVIVE_R401"
        assert dm_after["room_id"] is None

        grp_after = await timeline.get_message(shared_group_msg["id"])
        assert grp_after is not None
        assert grp_after["content"] == "SHARED_GROUP_MUST_SURVIVE_R401"
        assert grp_after["room_id"] is None

        # Bookmark intact
        bookmarks = await timeline.list_bookmarks(character_id="char_a")
        bm_by_mid = {int(b["message_id"]): b for b in bookmarks}
        assert proactive_dm["id"] in bm_by_mid
        assert bm_by_mid[proactive_dm["id"]]["note"] == "珍贵主动私信书签"

        # Reply reference intact in DB and in World B visible history
        reply_after = await timeline.get_message(reply_msg["id"])
        assert reply_after is not None
        assert reply_after["reply_to_message_id"] == proactive_dm["id"]
        assert reply_after["reply_to"] is not None
        assert reply_after["reply_to"]["recalled"] is False
        assert "PROACTIVE_DM_MUST_SURVIVE_R401" in reply_after["reply_to"]["excerpt"]

        hist_b = await timeline.get_visible_history_for_character(
            "char_a",
            active_world_id="world_b",
            dry_run=True,
        )
        hist_b_by_id = {m["id"]: m for m in hist_b}
        assert proactive_dm["id"] in hist_b_by_id
        assert reply_msg["id"] in hist_b_by_id
        assert hist_b_by_id[reply_msg["id"]]["reply_to"] is not None
        assert "PROACTIVE_DM_MUST_SURVIVE_R401" in hist_b_by_id[reply_msg["id"]]["reply_to"]["excerpt"]

        # World A-owned room/backstage/peer/directed report rows MUST be purged
        assert await timeline.get_message(m_room_a["id"]) is None
        assert await timeline.get_message(m_bs_a["id"]) is None
        assert await timeline.get_message(m_dir_report_a["id"]) is None
        assert await timeline.get_message(m_peer_a["id"]) is None
    finally:
        await db.close()


# ===========================================================================
# 5. Codex R4 P1-R4-02: In-flight backstage LLM discarded when world_a is
#    deleted and recreated with the SAME world_id & room_id
# ===========================================================================


@pytest.mark.asyncio
async def test_p1_r4_02_backstage_inflight_discarded_on_delete_and_same_id_recreate(
    tmp_path: Path,
) -> None:
    """In-flight backstage LLM started in old world_a MUST be discarded if world_a is deleted & recreated with same IDs."""
    db, settings = await _init_db_and_chars(tmp_path)
    try:
        world_svc = WorldService(db=db, settings=settings)

        pack_a_v1 = _make_world_pack(
            "world_a",
            name="旧雾港",
            place_id="port_house",
            room_id="port_living",
            room_name="雾港客厅",
            bedroom_a_id="port_bed_a",
            bedroom_b_id="port_bed_b",
        )
        pack_b = _make_world_pack(
            "world_b",
            name="晴风谷",
            place_id="valley_lodge",
            room_id="valley_living",
            room_name="山谷木屋",
            bedroom_a_id="valley_bed_a",
            bedroom_b_id="valley_bed_b",
        )
        await world_svc.import_world_pack(pack_a_v1, activate=True)
        await world_svc.import_world_pack(pack_b, activate=False)

        old_w_row = await db.fetchone("SELECT created_at FROM worlds WHERE id = 'world_a'")
        assert old_w_row is not None
        old_created_at = str(old_w_row["created_at"]).strip()

        await db.execute_write(
            "UPDATE character_states SET room_id = 'port_living', sleep_state = 'awake' "
            "WHERE character_id IN ('char_a', 'char_b')"
        )

        llm_entered = asyncio.Event()
        release_llm = asyncio.Event()

        async def _pause_llm(_kwargs: dict[str, Any], _call_num: int) -> None:
            llm_entered.set()
            await release_llm.wait()

        bs_llm = _StubBackstageLLM(
            [
                {"speaker_id": "char_a", "content": "OLD_WORLD_A_STALE_BACKSTAGE_TOKEN_402"},
                {"speaker_id": "char_b", "content": "旧世界幕后绝对不能落入同名重建世界。"},
            ],
            on_call=_pause_llm,
        )
        bs_svc = BackstageService(db=db, settings=settings, llm_client=bs_llm)
        base_dt = datetime(2026, 12, 12, 15, 0, tzinfo=TZ)

        inflight = asyncio.create_task(bs_svc.maybe_run_backstage_theater(now=base_dt))
        await asyncio.wait_for(llm_entered.wait(), timeout=5.0)

        # While LLM is in flight: switch to world_b -> delete world_a -> recreate world_a
        # with the EXACT SAME world_id ('world_a') and room_id ('port_living')!
        await world_svc.activate_world("world_b")
        await world_svc.delete_world("world_a")
        await asyncio.sleep(0.01)

        pack_a_v2 = _make_world_pack(
            "world_a",
            name="全新雾港二世",
            place_id="port_house",
            room_id="port_living",
            room_name="全新雾港客厅",
            bedroom_a_id="port_bed_a",
            bedroom_b_id="port_bed_b",
        )
        await world_svc.import_world_pack(pack_a_v2, activate=True)

        new_w_row = await db.fetchone("SELECT created_at FROM worlds WHERE id = 'world_a'")
        assert new_w_row is not None
        new_created_at = str(new_w_row["created_at"]).strip()
        assert new_created_at != old_created_at

        # Release the stale LLM response and assert it is completely discarded
        release_llm.set()
        result = await asyncio.wait_for(inflight, timeout=5.0)

        assert result["triggered"] is False
        assert result["skipped_reason"] == "world_incarnation_changed"

        bs_rows = await db.fetchall("SELECT id, content, metadata_json FROM timeline_messages WHERE channel = 'backstage'")
        assert bs_rows == []

        daily_counts = await db.get_config("backstage_daily_counts", {})
        assert not daily_counts or int(daily_counts.get("2026-12-12", 0)) == 0
    finally:
        await db.close()


# ===========================================================================
# 6. Codex R4 P1-R4-03A & 03B: Cross-world filtering for backstage recaps &
#    DirectedSceneService intent recognition context
# ===========================================================================


@pytest.mark.asyncio
async def test_p1_r4_03a_and_03b_backstage_recap_and_directed_intent_cross_world_isolation(
    tmp_path: Path,
) -> None:
    """World A backstage recaps never enter World B backstage prompts; World A directed reports never enter World B intent recognition."""
    db, settings = await _init_db_and_chars(tmp_path)
    try:
        world_svc = WorldService(db=db, settings=settings)
        timeline = TimelineService(db=db, settings=settings)

        pack_a = _make_world_pack(
            "world_a",
            name="星塔城",
            place_id="alpha_tower",
            room_id="alpha_lounge",
            room_name="星塔休息厅",
            bedroom_a_id="alpha_bed_a",
            bedroom_b_id="alpha_bed_b",
        )
        pack_b = _make_world_pack(
            "world_b",
            name="深海驿站",
            place_id="beta_dock",
            room_id="beta_lounge",
            room_name="深海休息厅",
            bedroom_a_id="beta_bed_a",
            bedroom_b_id="beta_bed_b",
        )
        await world_svc.import_world_pack(pack_a, activate=True)
        await world_svc.import_world_pack(pack_b, activate=False)

        # ----- Part A (P1-R4-03A): Backstage today-sessions recap cross-world + orphan slug isolation -----
        await db.execute_write(
            "UPDATE character_states SET room_id = 'alpha_lounge', sleep_state = 'awake' "
            "WHERE character_id IN ('char_a', 'char_b')"
        )
        bs_llm_a = _StubBackstageLLM(
            [
                {"speaker_id": "char_a", "content": "SECRET_BACKSTAGE_WORLD_A_SNIPPET_403A 正在窗边冒泡。"},
                {"speaker_id": "char_b", "content": "星塔城的蓝莓挞刚出炉呢。"},
            ]
        )
        bs_svc_a = BackstageService(db=db, settings=settings, llm_client=bs_llm_a)
        dt_a = datetime(2026, 12, 15, 14, 0, tzinfo=TZ)
        res_a = await bs_svc_a.maybe_run_backstage_theater(now=dt_a)
        assert res_a["triggered"] is True

        # Inject a legacy orphan backstage row (room_id=NULL, metadata=NULL) whose mutable room_key
        # collides with World B's room slug `backstage:beta_lounge`!
        async with db.write_transaction() as conn:
            orphan_seq = await db.next_timeline_seq(conn)
            await conn.execute(
                """
                INSERT INTO timeline_messages (
                  seq, channel, room_key, room_id, sender_type, sender_id,
                  visible_char_ids_json, content, attachments_json,
                  is_proactive, recalled_at, trace_id, metadata_json, created_at
                )
                VALUES (?, 'backstage', 'backstage:beta_lounge', NULL, 'character', 'char_a',
                        '["char_a","char_b"]', 'ORPHAN_NULL_ROOM_SLUG_LEAK_403A', '[]',
                        0, NULL, 'tr_orphan_403a', NULL, ?)
                """,
                (orphan_seq, (dt_a + timedelta(minutes=2)).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")),
            )

        # Switch to World B and trigger backstage in beta_lounge within the same hour
        await world_svc.activate_world("world_b")
        await db.execute_write(
            "UPDATE character_states SET room_id = 'beta_lounge', sleep_state = 'awake' "
            "WHERE character_id IN ('char_a', 'char_b')"
        )
        bs_llm_b = _StubBackstageLLM(
            [
                {"speaker_id": "char_a", "content": "深海驿站外的潮声今天格外轻柔。"},
                {"speaker_id": "char_b", "content": "嗯，我们泡壶热红茶吧。"},
            ]
        )
        bs_svc_b = BackstageService(db=db, settings=settings, llm_client=bs_llm_b)
        res_b = await bs_svc_b.maybe_run_backstage_theater(now=dt_a + timedelta(minutes=10))
        assert res_b["triggered"] is True
        assert len(bs_llm_b.calls) == 1

        prompt_b = str(bs_llm_b.calls[0]["system_prompt"]) + "\n" + "\n".join(
            str(m.get("content") or "") for m in bs_llm_b.calls[0]["messages"]
        )
        assert "SECRET_BACKSTAGE_WORLD_A_SNIPPET_403A" not in prompt_b
        assert "ORPHAN_NULL_ROOM_SLUG_LEAK_403A" not in prompt_b

        # ----- Part B (P1-R4-03B): DirectedSceneService intent recognition context isolation -----
        await world_svc.activate_world("world_a")
        await db.execute_write(
            "UPDATE character_states SET room_id = 'alpha_bed_a', sleep_state = 'awake' WHERE character_id = 'char_a'"
        )
        await db.execute_write(
            "UPDATE character_states SET room_id = 'alpha_bed_b', sleep_state = 'awake' WHERE character_id = 'char_b'"
        )
        await db.set_config("user_room_id", "alpha_lounge")

        # Write ordinary shared proactive DM (with incidental room_id in World A) & normal user DM
        await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            room_id="alpha_lounge",
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="ORDINARY_SHARED_DM_KEEP_403B",
            is_proactive=True,
            metadata=None,
        )
        await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            room_id=None,
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="USER_SHARED_DM_KEEP_403B",
        )

        # Run a real World A directed scene whose report lands in shared `phone:dm:char_a`
        dir_llm_a = _StubDirectedLLM(
            report_text="SECRET_DIRECTED_REPORT_WORLD_A_403B：苏晴说在星塔城等你。"
        )
        dir_svc_a = DirectedSceneService(
            db=db,
            settings=settings,
            llm_client=dir_llm_a,
            timeline_service=timeline,
            push_dispatcher=_StubPushDispatcher(),
        )
        scene_a = await dir_svc_a.create_scene(
            initiator_id="char_a",
            target_id="char_b",
            directive="帮我给苏晴发消息问一下星塔城的秘密口令",
            transport="phone",
            report_policy="always",
            max_turns=2,
            run_async=False,
        )
        assert scene_a["status"] == "completed"
        assert scene_a["report_message"] is not None
        assert scene_a["report_message"]["room_key"] == "phone:dm:char_a"

        # Switch to World B and trigger directed intent recognition in `phone:dm:char_a`
        await world_svc.activate_world("world_b")
        await db.execute_write(
            "UPDATE character_states SET room_id = 'beta_bed_a', sleep_state = 'awake' WHERE character_id = 'char_a'"
        )
        await db.execute_write(
            "UPDATE character_states SET room_id = 'beta_bed_b', sleep_state = 'awake' WHERE character_id = 'char_b'"
        )

        # Track 2: LLM fallback path
        intent_llm_b = _StubDirectedLLM()
        dir_svc_llm_b = DirectedSceneService(
            db=db,
            settings=settings,
            llm_client=intent_llm_b,
            decision_client=None,
            timeline_service=timeline,
        )
        spec_llm = await dir_svc_llm_b.recognize(
            "帮我给苏晴发消息问问她今晚想吃什么",
            source_character_ids=["char_a"],
            source_room_key="phone:dm:char_a",
        )
        assert spec_llm is not None
        assert len(intent_llm_b.calls) == 1
        llm_ctx_text = str(intent_llm_b.calls[0]["system_prompt"]) + "\n" + "\n".join(
            str(m.get("content") or "") for m in intent_llm_b.calls[0]["messages"]
        )
        assert "SECRET_DIRECTED_REPORT_WORLD_A_403B" not in llm_ctx_text
        assert "ORDINARY_SHARED_DM_KEEP_403B" in llm_ctx_text
        assert "USER_SHARED_DM_KEEP_403B" in llm_ctx_text

        # Track 1: DecisionClient path + pronoun prefilter anti-leak
        dec_stub = _StubDecisionClient()
        dir_svc_dec_b = DirectedSceneService(
            db=db,
            settings=settings,
            llm_client=None,
            decision_client=dec_stub,
            timeline_service=timeline,
        )
        # Pronoun delegation MUST NOT be triggered solely by World A's filtered report mentioning 苏晴
        spec_pronoun = await dir_svc_dec_b.recognize(
            "你帮我问问她今晚来不来",
            source_character_ids=["char_a"],
            source_room_key="phone:dm:char_a",
        )
        assert spec_pronoun is None
        assert dec_stub.calls == []

        # Explicit target delegation passes ONLY World B-valid & shared DM context to DecisionClient
        spec_dec = await dir_svc_dec_b.recognize(
            "帮我给苏晴发消息问问她今晚想吃什么",
            source_character_ids=["char_a"],
            source_room_key="phone:dm:char_a",
        )
        assert spec_dec is not None
        assert len(dec_stub.calls) == 1
        dec_state = str(dec_stub.calls[0].get("state") or "")
        assert "SECRET_DIRECTED_REPORT_WORLD_A_403B" not in dec_state
        assert "ORDINARY_SHARED_DM_KEEP_403B" in dec_state
        assert "USER_SHARED_DM_KEEP_403B" in dec_state
    finally:
        await db.close()


# ===========================================================================
# 7. Codex R4 P1-R4-04: Deleting world with latest seq locks monotonic
#    timeline_seq_hwm so new messages stay strictly > old max_seq and unread works
# ===========================================================================


@pytest.mark.asyncio
async def test_p1_r4_04_delete_latest_world_locks_seq_hwm_and_keeps_unread_visible(
    tmp_path: Path,
) -> None:
    """Deleting world_a holding the highest seq never regresses next_timeline_seq; unread counts & peer dynamics work."""
    db, settings = await _init_db_and_chars(tmp_path)
    try:
        world_svc = WorldService(db=db, settings=settings)
        timeline = TimelineService(db=db, settings=settings)

        pack_a = _make_world_pack(
            "world_a",
            name="旧雾港",
            place_id="port_house",
            room_id="port_living",
            room_name="雾港客厅",
            bedroom_a_id="port_bed_a",
            bedroom_b_id="port_bed_b",
        )
        pack_b = _make_world_pack(
            "world_b",
            name="晴风谷",
            place_id="valley_lodge",
            room_id="valley_living",
            room_name="山谷木屋",
            bedroom_a_id="valley_bed_a",
            bedroom_b_id="valley_bed_b",
        )
        await world_svc.import_world_pack(pack_a, activate=True)
        await world_svc.import_world_pack(pack_b, activate=False)

        # Write earlier shared DM + latest World A room messages (so World A holds the highest seq!)
        await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            room_id=None,
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="先前的共享私信",
        )
        m_a1 = await timeline.append_message(
            channel="in_person",
            room_key="room:port_living",
            room_id="port_living",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="World A 消息 1",
        )
        m_a2 = await timeline.append_message(
            channel="in_person",
            room_key="room:port_living",
            room_id="port_living",
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="World A 消息 2（最高 seq）",
        )
        max_seq_before_delete = int(m_a2["seq"])
        assert max_seq_before_delete > int(m_a1["seq"])

        # Advance both phone_read_cursors and character_read_cursors to max_seq_before_delete
        await db.set_config("phone_read_cursors", {"phone:dm:char_a": max_seq_before_delete})
        await timeline.update_read_cursor("char_a", "global", max_seq_before_delete)

        # Switch to World B and delete World A (deleting the rows holding the max seq!)
        await world_svc.activate_world("world_b")
        del_res = await world_svc.delete_world("world_a")
        assert del_res == {"deleted": True, "id": "world_a"}

        # Verify HWM was persisted before deletion
        persisted_hwm = await db.get_config("timeline_seq_hwm", 0)
        assert int(persisted_hwm) >= max_seq_before_delete

        # Immediately write a new shared DM and a new World B backstage session
        new_dm = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            room_id=None,
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="NEW_SHARED_DM_AFTER_DELETE_404",
            is_proactive=True,
        )
        assert int(new_dm["seq"]) > max_seq_before_delete

        await db.execute_write(
            "UPDATE character_states SET room_id = 'valley_living', sleep_state = 'awake' "
            "WHERE character_id IN ('char_a', 'char_b')"
        )
        bs_llm = _StubBackstageLLM(
            [
                {"speaker_id": "char_a", "content": "NEW_BACKSTAGE_AFTER_DELETE_404 山谷清晨空气真好。"},
                {"speaker_id": "char_b", "content": "是呀，我泡好了热桂花茶。"},
            ]
        )
        bs_svc = BackstageService(db=db, settings=settings, llm_client=bs_llm)
        bs_res = await bs_svc.maybe_run_backstage_theater(
            now=datetime.now(TZ) + timedelta(hours=2),
        )
        assert bs_res["triggered"] is True
        for msg in bs_res["messages"]:
            assert int(msg["seq"]) > int(new_dm["seq"]) > max_seq_before_delete

        # Real phone unread counter MUST see the new shared DM (unread_count == 1, NOT 0)
        cursors = await _load_phone_read_cursors(db.conn)
        _, unread_by_key = await _compute_phone_unread_stats(
            db.conn,
            ["phone:dm:char_a"],
            cursors,
        )
        assert unread_by_key["phone:dm:char_a"] == 1

        # Real PromptComposer._render_unread_peer_dynamics MUST see the new World B backstage message
        composer = PromptComposer(
            db=db,
            settings=settings,
            timeline_service=timeline,
        )
        unread_dynamics = await composer._render_unread_peer_dynamics(
            character_id="char_a",
            room_key="room:valley_living",
            active_room_id="valley_living",
            local_tz=TZ,
            active_world_id="world_b",
        )
        assert "NEW_BACKSTAGE_AFTER_DELETE_404" in unread_dynamics
    finally:
        await db.close()


# ===========================================================================
# 8. Codex R5 P1-R5-01: generate_image_for_message() filters cross-world
#    directed reports (with cursor pagination) & cross-world reply_to quotes
# ===========================================================================


class _StubImagePromptLLM:
    """[STUB: LLM] Captures full system/user payloads sent to chat image prompt composition."""

    def __init__(
        self,
        output_prompt: str = "1girl, solo, selfie, smiling at camera, warm cozy room",
        *,
        on_call: Any = None,
    ) -> None:
        self._output_prompt = output_prompt
        self._on_call = on_call
        self.calls: list[dict[str, Any]] = []

    async def complete(self, **kwargs: Any) -> LLMResult:
        self.calls.append(kwargs)
        if self._on_call is not None:
            res = self._on_call(kwargs, len(self.calls))
            if asyncio.iscoroutine(res):
                await res
        return LLMResult(
            content=self._output_prompt,
            thought_content="",
            raw_reasoning="",
            trace_id=f"tr_img_prompt_{len(self.calls)}",
            provider_id="stub_prov",
            model_id="stub_model",
        )


class _StubChatImageGenService:
    """[STUB: ImageGen] Minimal enabled image generator returning a deterministic PNG asset record."""

    def __init__(self, settings: Settings, *, on_generate: Any = None) -> None:
        self.settings = settings
        self._on_generate = on_generate
        self.calls: list[dict[str, Any]] = []

    async def get_raw_config(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "active_backend": "nai_native",
            "nai_native": {
                "enable_char_reference": False,
                "enable_user_char_reference": False,
            },
        }

    async def generate_image(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        if self._on_generate is not None:
            res = self._on_generate(kwargs, len(self.calls))
            if asyncio.iscoroutine(res):
                await res
        asset_id = f"gen_r5_stub_{len(self.calls)}"
        return {
            "images": [
                {
                    "id": asset_id,
                    "asset_id": asset_id,
                    "url": f"/api/image-gen/assets/{asset_id}",
                    "mime_type": "image/png",
                    "bytes": 128,
                    "width": 512,
                    "height": 768,
                }
            ],
            "final_prompt": str(getattr(kwargs.get("prompt"), "prompt", kwargs.get("prompt") or "")),
            "seed": 424242,
            "elapsed_ms": 12,
        }


class _RecordingWSHub:
    """In-memory WS hub capturing `(event_type, payload)` broadcasts."""

    def __init__(self, *, on_broadcast: Any = None) -> None:
        self._on_broadcast = on_broadcast
        self.events: list[tuple[str, dict[str, Any]]] = []

    async def broadcast(self, event_type: str, payload: dict[str, Any]) -> None:
        self.events.append((event_type, dict(payload)))
        if self._on_broadcast is not None:
            res = self._on_broadcast(event_type, dict(payload))
            if asyncio.iscoroutine(res):
                await res


@pytest.mark.asyncio
async def test_p1_r5_01_chat_image_prompt_filters_cross_world_directed_reports_and_quotes(
    tmp_path: Path,
) -> None:
    """[STUB: LLM/ImageGen] World A directed reports in shared DM never leak into World B's
    generate_image_for_message() prompt LLM payload, even across pagination pages and reply_to."""
    db, settings = await _init_db_and_chars(tmp_path)
    try:
        world_svc = WorldService(db=db, settings=settings)
        timeline = TimelineService(db=db, settings=settings)

        pack_a = _make_world_pack(
            "world_a",
            name="星塔城",
            place_id="alpha_tower",
            room_id="alpha_hall",
            room_name="星塔大厅",
            bedroom_a_id="alpha_bed_a",
            bedroom_b_id="alpha_bed_b",
        )
        pack_b = _make_world_pack(
            "world_b",
            name="晴风谷",
            place_id="valley_lodge",
            room_id="valley_living",
            room_name="山谷木屋客厅",
            bedroom_a_id="valley_bed_a",
            bedroom_b_id="valley_bed_b",
        )
        await world_svc.import_world_pack(pack_a, activate=True)
        await world_svc.import_world_pack(pack_b, activate=False)

        alpha_row = await db.fetchone("SELECT created_at FROM worlds WHERE id = 'world_a'")
        assert alpha_row is not None
        alpha_created_at = str(alpha_row["created_at"]).strip()

        # 1. Earlier ordinary shared DM before World A directed reports (tests cursor pagination recovery!)
        await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            room_id=None,
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="EARLY_SHARED_DM_BEFORE_WORLD_A_KEEP_R501",
        )

        # 2. Run a real World A directed scene whose report lands in shared `phone:dm:char_a`
        await db.execute_write(
            "UPDATE character_states SET room_id = 'alpha_bed_a', sleep_state = 'awake' WHERE character_id = 'char_a'"
        )
        await db.execute_write(
            "UPDATE character_states SET room_id = 'alpha_bed_b', sleep_state = 'awake' WHERE character_id = 'char_b'"
        )
        await db.set_config("user_room_id", "alpha_hall")

        dir_llm_a = _StubDirectedLLM(
            report_text="SECRET_WORLD_A_DIRECTED_REPORT_R501：苏晴说星塔机密钥匙藏在天文台。"
        )
        dir_svc_a = DirectedSceneService(
            db=db,
            settings=settings,
            llm_client=dir_llm_a,
            timeline_service=timeline,
            push_dispatcher=_StubPushDispatcher(),
        )
        scene_a = await dir_svc_a.create_scene(
            initiator_id="char_a",
            target_id="char_b",
            directive="帮我给苏晴发消息问一下星塔机密钥匙放在哪",
            transport="phone",
            report_policy="always",
            max_turns=2,
            run_async=False,
        )
        assert scene_a["status"] == "completed"
        world_a_report = scene_a["report_message"]
        assert world_a_report is not None
        assert world_a_report["room_key"] == "phone:dm:char_a"
        assert "SECRET_WORLD_A_DIRECTED_REPORT_R501" in world_a_report["content"]

        # Append 26 extra World A directed reports in `phone:dm:char_a` (> 1 pagination page of 24)
        # to prove `tm.seq < cursor_seq` pagination looks past foreign reports instead of crowding out valid DMs.
        for idx in range(26):
            await timeline.append_message(
                channel="phone",
                room_key="phone:dm:char_a",
                room_id=None,
                sender_type="character",
                sender_id="char_a",
                visible_char_ids=["char_a"],
                content=f"WORLD_A_PAGINATION_NOISE_R501_{idx}",
                metadata={
                    "directed_scene_id": str(scene_a["scene_id"]),
                    "directed_report": True,
                    "world_id": "world_a",
                    "world_created_at": alpha_created_at,
                },
            )

        # 3. Switch to World B and send selfie request + reply in shared `phone:dm:char_a`
        await world_svc.activate_world("world_b")
        await db.execute_write(
            "UPDATE character_states SET room_id = 'valley_living', sleep_state = 'awake' WHERE character_id = 'char_a'"
        )
        await db.set_config("user_room_id", "valley_bed_a")

        user_selfie_req = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            room_id=None,
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="WORLD_B_SELFIE_REQUEST_R501：小晚在山谷木屋拍张自拍发我看看～",
            reply_to_message_id=int(world_a_report["id"]),
        )
        char_selfie_reply = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            room_id="alpha_hall",  # incidental cross-world room_id on ordinary shared DM must be sanitized
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="WORLD_B_SELFIE_REPLY_R501：好呀，刚对着木屋窗边举起手机拍好啦！",
        )

        # 4. Invoke REAL generate_image_for_message() with capturing LLM stub AND a cross-world reply_to
        prompt_llm = _StubImagePromptLLM()
        img_gen_stub = _StubChatImageGenService(settings)
        ws_hub = _RecordingWSHub()

        cross_world_reply_to = {
            "id": int(world_a_report["id"]),
            "seq": int(world_a_report["seq"]),
            "sender_type": "character",
            "sender_id": "char_a",
            "sender_name": "林小晚",
            "excerpt": "SECRET_WORLD_A_DIRECTED_REPORT_R501：苏晴说星塔机密钥匙藏在天文台。",
            "recalled": False,
        }

        gen_res = await generate_image_for_message(
            db=db,
            llm_client=prompt_llm,
            image_gen_service=img_gen_stub,
            timeline_service=timeline,
            ws_hub=ws_hub,
            message_id=int(char_selfie_reply["id"]),
            mode="selfie",
            reply_to=cross_world_reply_to,
        )
        assert gen_res["ok"] is True
        assert gen_res["mode"] == "selfie"
        assert len(prompt_llm.calls) == 1

        llm_call = prompt_llm.calls[0]
        final_payload = str(llm_call["system_prompt"]) + "\n" + "\n".join(
            str(m.get("content") or "") for m in llm_call["messages"]
        )
        # World A directed report, pagination noise, cross-world quote, and incidental World A room MUST NOT leak
        assert "SECRET_WORLD_A_DIRECTED_REPORT_R501" not in final_payload
        assert "WORLD_A_PAGINATION_NOISE_R501" not in final_payload
        assert "## 本轮引用的消息" not in final_payload
        assert "星塔大厅" not in final_payload
        # World B selfie request + reply + earlier ordinary shared DM (via cursor pagination) MUST be present
        assert "WORLD_B_SELFIE_REQUEST_R501" in final_payload
        assert "WORLD_B_SELFIE_REPLY_R501" in final_payload
        assert "EARLY_SHARED_DM_BEFORE_WORLD_A_KEEP_R501" in final_payload
        assert "山谷木屋客厅" in final_payload
        assert user_selfie_req["id"] > 0

        # 5. Directly targeting World A's directed report message while in World B MUST fail closed (zero LLM calls)
        calls_before_blocked = len(prompt_llm.calls)
        with pytest.raises(AppError) as exc_info:
            await generate_image_for_message(
                db=db,
                llm_client=prompt_llm,
                image_gen_service=img_gen_stub,
                timeline_service=timeline,
                ws_hub=ws_hub,
                message_id=int(world_a_report["id"]),
                mode="selfie",
            )
        assert exc_info.value.code == "ERR_CROSS_WORLD_MESSAGE"
        assert exc_info.value.status_code == 409
        assert len(prompt_llm.calls) == calls_before_blocked
    finally:
        await db.close()


# ===========================================================================
# 9. Codex R5 P2-R5-01: run_migrations(db) & delete_character() lock
#    monotonic timeline_seq_hwm so deleting highest-seq peer rows never regresses seq
# ===========================================================================


@pytest.mark.asyncio
async def test_p2_r5_01_migration_and_delete_character_lock_timeline_seq_hwm(
    tmp_path: Path,
) -> None:
    """Upgrading a pre-HWM DB via run_migrations(db) and immediately deleting char_b (holding max seq=2)
    must keep next_timeline_seq >= 3 and never regress to 1."""
    assert SCHEMA_VERSION == 16

    db, settings = await _init_db_and_chars(tmp_path)
    try:
        secrets = SecretManager(settings.secret_path)
        auth_service = AuthService(db, settings)
        await auth_service.ensure_password_initialized()
        token, _ = await auth_service.login(
            "127.0.0.1",
            "ProvenanceTestPassword!2026",
            device_name="pytest-p2-r5",
            device_type="web",
        )
        timeline = TimelineService(db=db, settings=settings)

        container = AppContainer(
            settings=settings,
            db=db,
            secrets=secrets,
            auth_service=auth_service,
            timeline_service=timeline,
        )
        app = FastAPI()
        app.state.container = container

        @app.exception_handler(AppError)
        async def _handle_app_error(_request: Request, exc: AppError) -> JSONResponse:
            return JSONResponse(status_code=exc.status_code, content=exc.to_dict())

        app.include_router(characters_api.router)
        headers = {"Authorization": f"Bearer {token}"}

        # --- Part A: Legacy pre-HWM DB with seq=1,2 (no timeline_seq_hwm) -> run_migrations -> delete_character('char_b') ---
        now = utc_now_iso()
        async with db.write_transaction() as conn:
            await conn.execute("DELETE FROM timeline_messages")
            await conn.execute("DELETE FROM directed_scenes")
            await conn.execute("DELETE FROM character_read_cursors")
            await conn.execute("DELETE FROM character_window_anchors")
            await conn.execute(
                "DELETE FROM system_config WHERE key IN (?, 'phone_read_cursors')",
                (TIMELINE_SEQ_HWM_CONFIG_KEY,),
            )
            await conn.execute(
                """
                INSERT INTO directed_scenes
                  (scene_id, world_id, initiator_id, target_id, transport, room_id,
                   directive, status, report_status, report_policy, report_reason,
                   wake_target, source_message_id, source_room_key, report_message_id,
                   error, payload_json, created_at, updated_at, expires_at)
                VALUES ('scene_legacy_p2_r5', 'tide_town', 'char_a', 'char_b', 'phone', NULL,
                        '问苏晴晚饭吃什么', 'completed', 'withheld', 'never', '', 0, NULL, 'phone:dm:char_a', NULL,
                        '', '{}', ?, ?, NULL)
                """,
                (now, now),
            )
            await conn.execute(
                """
                INSERT INTO timeline_messages
                  (seq, channel, room_key, room_id, sender_type, sender_id,
                   visible_char_ids_json, content, attachments_json,
                   is_proactive, recalled_at, trace_id, metadata_json, created_at)
                VALUES
                  (1, 'phone', 'phone:dm:char_a', NULL, 'user', 'user',
                   '["char_a"]', '老库消息 seq=1', '[]', 0, NULL, NULL, NULL, ?),
                  (2, 'phone', 'phone:peer:scene_legacy_p2_r5', NULL, 'character', 'char_b',
                   '["char_a","char_b"]', '老库同伴私信 seq=2（最高seq）', '[]', 0, NULL, NULL,
                   '{"directed_scene_id":"scene_legacy_p2_r5","world_id":"tide_town"}', ?)
                """,
                (now, now),
            )

        assert await db.get_config(TIMELINE_SEQ_HWM_CONFIG_KEY) is None

        # Startup migration MUST idempotently persist timeline_seq_hwm == 2 while keeping SCHEMA_VERSION == 16
        await run_migrations(db)
        assert SCHEMA_VERSION == 16
        assert int(await db.get_config(TIMELINE_SEQ_HWM_CONFIG_KEY, 0)) == 2

        # Immediately call real DELETE /api/characters/char_b BEFORE any next_timeline_seq() call!
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.delete("/api/characters/char_b", headers=headers)
            assert resp.status_code == 200, resp.text
            assert resp.json() == {"deleted": True, "id": "char_b"}

            # Confirm seq=2 peer row was physically deleted (MAX(seq) in table dropped to 1)
            max_row = await db.fetchone("SELECT COALESCE(MAX(seq), 0) AS m FROM timeline_messages")
            assert max_row is not None and int(max_row["m"]) == 1

            # Allocate new seq -> MUST be >= 3 (strictly 3), NEVER regressing to 2 or 1
            async with db.write_transaction() as conn:
                allocated_seq = await db.next_timeline_seq(conn)
            assert allocated_seq >= 3
            assert allocated_seq == 3

            new_msg = await timeline.append_message(
                channel="phone",
                room_key="phone:dm:char_a",
                room_id=None,
                sender_type="user",
                sender_id="user",
                visible_char_ids=["char_a"],
                content="删角色后的新消息",
            )
            assert int(new_msg["seq"]) >= 4

            # --- Part B: Direct delete_character() HWM fence even if timeline_seq_hwm was absent ---
            # Simulate a character owning the sole seq=10 peer message with timeline_seq_hwm removed.
            async with db.write_transaction() as conn:
                await conn.execute(
                    """
                    INSERT INTO characters
                      (id, name, short_bio, persona_text, default_routine_json, sort_order, enabled, created_at, updated_at)
                    VALUES ('char_c', '顾梨', '临时测试角色', '顾梨。', '{}', 3, 1, ?, ?)
                    """,
                    (now, now),
                )
                await conn.execute(
                    """
                    INSERT INTO character_states
                      (character_id, room_id, activity_text, activity_basis, sleep_state, mood_updated_at, updated_at)
                    VALUES ('char_c', 'home_living', '喝茶', 'planned', 'awake', ?, ?)
                    """,
                    (now, now),
                )
                await conn.execute("DELETE FROM timeline_messages")
                await conn.execute("DELETE FROM character_read_cursors")
                await conn.execute("DELETE FROM character_window_anchors")
                await conn.execute(
                    "DELETE FROM system_config WHERE key = ?",
                    (TIMELINE_SEQ_HWM_CONFIG_KEY,),
                )
                await conn.execute(
                    """
                    INSERT INTO directed_scenes
                      (scene_id, world_id, initiator_id, target_id, transport, room_id,
                       directive, status, report_status, report_policy, report_reason,
                       wake_target, source_message_id, source_room_key, report_message_id,
                       error, payload_json, created_at, updated_at, expires_at)
                    VALUES ('scene_direct_p2_r5', 'tide_town', 'char_a', 'char_c', 'phone', NULL,
                            '问顾梨', 'completed', 'withheld', 'never', '', 0, NULL, 'phone:dm:char_a', NULL,
                            '', '{}', ?, ?, NULL)
                    """,
                    (now, now),
                )
                await conn.execute(
                    """
                    INSERT INTO timeline_messages
                      (seq, channel, room_key, room_id, sender_type, sender_id,
                       visible_char_ids_json, content, attachments_json,
                       is_proactive, recalled_at, trace_id, metadata_json, created_at)
                    VALUES
                      (10, 'phone', 'phone:peer:scene_direct_p2_r5', NULL, 'character', 'char_c',
                       '["char_a","char_c"]', '唯一同伴私信 seq=10', '[]', 0, NULL, NULL,
                       '{"directed_scene_id":"scene_direct_p2_r5","world_id":"tide_town"}', ?)
                    """,
                    (now,),
                )

            assert await db.get_config(TIMELINE_SEQ_HWM_CONFIG_KEY) is None
            resp_c = await client.delete("/api/characters/char_c", headers=headers)
            assert resp_c.status_code == 200, resp_c.text
            assert resp_c.json() == {"deleted": True, "id": "char_c"}

            cnt_row = await db.fetchone("SELECT COUNT(*) AS c FROM timeline_messages")
            assert cnt_row is not None and int(cnt_row["c"]) == 0
            assert int(await db.get_config(TIMELINE_SEQ_HWM_CONFIG_KEY, 0)) == 10

            async with db.write_transaction() as conn:
                seq_after_c = await db.next_timeline_seq(conn)
            assert seq_after_c >= 11
    finally:
        await db.close()


# ===========================================================================
# 10. Codex R6 P1-R6-03: generate_image_for_message() & compose_image_prompt_with_chat_main()
#     pin world incarnation and abort on mid-flight active world switch / deletion / recreation
# ===========================================================================


@pytest.mark.asyncio
async def test_p1_r6_03_chat_image_generation_aborts_on_active_world_switch(
    tmp_path: Path,
) -> None:
    """[STUB: LLM/ImageGen] Switching active world to World B during message.image_generating
    (or mid-LLM / mid-image-gen / same-ID recreate) aborts World A directed-report image generation
    before any cross-world prompt mix or attachment, while direct compose_image_prompt_with_chat_main
    rejects cross-world targets and ordinary shared phone selfies keep working seamlessly."""
    db, settings = await _init_db_and_chars(tmp_path)
    try:
        world_svc = WorldService(db=db, settings=settings)
        timeline = TimelineService(db=db, settings=settings)

        pack_a = _make_world_pack(
            "world_a",
            name="星塔城",
            place_id="alpha_tower",
            room_id="alpha_hall",
            room_name="星塔大厅",
            bedroom_a_id="alpha_bed_a",
            bedroom_b_id="alpha_bed_b",
            visual_style_prompt="ALPHA_STYLE_ONLY, sunlit pastel watercolor",
        )
        pack_b = _make_world_pack(
            "world_b",
            name="暗潮都市",
            place_id="beta_dock",
            room_id="beta_hall",
            room_name="暗潮主厅",
            bedroom_a_id="beta_bed_a",
            bedroom_b_id="beta_bed_b",
            visual_style_prompt="BETA_STYLE_ONLY, dark rain cyberpunk neon",
        )
        await world_svc.import_world_pack(pack_a, activate=True)
        await world_svc.import_world_pack(pack_b, activate=False)

        alpha_row = await db.fetchone("SELECT created_at FROM worlds WHERE id = 'world_a'")
        assert alpha_row is not None
        alpha_created_at = str(alpha_row["created_at"]).strip()
        assert alpha_created_at

        # 1. Produce a REAL World A directed report in shared `phone:dm:char_a`
        await db.execute_write(
            "UPDATE character_states SET room_id = 'alpha_bed_a', sleep_state = 'awake' WHERE character_id = 'char_a'"
        )
        await db.execute_write(
            "UPDATE character_states SET room_id = 'alpha_bed_b', sleep_state = 'awake' WHERE character_id = 'char_b'"
        )
        await db.set_config("user_room_id", "alpha_hall")

        dir_llm_a = _StubDirectedLLM(
            report_text="SECRET_WORLD_A_DIRECTED_REPORT_R603：苏晴在星塔顶层留下暗号。"
        )
        dir_svc_a = DirectedSceneService(
            db=db,
            settings=settings,
            llm_client=dir_llm_a,
            timeline_service=timeline,
            push_dispatcher=_StubPushDispatcher(),
        )
        scene_a = await dir_svc_a.create_scene(
            initiator_id="char_a",
            target_id="char_b",
            directive="帮我给苏晴发消息问一下星塔顶层暗号",
            transport="phone",
            report_policy="always",
            max_turns=2,
            run_async=False,
        )
        assert scene_a["status"] == "completed"
        world_a_report = scene_a["report_message"]
        assert world_a_report is not None
        assert world_a_report["room_key"] == "phone:dm:char_a"
        assert "SECRET_WORLD_A_DIRECTED_REPORT_R603" in world_a_report["content"]

        # 2. Exact Codex R6 reproduction: start generate_image_for_message() with World A active,
        #    switch to World B (BETA_STYLE_ONLY) inside the async `message.image_generating` callback!
        prompt_llm_1 = _StubImagePromptLLM()
        img_gen_1 = _StubChatImageGenService(settings)
        switched_on_generating = False

        async def _switch_to_world_b_on_generating(
            event_type: str, _payload: dict[str, Any]
        ) -> None:
            nonlocal switched_on_generating
            if event_type == "message.image_generating" and not switched_on_generating:
                switched_on_generating = True
                await world_svc.activate_world("world_b")

        ws_hub_1 = _RecordingWSHub(on_broadcast=_switch_to_world_b_on_generating)

        with pytest.raises(AppError) as exc_switch:
            await generate_image_for_message(
                db=db,
                llm_client=prompt_llm_1,
                image_gen_service=img_gen_1,
                timeline_service=timeline,
                ws_hub=ws_hub_1,
                message_id=int(world_a_report["id"]),
                mode="selfie",
            )
        assert switched_on_generating is True
        assert exc_switch.value.code == "ERR_STALE_WORLD_INCARNATION"
        assert exc_switch.value.status_code == 409
        assert len(prompt_llm_1.calls) == 0
        assert len(img_gen_1.calls) == 0
        refreshed_report = await timeline.get_message(int(world_a_report["id"]))
        assert refreshed_report is not None
        assert refreshed_report.get("attachments") == []
        ev_types_1 = [ev for ev, _ in ws_hub_1.events]
        assert "message.image_generating" in ev_types_1
        assert "message.image_failed" in ev_types_1
        assert "message.image_ready" not in ev_types_1

        # 3. Direct compose_image_prompt_with_chat_main() MUST also fail closed in World B
        #    (both without expected_world_id, with stripped metadata dict, and with stale expected_world_id)
        primary_row = await db.fetchone("SELECT * FROM characters WHERE id = 'char_a'")
        assert primary_row is not None
        primary_char = dict(primary_row)

        prompt_llm_direct = _StubImagePromptLLM()
        with pytest.raises(AppError) as exc_direct_cross:
            await compose_image_prompt_with_chat_main(
                db,
                prompt_llm_direct,
                mode="selfie",
                backend_type="nai_native",
                target_msg=world_a_report,
                primary_char=primary_char,
            )
        assert exc_direct_cross.value.code == "ERR_CROSS_WORLD_MESSAGE"
        assert exc_direct_cross.value.status_code == 409
        assert len(prompt_llm_direct.calls) == 0

        # Forged/stripped dict with only DB id MUST still be caught via authoritative DB lookup
        stripped_target = {
            "id": int(world_a_report["id"]),
            "sender_id": "char_a",
            "content": "SECRET_WORLD_A_DIRECTED_REPORT_R603",
        }
        with pytest.raises(AppError) as exc_direct_stripped:
            await compose_image_prompt_with_chat_main(
                db,
                prompt_llm_direct,
                mode="selfie",
                backend_type="nai_native",
                target_msg=stripped_target,
                primary_char=primary_char,
            )
        assert exc_direct_stripped.value.code == "ERR_CROSS_WORLD_MESSAGE"
        assert len(prompt_llm_direct.calls) == 0

        # Stale expected_world_id passed while World B is active MUST raise ERR_STALE_WORLD_INCARNATION
        with pytest.raises(AppError) as exc_direct_stale:
            await compose_image_prompt_with_chat_main(
                db,
                prompt_llm_direct,
                mode="selfie",
                backend_type="nai_native",
                target_msg=world_a_report,
                primary_char=primary_char,
                expected_world_id="world_a",
                expected_world_created_at=alpha_created_at,
            )
        assert exc_direct_stale.value.code == "ERR_STALE_WORLD_INCARNATION"
        assert exc_direct_stale.value.status_code == 409
        assert len(prompt_llm_direct.calls) == 0

        # 4. Mid-LLM switch fence: switch to World B during prompt LLM -> image_gen backend NEVER invoked
        await world_svc.activate_world("world_a")

        async def _switch_during_prompt_llm(_kwargs: dict[str, Any], _call_num: int) -> None:
            await world_svc.activate_world("world_b")

        prompt_llm_mid = _StubImagePromptLLM(on_call=_switch_during_prompt_llm)
        img_gen_mid = _StubChatImageGenService(settings)
        ws_hub_mid = _RecordingWSHub()

        with pytest.raises(AppError) as exc_mid_llm:
            await generate_image_for_message(
                db=db,
                llm_client=prompt_llm_mid,
                image_gen_service=img_gen_mid,
                timeline_service=timeline,
                ws_hub=ws_hub_mid,
                message_id=int(world_a_report["id"]),
                mode="selfie",
            )
        assert exc_mid_llm.value.code == "ERR_STALE_WORLD_INCARNATION"
        assert len(prompt_llm_mid.calls) == 1
        # Even the prompt sent before the mid-LLM switch used ONLY World A style, never BETA_STYLE_ONLY
        mid_payload = str(prompt_llm_mid.calls[0]["system_prompt"]) + "\n" + "\n".join(
            str(m.get("content") or "") for m in prompt_llm_mid.calls[0]["messages"]
        )
        assert "BETA_STYLE_ONLY" not in mid_payload
        assert "ALPHA_STYLE_ONLY" in mid_payload
        assert len(img_gen_mid.calls) == 0
        refreshed_after_mid = await timeline.get_message(int(world_a_report["id"]))
        assert refreshed_after_mid is not None and refreshed_after_mid.get("attachments") == []

        # 5. Mid-ImageGen switch fence: switch to World B during image_gen -> attachment NEVER persisted
        await world_svc.activate_world("world_a")

        async def _switch_during_image_gen(_kwargs: dict[str, Any], _call_num: int) -> None:
            await world_svc.activate_world("world_b")

        prompt_llm_pre_attach = _StubImagePromptLLM()
        img_gen_pre_attach = _StubChatImageGenService(settings, on_generate=_switch_during_image_gen)
        ws_hub_pre_attach = _RecordingWSHub()

        with pytest.raises(AppError) as exc_pre_attach:
            await generate_image_for_message(
                db=db,
                llm_client=prompt_llm_pre_attach,
                image_gen_service=img_gen_pre_attach,
                timeline_service=timeline,
                ws_hub=ws_hub_pre_attach,
                message_id=int(world_a_report["id"]),
                mode="selfie",
            )
        assert exc_pre_attach.value.code == "ERR_STALE_WORLD_INCARNATION"
        assert len(img_gen_pre_attach.calls) == 1
        refreshed_after_attach = await timeline.get_message(int(world_a_report["id"]))
        assert refreshed_after_attach is not None and refreshed_after_attach.get("attachments") == []
        assert "message.image_ready" not in [ev for ev, _ in ws_hub_pre_attach.events]
        assert "message.image_failed" in [ev for ev, _ in ws_hub_pre_attach.events]

        # 6. Same-ID World A delete & recreate during message.image_generating MUST abort
        await world_svc.activate_world("world_a")
        world_a_room_msg = await timeline.append_message(
            channel="in_person",
            room_key="room:alpha_hall",
            room_id="alpha_hall",
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="旧星塔大厅里的一张留影。",
        )
        recreated = False

        async def _recreate_world_a_on_generating(
            event_type: str, _payload: dict[str, Any]
        ) -> None:
            nonlocal recreated
            if event_type == "message.image_generating" and not recreated:
                recreated = True
                await world_svc.activate_world("world_b")
                await world_svc.delete_world("world_a")
                pack_a_v2 = _make_world_pack(
                    "world_a",
                    name="重建星塔城",
                    place_id="alpha_tower_v2",
                    room_id="alpha_hall_v2",
                    room_name="新星塔大厅",
                    bedroom_a_id="alpha_bed_a_v2",
                    bedroom_b_id="alpha_bed_b_v2",
                    visual_style_prompt="RECREATED_ALPHA_V2_STYLE",
                )
                await world_svc.import_world_pack(pack_a_v2, activate=True)

        prompt_llm_recreate = _StubImagePromptLLM()
        img_gen_recreate = _StubChatImageGenService(settings)
        ws_hub_recreate = _RecordingWSHub(on_broadcast=_recreate_world_a_on_generating)

        with pytest.raises(AppError) as exc_recreate:
            await generate_image_for_message(
                db=db,
                llm_client=prompt_llm_recreate,
                image_gen_service=img_gen_recreate,
                timeline_service=timeline,
                ws_hub=ws_hub_recreate,
                message_id=int(world_a_room_msg["id"]),
                mode="scene",
            )
        assert recreated is True
        assert exc_recreate.value.code == "ERR_STALE_WORLD_INCARNATION"
        assert len(prompt_llm_recreate.calls) == 0
        assert len(img_gen_recreate.calls) == 0

        # 7. Ordinary untagged shared phone DM selfie keeps working across active world switch
        #    while pinned to a single consistent world style (no cross-world style mixing)
        shared_dm_reply = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            room_id=None,
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="ORDINARY_SHARED_SELFIE_R603：刚拍好一张日常自拍发给你！",
            metadata=None,
        )
        shared_switched = False

        async def _switch_to_world_b_for_shared(
            event_type: str, _payload: dict[str, Any]
        ) -> None:
            nonlocal shared_switched
            if event_type == "message.image_generating" and not shared_switched:
                shared_switched = True
                await world_svc.activate_world("world_b")

        prompt_llm_shared = _StubImagePromptLLM()
        img_gen_shared = _StubChatImageGenService(settings)
        ws_hub_shared = _RecordingWSHub(on_broadcast=_switch_to_world_b_for_shared)

        shared_res = await generate_image_for_message(
            db=db,
            llm_client=prompt_llm_shared,
            image_gen_service=img_gen_shared,
            timeline_service=timeline,
            ws_hub=ws_hub_shared,
            message_id=int(shared_dm_reply["id"]),
            mode="selfie",
        )
        assert shared_switched is True
        assert shared_res["ok"] is True
        assert len(prompt_llm_shared.calls) == 1
        assert len(img_gen_shared.calls) == 1
        shared_payload = str(prompt_llm_shared.calls[0]["system_prompt"]) + "\n" + "\n".join(
            str(m.get("content") or "") for m in prompt_llm_shared.calls[0]["messages"]
        )
        assert "RECREATED_ALPHA_V2_STYLE" in shared_payload
        assert "BETA_STYLE_ONLY" not in shared_payload
        assert "ORDINARY_SHARED_SELFIE_R603" in shared_payload
        saved_shared = await timeline.get_message(int(shared_dm_reply["id"]))
        assert saved_shared is not None and len(saved_shared.get("attachments") or []) == 1
    finally:
        await db.close()


# ===========================================================================
# 11. Codex R7 P1-R7-04: chat_image dispatch barriers (pre_prompt_llm /
#     pre_image_gen / pre_attach transactional enforcement) & initial active
#     world resolution fail-closed while preserving shared phone selfie exemption
# ===========================================================================


@pytest.mark.asyncio
async def test_p1_r7_04_chat_image_dispatch_barriers_fail_closed_and_tx_attachment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[STUB: LLM/ImageGen] Exhaustively verifies all 4 Codex R7 P1-R7-04 matrices:
    1. Concurrent `activate_world(world_b)` during `pre_prompt_llm` target reload (and post-SELECT
       generation barrier) -> 0 prompt LLM calls, 0 image backend calls, 0 attachments.
    2. Concurrent `activate_world(world_b)` during `pre_image_gen` target reload -> 0 image
       backend calls, 0 attachments.
    3. Concurrent `activate_world(world_b)` right at `pre_attach` persistence -> real
       `TimelineService.append_message_attachment` write tx rejects with `ERR_STALE_WORLD_INCARNATION`,
       unbinds `generated_images.message_id`, 0 attachments, never broadcasts `message.image_ready`.
    4. Transient initial active-world lookup exception followed by world switch -> world-scoped
       directed report fails closed (`ERR_STALE_WORLD_INCARNATION`, 0 LLM, 0 image gen, 0 attachments,
       `message.image_failed` broadcast), while ordinary untagged shared DM selfie succeeds cleanly.
    """
    db, settings = await _init_db_and_chars(tmp_path)
    try:
        world_svc = WorldService(db=db, settings=settings)
        timeline = TimelineService(db=db, settings=settings)

        pack_a = _make_world_pack(
            "world_a",
            name="星塔城",
            place_id="alpha_tower",
            room_id="alpha_hall",
            room_name="星塔大厅",
            bedroom_a_id="alpha_bed_a",
            bedroom_b_id="alpha_bed_b",
            visual_style_prompt="ALPHA_R704_STYLE_ONLY",
        )
        pack_b = _make_world_pack(
            "world_b",
            name="暗潮都市",
            place_id="beta_dock",
            room_id="beta_hall",
            room_name="暗潮主厅",
            bedroom_a_id="beta_bed_a",
            bedroom_b_id="beta_bed_b",
            visual_style_prompt="BETA_R704_STYLE_ONLY",
        )
        await world_svc.import_world_pack(pack_a, activate=True)
        await world_svc.import_world_pack(pack_b, activate=False)

        alpha_row = await db.fetchone("SELECT created_at FROM worlds WHERE id = 'world_a'")
        assert alpha_row is not None
        alpha_created_at = str(alpha_row["created_at"]).strip()
        assert alpha_created_at

        # Create a REAL World A directed report in shared `phone:dm:char_a`
        await db.execute_write(
            "UPDATE character_states SET room_id = 'alpha_bed_a', sleep_state = 'awake' WHERE character_id = 'char_a'"
        )
        await db.execute_write(
            "UPDATE character_states SET room_id = 'alpha_bed_b', sleep_state = 'awake' WHERE character_id = 'char_b'"
        )
        await db.set_config("user_room_id", "alpha_hall")

        dir_svc = DirectedSceneService(
            db=db,
            settings=settings,
            llm_client=_StubDirectedLLM(
                report_text="SECRET_WORLD_A_DIRECTED_REPORT_R704：星塔密室口令已确认。"
            ),
            timeline_service=timeline,
            push_dispatcher=_StubPushDispatcher(),
        )
        scene_a = await dir_svc.create_scene(
            initiator_id="char_a",
            target_id="char_b",
            directive="帮我向苏晴确认星塔密室口令",
            transport="phone",
            report_policy="always",
            max_turns=2,
            run_async=False,
        )
        assert scene_a["status"] == "completed"
        world_a_report = scene_a["report_message"]
        assert world_a_report is not None
        assert world_a_report["room_key"] == "phone:dm:char_a"
        report_id = int(world_a_report["id"])

        # Ordinary untagged shared phone DM reply (must remain exempt across world switches)
        shared_dm_reply = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            room_id=None,
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="ORDINARY_SHARED_SELFIE_R704：刚在窗边拍了一张日常自拍给你！",
            metadata=None,
        )
        shared_id = int(shared_dm_reply["id"])

        # Shared hooks that delegate 100% to the real functions while injecting deterministic
        # concurrent `activate_world("world_b")` at exact Codex R7 race windows.
        real_verify = chat_image_mod._verify_chat_image_world_incarnation
        real_probe = chat_image_mod._resolve_target_provenance_probe
        real_single_active = chat_image_mod._load_single_active_world_incarnation

        active_stage: dict[str, str | None] = {"stage": None}
        probe_switch_cfg: dict[str, Any] = {"target_stage": None, "fired": False}
        single_active_switch_cfg: dict[str, Any] = {"target_stage": None, "fired": False}

        async def _tracking_verify(*args: Any, **kwargs: Any) -> tuple[str, str]:
            prev_stage = active_stage["stage"]
            active_stage["stage"] = kwargs.get("stage")
            try:
                return await real_verify(*args, **kwargs)
            finally:
                active_stage["stage"] = prev_stage

        async def _racy_probe(*args: Any, **kwargs: Any) -> tuple[dict[str, Any], bool, bool]:
            res = await real_probe(*args, **kwargs)
            if (
                probe_switch_cfg["target_stage"] is not None
                and active_stage["stage"] == probe_switch_cfg["target_stage"]
                and not probe_switch_cfg["fired"]
            ):
                probe_switch_cfg["fired"] = True
                await world_svc.activate_world("world_b")
            return res

        async def _racy_single_active(*args: Any, **kwargs: Any) -> tuple[str, str]:
            res = await real_single_active(*args, **kwargs)
            if (
                single_active_switch_cfg["target_stage"] is not None
                and active_stage["stage"] == single_active_switch_cfg["target_stage"]
                and not single_active_switch_cfg["fired"]
            ):
                single_active_switch_cfg["fired"] = True
                # Simulate worst-case race: switch commits right after SELECT read world_a,
                # so ONLY the synchronous world-switch generation barrier can catch it!
                await world_svc.activate_world("world_b")
            return res

        monkeypatch.setattr(chat_image_mod, "_verify_chat_image_world_incarnation", _tracking_verify)
        monkeypatch.setattr(chat_image_mod, "_resolve_target_provenance_probe", _racy_probe)
        monkeypatch.setattr(
            chat_image_mod, "_load_single_active_world_incarnation", _racy_single_active
        )

        # ------------------------------------------------------------------
        # Matrix 1A: Concurrent activate_world(world_b) during pre_prompt_llm target reload
        # ------------------------------------------------------------------
        await world_svc.activate_world("world_a")
        probe_switch_cfg.update({"target_stage": "pre_prompt_llm", "fired": False})
        single_active_switch_cfg.update({"target_stage": None, "fired": False})

        prompt_llm_1a = _StubImagePromptLLM()
        img_gen_1a = _StubChatImageGenService(settings)
        ws_hub_1a = _RecordingWSHub()

        with pytest.raises(AppError) as exc_1a:
            await generate_image_for_message(
                db=db,
                llm_client=prompt_llm_1a,
                image_gen_service=img_gen_1a,
                timeline_service=timeline,
                ws_hub=ws_hub_1a,
                message_id=report_id,
                mode="selfie",
            )
        assert probe_switch_cfg["fired"] is True
        assert exc_1a.value.code == "ERR_STALE_WORLD_INCARNATION"
        assert exc_1a.value.status_code == 409
        assert len(prompt_llm_1a.calls) == 0
        assert len(img_gen_1a.calls) == 0
        msg_after_1a = await timeline.get_message(report_id)
        assert msg_after_1a is not None and msg_after_1a.get("attachments") == []
        ev_1a = [ev for ev, _ in ws_hub_1a.events]
        assert "message.image_failed" in ev_1a
        assert "message.image_ready" not in ev_1a

        # ------------------------------------------------------------------
        # Matrix 1B: Post-SELECT switch inside pre_prompt_llm caught by sync generation barrier
        # ------------------------------------------------------------------
        await world_svc.activate_world("world_a")
        probe_switch_cfg.update({"target_stage": None, "fired": False})
        single_active_switch_cfg.update({"target_stage": "pre_prompt_llm", "fired": False})

        prompt_llm_1b = _StubImagePromptLLM()
        img_gen_1b = _StubChatImageGenService(settings)
        ws_hub_1b = _RecordingWSHub()

        with pytest.raises(AppError) as exc_1b:
            await generate_image_for_message(
                db=db,
                llm_client=prompt_llm_1b,
                image_gen_service=img_gen_1b,
                timeline_service=timeline,
                ws_hub=ws_hub_1b,
                message_id=report_id,
                mode="selfie",
            )
        assert single_active_switch_cfg["fired"] is True
        assert exc_1b.value.code == "ERR_STALE_WORLD_INCARNATION"
        assert exc_1b.value.status_code == 409
        assert len(prompt_llm_1b.calls) == 0
        assert len(img_gen_1b.calls) == 0
        msg_after_1b = await timeline.get_message(report_id)
        assert msg_after_1b is not None and msg_after_1b.get("attachments") == []
        assert "message.image_ready" not in [ev for ev, _ in ws_hub_1b.events]
        assert "message.image_failed" in [ev for ev, _ in ws_hub_1b.events]

        # ------------------------------------------------------------------
        # Matrix 2: Concurrent activate_world(world_b) during pre_image_gen target reload
        # ------------------------------------------------------------------
        await world_svc.activate_world("world_a")
        probe_switch_cfg.update({"target_stage": "pre_image_gen", "fired": False})
        single_active_switch_cfg.update({"target_stage": None, "fired": False})

        prompt_llm_2 = _StubImagePromptLLM()
        img_gen_2 = _StubChatImageGenService(settings)
        ws_hub_2 = _RecordingWSHub()

        with pytest.raises(AppError) as exc_2:
            await generate_image_for_message(
                db=db,
                llm_client=prompt_llm_2,
                image_gen_service=img_gen_2,
                timeline_service=timeline,
                ws_hub=ws_hub_2,
                message_id=report_id,
                mode="selfie",
            )
        assert probe_switch_cfg["fired"] is True
        assert exc_2.value.code == "ERR_STALE_WORLD_INCARNATION"
        assert exc_2.value.status_code == 409
        assert len(prompt_llm_2.calls) == 1
        assert len(img_gen_2.calls) == 0
        msg_after_2 = await timeline.get_message(report_id)
        assert msg_after_2 is not None and msg_after_2.get("attachments") == []
        ev_2 = [ev for ev, _ in ws_hub_2.events]
        assert "message.image_failed" in ev_2
        assert "message.image_ready" not in ev_2

        # ------------------------------------------------------------------
        # Matrix 3: Concurrent activate_world(world_b) right at pre_attach write tx boundary
        # ------------------------------------------------------------------
        await world_svc.activate_world("world_a")
        probe_switch_cfg.update({"target_stage": None, "fired": False})
        single_active_switch_cfg.update({"target_stage": None, "fired": False})

        recorded_asset_ids: list[str] = []

        async def _seed_generated_image_row(kwargs: dict[str, Any], call_num: int) -> None:
            asset_id = f"gen_r5_stub_{call_num}"
            recorded_asset_ids.append(asset_id)
            await db.execute_write(
                """
                INSERT INTO generated_images
                  (id, character_id, message_id, kind, backend_type, model_id, prompt, created_at)
                VALUES (?, ?, ?, ?, 'nai_native', 'stub', 'stub prompt', ?)
                """,
                (
                    asset_id,
                    str(kwargs.get("character_id") or "char_a"),
                    int(kwargs.get("message_id") or report_id),
                    str(kwargs.get("kind") or "chat_selfie"),
                    utc_now_iso(),
                ),
            )

        real_append_att = timeline.append_message_attachment
        attach_capture: dict[str, Any] = {"fired": False, "kwargs": None}

        async def _racy_append_attachment(
            message_id: int,
            attachment: dict[str, Any],
            *,
            expected_world_id: str | None = None,
            expected_world_created_at: str | None = None,
        ) -> dict[str, Any] | None:
            attach_capture["kwargs"] = {
                "expected_world_id": expected_world_id,
                "expected_world_created_at": expected_world_created_at,
            }
            if not attach_capture["fired"]:
                attach_capture["fired"] = True
                # Fire switch AFTER pre_attach barrier already passed, immediately before
                # real TimelineService.append_message_attachment enters write_transaction()!
                await world_svc.activate_world("world_b")
            return await real_append_att(
                message_id,
                attachment,
                expected_world_id=expected_world_id,
                expected_world_created_at=expected_world_created_at,
            )

        monkeypatch.setattr(timeline, "append_message_attachment", _racy_append_attachment)

        prompt_llm_3 = _StubImagePromptLLM()
        img_gen_3 = _StubChatImageGenService(settings, on_generate=_seed_generated_image_row)
        ws_hub_3 = _RecordingWSHub()

        with pytest.raises(AppError) as exc_3:
            await generate_image_for_message(
                db=db,
                llm_client=prompt_llm_3,
                image_gen_service=img_gen_3,
                timeline_service=timeline,
                ws_hub=ws_hub_3,
                message_id=report_id,
                mode="selfie",
            )
        assert attach_capture["fired"] is True
        assert attach_capture["kwargs"] == {
            "expected_world_id": "world_a",
            "expected_world_created_at": alpha_created_at,
        }
        assert exc_3.value.code == "ERR_STALE_WORLD_INCARNATION"
        assert exc_3.value.status_code == 409
        assert len(img_gen_3.calls) == 1
        msg_after_3 = await timeline.get_message(report_id)
        assert msg_after_3 is not None and msg_after_3.get("attachments") == []
        # Verify generated_images.message_id was cleanly unbound after tx rejection
        assert len(recorded_asset_ids) == 1
        gen_row_3 = await db.fetchone(
            "SELECT message_id FROM generated_images WHERE id = ?",
            (recorded_asset_ids[0],),
        )
        assert gen_row_3 is not None and gen_row_3["message_id"] is None
        ev_3 = [ev for ev, _ in ws_hub_3.events]
        assert "message.image_failed" in ev_3
        assert "message.image_ready" not in ev_3

        # Restore real append_message_attachment for Matrix 4
        monkeypatch.setattr(timeline, "append_message_attachment", real_append_att)

        # ------------------------------------------------------------------
        # Matrix 4: Transient initial active-world lookup exception followed by world switch
        #   - 4A: World-scoped directed report MUST fail closed (0 LLM, 0 image gen, 0 attachments)
        #   - 4B: Direct compose_image_prompt_with_chat_main MUST also fail closed (0 LLM)
        #   - 4C: Ordinary untagged shared DM selfie MUST still succeed seamlessly
        # ------------------------------------------------------------------
        real_get_config = db.get_config

        def _install_transient_active_world_fault() -> dict[str, bool]:
            state = {"failed": False}

            async def _faulty_get_config(key: str, default: Any = None) -> Any:
                if key == "active_world_id" and not state["failed"]:
                    state["failed"] = True
                    await world_svc.activate_world("world_b")
                    raise RuntimeError("simulated transient active_world_id read error")
                return await real_get_config(key, default)

            monkeypatch.setattr(db, "get_config", _faulty_get_config)
            return state

        # 4A: generate_image_for_message on World A directed report -> fail-closed
        await world_svc.activate_world("world_a")
        fault_4a = _install_transient_active_world_fault()
        prompt_llm_4a = _StubImagePromptLLM()
        img_gen_4a = _StubChatImageGenService(settings)
        ws_hub_4a = _RecordingWSHub()

        with pytest.raises(AppError) as exc_4a:
            await generate_image_for_message(
                db=db,
                llm_client=prompt_llm_4a,
                image_gen_service=img_gen_4a,
                timeline_service=timeline,
                ws_hub=ws_hub_4a,
                message_id=report_id,
                mode="selfie",
            )
        assert fault_4a["failed"] is True
        assert exc_4a.value.code == "ERR_STALE_WORLD_INCARNATION"
        assert exc_4a.value.status_code == 409
        assert "无法确认当前活跃世界" in exc_4a.value.message
        assert len(prompt_llm_4a.calls) == 0
        assert len(img_gen_4a.calls) == 0
        msg_after_4a = await timeline.get_message(report_id)
        assert msg_after_4a is not None and msg_after_4a.get("attachments") == []
        ev_4a = [ev for ev, _ in ws_hub_4a.events]
        assert "message.image_failed" in ev_4a
        assert "message.image_ready" not in ev_4a

        # 4B: Direct compose_image_prompt_with_chat_main on World A directed report -> fail-closed
        monkeypatch.setattr(db, "get_config", real_get_config)
        await world_svc.activate_world("world_a")
        primary_row = await db.fetchone("SELECT * FROM characters WHERE id = 'char_a'")
        assert primary_row is not None
        fault_4b = _install_transient_active_world_fault()
        prompt_llm_4b = _StubImagePromptLLM()

        with pytest.raises(AppError) as exc_4b:
            await compose_image_prompt_with_chat_main(
                db,
                prompt_llm_4b,
                mode="selfie",
                backend_type="nai_native",
                target_msg=world_a_report,
                primary_char=dict(primary_row),
            )
        assert fault_4b["failed"] is True
        assert exc_4b.value.code == "ERR_STALE_WORLD_INCARNATION"
        assert exc_4b.value.status_code == 409
        assert len(prompt_llm_4b.calls) == 0

        # 4C: Ordinary untagged shared DM selfie under exact same transient fault + world switch -> SUCCEEDS
        monkeypatch.setattr(db, "get_config", real_get_config)
        await world_svc.activate_world("world_a")
        fault_4c = _install_transient_active_world_fault()
        prompt_llm_4c = _StubImagePromptLLM()
        img_gen_4c = _StubChatImageGenService(settings)
        ws_hub_4c = _RecordingWSHub()

        res_4c = await generate_image_for_message(
            db=db,
            llm_client=prompt_llm_4c,
            image_gen_service=img_gen_4c,
            timeline_service=timeline,
            ws_hub=ws_hub_4c,
            message_id=shared_id,
            mode="selfie",
        )
        assert fault_4c["failed"] is True
        assert res_4c["ok"] is True
        assert len(prompt_llm_4c.calls) == 1
        assert len(img_gen_4c.calls) == 1
        saved_shared_4c = await timeline.get_message(shared_id)
        assert saved_shared_4c is not None and len(saved_shared_4c.get("attachments") or []) == 1
        ev_4c = [ev for ev, _ in ws_hub_4c.events]
        assert "message.image_ready" in ev_4c
        assert "message.image_failed" not in ev_4c
    finally:
        await db.close()


# ===========================================================================
# 12. Codex R8 P1-R8-03: Production LLMClient pre-HTTP dispatch guard &
#     zero-retry/zero-fallback ERR_STALE_WORLD_INCARNATION passthrough
# ===========================================================================


@pytest.mark.asyncio
async def test_p1_r8_03_production_llm_client_blocks_http_dispatch_and_fallback_on_world_switch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[STUB: HTTP MockTransport] Verifies real production LLMClient + chat_image.compose_image_prompt_with_chat_main:
    When WorldService.activate_world(world_b) commits during async resolve_route():
    - stream_chat() raises 409 ERR_STALE_WORLD_INCARNATION with 0 HTTP requests (0 primary, 0 fallback) and 0 error traces.
    - complete() raises 409 ERR_STALE_WORLD_INCARNATION with 0 HTTP requests (0 primary, 0 fallback) and 0 error traces.
    - compose_image_prompt_with_chat_main() wired to real LLMClient raises 409 ERR_STALE_WORLD_INCARNATION with 0 HTTP POSTs.
    """
    db, settings = await _init_db_and_chars(tmp_path)
    llm_client: LLMClient | None = None
    try:
        world_svc = WorldService(db=db, settings=settings)
        timeline = TimelineService(db=db, settings=settings)
        secrets = SecretManager(settings.secret_path)
        wire_inspector = WireInspector(db=db, settings=settings)

        pack_a = _make_world_pack(
            "world_a",
            name="星塔城",
            place_id="alpha_tower",
            room_id="alpha_hall",
            room_name="星塔大厅",
            bedroom_a_id="alpha_bed_a",
            bedroom_b_id="alpha_bed_b",
            visual_style_prompt="ALPHA_R803_STYLE",
        )
        pack_b = _make_world_pack(
            "world_b",
            name="暗潮都市",
            place_id="beta_dock",
            room_id="beta_hall",
            room_name="暗潮主厅",
            bedroom_a_id="beta_bed_a",
            bedroom_b_id="beta_bed_b",
            visual_style_prompt="BETA_R803_STYLE",
        )
        await world_svc.import_world_pack(pack_a, activate=True)
        await world_svc.import_world_pack(pack_b, activate=False)

        # Configure real primary + fallback OpenAI-compatible providers and routes
        now = utc_now_iso()
        primary_key_enc = secrets.encrypt("sk-primary-test-key-r803")
        fallback_key_enc = secrets.encrypt("sk-fallback-test-key-r803")
        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO providers
                  (id, name, protocol, base_url, api_key_enc, is_aether_tunnel, extra_headers_json, models_json, enabled, created_at, updated_at)
                VALUES
                  ('prov_primary_r8', 'Primary R8', 'openai_chat', 'https://primary.r8.local/v1', ?, 0, '{}', '["primary-model"]', 1, ?, ?),
                  ('prov_fallback_r8', 'Fallback R8', 'openai_chat', 'https://fallback.r8.local/v1', ?, 0, '{}', '["fallback-model"]', 1, ?, ?)
                """,
                (primary_key_enc, now, now, fallback_key_enc, now, now),
            )
            for purpose in ("chat_main", "chat_image_prompt"):
                await conn.execute(
                    """
                    INSERT INTO model_routes
                      (purpose, provider_id, provider_key_id, model_id, params_json, updated_at,
                       fallback_provider_id, fallback_provider_key_id, fallback_model_id)
                    VALUES (?, 'prov_primary_r8', NULL, 'primary-model', '{}', ?,
                            'prov_fallback_r8', NULL, 'fallback-model')
                    ON CONFLICT(purpose) DO UPDATE SET
                      provider_id = excluded.provider_id,
                      provider_key_id = excluded.provider_key_id,
                      model_id = excluded.model_id,
                      params_json = excluded.params_json,
                      updated_at = excluded.updated_at,
                      fallback_provider_id = excluded.fallback_provider_id,
                      fallback_provider_key_id = excluded.fallback_provider_key_id,
                      fallback_model_id = excluded.fallback_model_id
                    """,
                    (purpose, now),
                )

        http_requests: list[httpx.Request] = []
        mock_mode: dict[str, Any] = {"status_code": 200, "on_request": None}

        async def _mock_handler(request: httpx.Request) -> httpx.Response:
            http_requests.append(request)
            hook = mock_mode.get("on_request")
            if callable(hook):
                hook_res = hook(request)
                if asyncio.iscoroutine(hook_res):
                    await hook_res
            status_code = int(mock_mode.get("status_code") or 200)
            if status_code != 200:
                return httpx.Response(status_code, text="simulated upstream error")
            sse_body = (
                'data: {"choices":[{"delta":{"content":"1girl, solo, selfie, smiling"}}]}\n\n'
                "data: [DONE]\n\n"
            )
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=sse_body.encode("utf-8"),
            )

        http_client = httpx.AsyncClient(transport=httpx.MockTransport(_mock_handler))
        llm_client = LLMClient(
            db=db,
            secrets=secrets,
            wire_inspector=wire_inspector,
            settings=settings,
            http_client=http_client,
            owns_http_client=True,
            primary_retry_backoff_s=0.0,
        )

        real_resolve_route = llm_client.resolve_route
        switch_state: dict[str, bool] = {"armed": False, "fired": False}

        async def _switching_resolve_route(purpose: str) -> Any:
            resolved = await real_resolve_route(purpose)
            if switch_state["armed"] and not switch_state["fired"]:
                switch_state["fired"] = True
                await world_svc.activate_world("world_b")
            return resolved

        monkeypatch.setattr(llm_client, "resolve_route", _switching_resolve_route)

        def _make_world_a_guard(expected_gen: int) -> Any:
            async def _guard() -> None:
                if get_world_switch_generation(db) != expected_gen:
                    raise AppError(
                        "ERR_STALE_WORLD_INCARNATION",
                        "当前活跃世界已切换，已取消过期 LLM 请求",
                        status_code=409,
                    )
                cur_wid = str(await db.get_config("active_world_id", "") or "").strip()
                if cur_wid != "world_a":
                    raise AppError(
                        "ERR_STALE_WORLD_INCARNATION",
                        "当前活跃世界已切换，已取消过期 LLM 请求",
                        status_code=409,
                    )
                if get_world_switch_generation(db) != expected_gen:
                    raise AppError(
                        "ERR_STALE_WORLD_INCARNATION",
                        "当前活跃世界已切换，已取消过期 LLM 请求",
                        status_code=409,
                    )

            return _guard

        assert chat_image_mod._supports_kwarg(llm_client.complete, "pre_request_guard") is True

        # 1A. Real LLMClient.stream_chat() with primary + fallback routes configured
        await world_svc.activate_world("world_a")
        gen_stream = get_world_switch_generation(db)
        switch_state.update({"armed": True, "fired": False})

        with pytest.raises(AppError) as exc_stream:
            async for _chunk in llm_client.stream_chat(
                purpose="chat_main",
                system_prompt="World A prompt",
                messages=[{"role": "user", "content": "hello from world A"}],
                manifest={"task": "r8_03_stream_test"},
                allow_fallback=True,
                pre_request_guard=_make_world_a_guard(gen_stream),
            ):
                pass
        assert switch_state["fired"] is True
        assert exc_stream.value.code == "ERR_STALE_WORLD_INCARNATION"
        assert exc_stream.value.status_code == 409
        assert len(http_requests) == 0
        trace_cnt_1 = await db.fetchone("SELECT COUNT(*) AS cnt FROM llm_call_traces")
        assert trace_cnt_1 is not None and int(trace_cnt_1["cnt"]) == 0

        # 1B. Real LLMClient.complete() with primary + fallback routes configured
        await world_svc.activate_world("world_a")
        gen_complete = get_world_switch_generation(db)
        switch_state.update({"armed": True, "fired": False})

        with pytest.raises(AppError) as exc_complete:
            await llm_client.complete(
                purpose="chat_main",
                system_prompt="World A prompt",
                messages=[{"role": "user", "content": "hello from world A"}],
                manifest={"task": "r8_03_complete_test"},
                allow_fallback=True,
                pre_request_guard=_make_world_a_guard(gen_complete),
            )
        assert switch_state["fired"] is True
        assert exc_complete.value.code == "ERR_STALE_WORLD_INCARNATION"
        assert exc_complete.value.status_code == 409
        assert len(http_requests) == 0
        trace_cnt_2 = await db.fetchone("SELECT COUNT(*) AS cnt FROM llm_call_traces")
        assert trace_cnt_2 is not None and int(trace_cnt_2["cnt"]) == 0

        # 1C. Real compose_image_prompt_with_chat_main() + real LLMClient + MockTransport
        await world_svc.activate_world("world_a")
        world_a_room_msg = await timeline.append_message(
            channel="in_person",
            room_key="room:alpha_hall",
            room_id="alpha_hall",
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="星塔大厅里的阳光刚好照在画册上。",
        )
        primary_row = await db.fetchone("SELECT * FROM characters WHERE id = 'char_a'")
        assert primary_row is not None

        switch_state.update({"armed": True, "fired": False})
        with pytest.raises(AppError) as exc_compose:
            await compose_image_prompt_with_chat_main(
                db,
                llm_client,
                mode="selfie",
                backend_type="nai_native",
                target_msg=world_a_room_msg,
                primary_char=dict(primary_row),
            )
        assert switch_state["fired"] is True
        assert exc_compose.value.code == "ERR_STALE_WORLD_INCARNATION"
        assert exc_compose.value.status_code == 409
        assert len(http_requests) == 0
        trace_cnt_3 = await db.fetchone("SELECT COUNT(*) AS cnt FROM llm_call_traces")
        assert trace_cnt_3 is not None and int(trace_cnt_3["cnt"]) == 0

        # 1D. Primary HTTP 500 + world switch mid-request -> MUST NOT retry primary or dispatch fallback
        await world_svc.activate_world("world_a")
        gen_mid = get_world_switch_generation(db)
        switch_state.update({"armed": False, "fired": False})
        mid_switched = {"done": False}

        async def _switch_during_primary_500(_req: httpx.Request) -> None:
            if not mid_switched["done"]:
                mid_switched["done"] = True
                await world_svc.activate_world("world_b")

        mock_mode.update({"status_code": 500, "on_request": _switch_during_primary_500})
        emitted_kinds: list[str] = []
        with pytest.raises(AppError) as exc_mid_500:
            async for ch in llm_client.stream_chat(
                purpose="chat_main",
                system_prompt="World A prompt",
                messages=[{"role": "user", "content": "mid-request switch"}],
                manifest={"task": "r8_03_mid_500_test"},
                allow_fallback=True,
                pre_request_guard=_make_world_a_guard(gen_mid),
            ):
                emitted_kinds.append(ch.kind)
        assert mid_switched["done"] is True
        assert exc_mid_500.value.code == "ERR_STALE_WORLD_INCARNATION"
        assert exc_mid_500.value.status_code == 409
        assert len(http_requests) == 1
        assert "primary.r8.local" in str(http_requests[0].url)
        assert "reset" not in emitted_kinds

        # 1E. Ordinary shared phone DM in compose_image_prompt_with_chat_main + real LLMClient:
        #     - World switch A -> B during resolve_route still succeeds (shared phone exemption)
        #     - Deleting & recreating pinned World A during resolve_route aborts with 0 HTTP POSTs
        mock_mode.update({"status_code": 200, "on_request": None})
        http_requests.clear()
        await world_svc.activate_world("world_a")
        shared_dm_msg = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            room_id=None,
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="ORDINARY_SHARED_SELFIE_R803：给你发一张日常自拍！",
            metadata=None,
        )
        switch_state.update({"armed": True, "fired": False})
        composed_shared = await compose_image_prompt_with_chat_main(
            db,
            llm_client,
            mode="selfie",
            backend_type="nai_native",
            target_msg=shared_dm_msg,
            primary_char=dict(primary_row),
        )
        assert switch_state["fired"] is True
        assert "1girl" in composed_shared.prompt
        assert len(http_requests) == 1

        # Recreate pinned World A during resolve_route -> shared phone pinned incarnation mismatch aborts with 0 HTTP POSTs
        http_requests.clear()
        await world_svc.activate_world("world_a")
        recreate_state = {"fired": False}

        async def _recreating_resolve_route(purpose: str) -> Any:
            resolved = await real_resolve_route(purpose)
            if not recreate_state["fired"]:
                recreate_state["fired"] = True
                await world_svc.activate_world("world_b")
                await world_svc.delete_world("world_a")
                pack_a_v2 = _make_world_pack(
                    "world_a",
                    name="重建星塔城",
                    place_id="alpha_tower_v2",
                    room_id="alpha_hall_v2",
                    room_name="新星塔大厅",
                    bedroom_a_id="alpha_bed_a_v2",
                    bedroom_b_id="alpha_bed_b_v2",
                    visual_style_prompt="ALPHA_V2_R803_STYLE",
                )
                await world_svc.import_world_pack(pack_a_v2, activate=True)
            return resolved

        monkeypatch.setattr(llm_client, "resolve_route", _recreating_resolve_route)
        with pytest.raises(AppError) as exc_shared_recreate:
            await compose_image_prompt_with_chat_main(
                db,
                llm_client,
                mode="selfie",
                backend_type="nai_native",
                target_msg=shared_dm_msg,
                primary_char=dict(primary_row),
            )
        assert recreate_state["fired"] is True
        assert exc_shared_recreate.value.code == "ERR_STALE_WORLD_INCARNATION"
        assert exc_shared_recreate.value.status_code == 409
        assert len(http_requests) == 0
    finally:
        if llm_client is not None:
            await llm_client.aclose()
        await db.close()


# ===========================================================================
# 13. Codex R8 P1-R8-04: Production ImageGenService pre-provider dispatch guard
#     closing the internal get_raw_config() async window while preserving
#     ordinary shared phone selfie exemption
# ===========================================================================


_MINIMAL_VALID_PNG_1X1 = (
    b"\x89PNG\r\n\x1a\n"
    b"\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00\x1f\x15\xc4\x89"
    b"\x00\x00\x00\nIDATx\x9cc\x00\x01\x00\x00\x05\x00\x01\r\n-\xb4"
    b"\x00\x00\x00\x00IEND\xaeB`\x82"
)


class _RecordingMockImageProvider:
    """[STUB: ImageGen Provider] Records real provider.generate() & aclose() calls."""

    def __init__(self, *, on_generate: Any = None) -> None:
        self.generate_calls: list[ImageGenRequest] = []
        self.aclose_calls: int = 0
        self._on_generate = on_generate

    async def generate(self, req: ImageGenRequest) -> ImageGenResult:
        self.generate_calls.append(req)
        if self._on_generate is not None:
            hook_res = self._on_generate(req, len(self.generate_calls))
            if asyncio.iscoroutine(hook_res):
                await hook_res
        return ImageGenResult(
            backend="nai_native",
            model=req.model or "nai-diffusion-4-5-full",
            final_prompt=req.prompt,
            negative_prompt=req.negative_prompt,
            seed=123456,
            elapsed_ms=25,
            images=[
                GeneratedImageBytes(
                    data=_MINIMAL_VALID_PNG_1X1,
                    mime="image/png",
                    ext="png",
                    width=1,
                    height=1,
                )
            ],
            meta={},
        )

    async def aclose(self) -> None:
        self.aclose_calls += 1


@pytest.mark.asyncio
async def test_p1_r8_04_production_image_gen_service_blocks_provider_dispatch_on_world_switch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[STUB: LLM/ImageGen Provider] Verifies real production ImageGenService + generate_image_for_message():
    a) World-scoped room message: switching to World B inside ImageGenService.get_raw_config() during
       generate_image() aborts with 409 ERR_STALE_WORLD_INCARNATION, provider.generate() calls == 0,
       provider.aclose() cleanly executed, and timeline_messages.attachments_json remains empty.
    b) Ordinary shared phone selfie (target_is_shared_phone=True): exact same world switch during
       ImageGenService.get_raw_config() still dispatches provider and persists attachment cleanly.
    """
    db, settings = await _init_db_and_chars(tmp_path)
    try:
        world_svc = WorldService(db=db, settings=settings)
        timeline = TimelineService(db=db, settings=settings)
        secrets = SecretManager(settings.secret_path)

        pack_a = _make_world_pack(
            "world_a",
            name="星塔城",
            place_id="alpha_tower",
            room_id="alpha_hall",
            room_name="星塔大厅",
            bedroom_a_id="alpha_bed_a",
            bedroom_b_id="alpha_bed_b",
            visual_style_prompt="ALPHA_R804_STYLE",
        )
        pack_b = _make_world_pack(
            "world_b",
            name="暗潮都市",
            place_id="beta_dock",
            room_id="beta_hall",
            room_name="暗潮主厅",
            bedroom_a_id="beta_bed_a",
            bedroom_b_id="beta_bed_b",
            visual_style_prompt="BETA_R804_STYLE",
        )
        await world_svc.import_world_pack(pack_a, activate=True)
        await world_svc.import_world_pack(pack_b, activate=False)

        # Enable real image_gen_config in SQLite
        await db.set_config(
            "image_gen_config",
            {
                "enabled": True,
                "active_backend": "nai_native",
                "nai_native": {
                    "enable_char_reference": False,
                    "enable_user_char_reference": False,
                },
            },
        )

        mock_provider = _RecordingMockImageProvider()
        image_gen_svc = ImageGenService(
            db=db,
            settings=settings,
            secrets=secrets,
            provider_factory=lambda _backend, _ctx: mock_provider,
        )

        real_generate_image = image_gen_svc.generate_image
        real_get_raw_config = image_gen_svc.get_raw_config
        assert chat_image_mod._supports_kwarg(real_generate_image, "pre_dispatch_guard") is True
        switch_ctx: dict[str, bool] = {"in_generate_image": False, "armed": False, "fired": False}

        @functools.wraps(real_generate_image)
        async def _tracked_generate_image(*args: Any, **kwargs: Any) -> dict[str, Any]:
            switch_ctx["in_generate_image"] = True
            try:
                return await real_generate_image(*args, **kwargs)
            finally:
                switch_ctx["in_generate_image"] = False

        async def _switching_get_raw_config() -> dict[str, Any]:
            cfg = await real_get_raw_config()
            if switch_ctx["in_generate_image"] and switch_ctx["armed"] and not switch_ctx["fired"]:
                switch_ctx["fired"] = True
                await world_svc.activate_world("world_b")
            return cfg

        monkeypatch.setattr(image_gen_svc, "generate_image", _tracked_generate_image)
        monkeypatch.setattr(image_gen_svc, "get_raw_config", _switching_get_raw_config)

        # Part A: World-scoped room message -> MUST abort before provider.generate() (0 calls)
        world_a_room_msg = await timeline.append_message(
            channel="in_person",
            room_key="room:alpha_hall",
            room_id="alpha_hall",
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="星塔大厅里的午后光线特别温柔。",
        )
        room_msg_id = int(world_a_room_msg["id"])

        prompt_llm_a = _StubImagePromptLLM(
            output_prompt=json.dumps(
                {
                    "framing_mode": "solo_scene",
                    "includes_protagonist": False,
                    "prompt": "1girl, solo, sunlit star tower hall, warm afternoon light",
                    "char_captions": [],
                },
                ensure_ascii=False,
            )
        )
        ws_hub_a = _RecordingWSHub()
        switch_ctx.update({"armed": True, "fired": False})

        with pytest.raises(AppError) as exc_room:
            await generate_image_for_message(
                db=db,
                llm_client=prompt_llm_a,
                image_gen_service=image_gen_svc,
                timeline_service=timeline,
                ws_hub=ws_hub_a,
                message_id=room_msg_id,
                mode="scene",
            )

        assert switch_ctx["fired"] is True
        assert exc_room.value.code == "ERR_STALE_WORLD_INCARNATION"
        assert exc_room.value.status_code == 409
        assert len(mock_provider.generate_calls) == 0
        assert mock_provider.aclose_calls == 1
        raw_room_row = await db.fetchone(
            "SELECT attachments_json FROM timeline_messages WHERE id = ?",
            (room_msg_id,),
        )
        assert raw_room_row is not None
        assert json.loads(raw_room_row["attachments_json"] or "[]") == []
        ev_a = [ev for ev, _ in ws_hub_a.events]
        assert "message.image_failed" in ev_a
        assert "message.image_ready" not in ev_a

        # Part B: Ordinary shared phone selfie (target_is_shared_phone=True) -> MUST remain exempt
        await world_svc.activate_world("world_a")
        shared_dm_msg = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            room_id=None,
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="ORDINARY_SHARED_SELFIE_R804：刚在窗边拍了一张自拍给你！",
            metadata=None,
        )
        shared_msg_id = int(shared_dm_msg["id"])

        prompt_llm_b = _StubImagePromptLLM(
            output_prompt="1girl, solo, selfie, smiling by window, cozy afternoon"
        )
        ws_hub_b = _RecordingWSHub()
        switch_ctx.update({"armed": True, "fired": False})

        shared_res = await generate_image_for_message(
            db=db,
            llm_client=prompt_llm_b,
            image_gen_service=image_gen_svc,
            timeline_service=timeline,
            ws_hub=ws_hub_b,
            message_id=shared_msg_id,
            mode="selfie",
        )

        assert switch_ctx["fired"] is True
        assert shared_res["ok"] is True
        assert len(mock_provider.generate_calls) == 1
        assert mock_provider.aclose_calls == 2
        raw_shared_row = await db.fetchone(
            "SELECT attachments_json FROM timeline_messages WHERE id = ?",
            (shared_msg_id,),
        )
        assert raw_shared_row is not None
        shared_atts = json.loads(raw_shared_row["attachments_json"] or "[]")
        assert len(shared_atts) == 1
        ev_b = [ev for ev, _ in ws_hub_b.events]
        assert "message.image_ready" in ev_b
        assert "message.image_failed" not in ev_b
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_p1_r8_03_turn_orchestrator_with_production_llm_client_zero_http_on_world_switch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[STUB: HTTP MockTransport] End-to-end verification of TurnOrchestrator wired directly to
    the REAL production LLMClient + httpx.MockTransport (primary + fallback routes):
    When WorldService.activate_world(world_b) commits during LLMClient.resolve_route() inside
    a World A room turn, ZERO HTTP POST requests hit the mock transport (0 primary, 0 fallback),
    ZERO error traces are written, and the orchestrator emits `superseded` (`stale_world_incarnation`).
    """
    db, settings = await _init_db_and_chars(tmp_path)
    llm_client: LLMClient | None = None
    try:
        world_svc = WorldService(db=db, settings=settings)
        timeline = TimelineService(db=db, settings=settings)
        composer = PromptComposer(db=db, settings=settings, timeline_service=timeline)
        secrets = SecretManager(settings.secret_path)
        wire_inspector = WireInspector(db=db, settings=settings)

        pack_a = _make_world_pack(
            "world_a",
            name="星塔城",
            place_id="alpha_tower",
            room_id="alpha_hall",
            room_name="星塔大厅",
            bedroom_a_id="alpha_bed_a",
            bedroom_b_id="alpha_bed_b",
            visual_style_prompt="ALPHA_ORCH_R803",
        )
        pack_b = _make_world_pack(
            "world_b",
            name="暗潮都市",
            place_id="beta_dock",
            room_id="beta_hall",
            room_name="暗潮主厅",
            bedroom_a_id="beta_bed_a",
            bedroom_b_id="beta_bed_b",
            visual_style_prompt="BETA_ORCH_R803",
        )
        await world_svc.import_world_pack(pack_a, activate=True)
        await world_svc.import_world_pack(pack_b, activate=False)

        now = utc_now_iso()
        p_key = secrets.encrypt("sk-orch-primary-r803")
        f_key = secrets.encrypt("sk-orch-fallback-r803")
        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO providers
                  (id, name, protocol, base_url, api_key_enc, is_aether_tunnel, extra_headers_json, models_json, enabled, created_at, updated_at)
                VALUES
                  ('prov_orch_p_r8', 'Orch Primary R8', 'openai_chat', 'https://orch-primary.r8.local/v1', ?, 0, '{}', '["orch-p"]', 1, ?, ?),
                  ('prov_orch_f_r8', 'Orch Fallback R8', 'openai_chat', 'https://orch-fallback.r8.local/v1', ?, 0, '{}', '["orch-f"]', 1, ?, ?)
                """,
                (p_key, now, now, f_key, now, now),
            )
            await conn.execute(
                """
                INSERT INTO model_routes
                  (purpose, provider_id, provider_key_id, model_id, params_json, updated_at,
                   fallback_provider_id, fallback_provider_key_id, fallback_model_id)
                VALUES ('chat_main', 'prov_orch_p_r8', NULL, 'orch-p', '{}', ?,
                        'prov_orch_f_r8', NULL, 'orch-f')
                ON CONFLICT(purpose) DO UPDATE SET
                  provider_id = excluded.provider_id,
                  provider_key_id = excluded.provider_key_id,
                  model_id = excluded.model_id,
                  params_json = excluded.params_json,
                  updated_at = excluded.updated_at,
                  fallback_provider_id = excluded.fallback_provider_id,
                  fallback_provider_key_id = excluded.fallback_provider_key_id,
                  fallback_model_id = excluded.fallback_model_id
                """,
                (now,),
            )
            await conn.execute(
                "UPDATE character_states SET room_id = 'alpha_hall' WHERE character_id = 'char_a'"
            )
        await db.set_config("user_room_id", "alpha_hall")

        http_requests: list[httpx.Request] = []

        async def _mock_handler(request: httpx.Request) -> httpx.Response:
            http_requests.append(request)
            sse = 'data: {"choices":[{"delta":{"content":"SHOULD_NEVER_BE_SENT"}}]}\n\n' "data: [DONE]\n\n"
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse.encode("utf-8"))

        http_client = httpx.AsyncClient(transport=httpx.MockTransport(_mock_handler))
        llm_client = LLMClient(
            db=db,
            secrets=secrets,
            wire_inspector=wire_inspector,
            settings=settings,
            http_client=http_client,
            owns_http_client=True,
            primary_retry_backoff_s=0.0,
        )

        real_resolve_route = llm_client.resolve_route
        switched = {"fired": False}

        async def _switch_during_resolve_route(purpose: str) -> Any:
            resolved = await real_resolve_route(purpose)
            if purpose == "chat_main" and not switched["fired"]:
                switched["fired"] = True
                await world_svc.activate_world("world_b")
            return resolved

        monkeypatch.setattr(llm_client, "resolve_route", _switch_during_resolve_route)

        orchestrator = TurnOrchestrator(
            db=db,
            settings=settings,
            llm_client=llm_client,
            prompt_composer=composer,
            timeline_service=timeline,
        )

        run, q = await orchestrator.start_send_turn(
            channel="in_person",
            room_key="room:alpha_hall",
            room_id="alpha_hall",
            visible_char_ids=["char_a"],
            content="WORLD_A_SECRET_MARKER_R803_ORCH 一起看星星吧",
        )
        events: list[dict[str, Any]] = []
        while True:
            ev = await asyncio.wait_for(q.get(), timeout=5.0)
            if ev is None:
                break
            events.append(ev)
        await asyncio.wait_for(run.done_event.wait(), timeout=5.0)
        await orchestrator.flush_post_turn_tasks(timeout=2.0)

        assert switched["fired"] is True
        assert len(http_requests) == 0, f"Expected 0 HTTP POSTs after world switch, got {len(http_requests)}"
        superseded_evs = [
            ev for ev in events if ev.get("type") == "superseded" and ev.get("reason") == "stale_world_incarnation"
        ]
        assert len(superseded_evs) >= 1, f"Expected stale_world_incarnation superseded event, got {events}"
        assert not any(ev.get("type") == "error" for ev in events), f"Unexpected error event: {events}"
        assert not any(ev.get("type") == "content_delta" for ev in events), f"Unexpected content_delta: {events}"
        trace_cnt = await db.fetchone("SELECT COUNT(*) AS cnt FROM llm_call_traces")
        assert trace_cnt is not None and int(trace_cnt["cnt"]) == 0
    finally:
        if llm_client is not None:
            await llm_client.aclose()
        await db.close()


# ===========================================================================
# 14. Codex R9 P1-R9-01: Shared phone pinned-world incarnation verification
#     uses bounded generation-stable seqlock retries + fail-closed handling
# ===========================================================================


@pytest.mark.asyncio
async def test_p1_r9_01_shared_phone_prompt_dispatch_generation_stable_on_pinned_world_delete_recreate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[STUB: HTTP MockTransport] Verifies Codex R9 P1-R9-01 end-to-end with real LLMClient +
    httpx.MockTransport + TimelineService + WorldService:
    Inside shared-phone `compose_image_prompt_with_chat_main` final `pre_prompt_llm_dispatch`
    guard, immediately after `_load_pinned_world_incarnation` reads stale `(True, old_wca)` and
    before `_verify_chat_image_world_incarnation` returns:
      a) Concurrent `activate_world(world_b)` (World A intact) -> seqlock re-reads stably -> 1 HTTP POST;
      b) Concurrent `activate_world(world_b)` + `delete_world(world_a)` -> 0 HTTP POST, 409;
      c) Concurrent `activate_world(world_b)` + `delete_world(world_a)` + same-ID recreate `world_a`
         -> 0 HTTP POST, 409;
      d) Continuous concurrent generation churn across all 4 seqlock attempts -> fail-closed 409, 0 HTTP POST;
      e) Transient `sqlite3.OperationalError` during `_load_pinned_world_incarnation` -> fail-closed 409, 0 HTTP POST.
    """
    db, settings = await _init_db_and_chars(tmp_path)
    llm_client: LLMClient | None = None
    try:
        world_svc = WorldService(db=db, settings=settings)
        timeline = TimelineService(db=db, settings=settings)
        secrets = SecretManager(settings.secret_path)
        wire_inspector = WireInspector(db=db, settings=settings)

        pack_a_v1 = _make_world_pack(
            "world_a",
            name="星塔城",
            place_id="alpha_tower",
            room_id="alpha_hall",
            room_name="星塔大厅",
            bedroom_a_id="alpha_bed_a",
            bedroom_b_id="alpha_bed_b",
            visual_style_prompt="ALPHA_R901_STYLE_V1",
        )
        pack_a_v2 = _make_world_pack(
            "world_a",
            name="重建星塔城",
            place_id="alpha_tower_v2",
            room_id="alpha_hall_v2",
            room_name="新星塔大厅",
            bedroom_a_id="alpha_bed_a_v2",
            bedroom_b_id="alpha_bed_b_v2",
            visual_style_prompt="ALPHA_R901_STYLE_V2",
        )
        pack_b = _make_world_pack(
            "world_b",
            name="暗潮都市",
            place_id="beta_dock",
            room_id="beta_hall",
            room_name="暗潮主厅",
            bedroom_a_id="beta_bed_a",
            bedroom_b_id="beta_bed_b",
            visual_style_prompt="BETA_R901_STYLE",
        )
        await world_svc.import_world_pack(pack_a_v1, activate=True)
        await world_svc.import_world_pack(pack_b, activate=False)

        now = utc_now_iso()
        p_key = secrets.encrypt("sk-r901-primary-key")
        f_key = secrets.encrypt("sk-r901-fallback-key")
        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO providers
                  (id, name, protocol, base_url, api_key_enc, is_aether_tunnel, extra_headers_json, models_json, enabled, created_at, updated_at)
                VALUES
                  ('prov_r901_p', 'Primary R901', 'openai_chat', 'https://primary.r901.local/v1', ?, 0, '{}', '["r901-p"]', 1, ?, ?),
                  ('prov_r901_f', 'Fallback R901', 'openai_chat', 'https://fallback.r901.local/v1', ?, 0, '{}', '["r901-f"]', 1, ?, ?)
                """,
                (p_key, now, now, f_key, now, now),
            )
            for purpose in ("chat_main", "chat_image_prompt"):
                await conn.execute(
                    """
                    INSERT INTO model_routes
                      (purpose, provider_id, provider_key_id, model_id, params_json, updated_at,
                       fallback_provider_id, fallback_provider_key_id, fallback_model_id)
                    VALUES (?, 'prov_r901_p', NULL, 'r901-p', '{}', ?,
                            'prov_r901_f', NULL, 'r901-f')
                    ON CONFLICT(purpose) DO UPDATE SET
                      provider_id = excluded.provider_id,
                      provider_key_id = excluded.provider_key_id,
                      model_id = excluded.model_id,
                      params_json = excluded.params_json,
                      updated_at = excluded.updated_at,
                      fallback_provider_id = excluded.fallback_provider_id,
                      fallback_provider_key_id = excluded.fallback_provider_key_id,
                      fallback_model_id = excluded.fallback_model_id
                    """,
                    (purpose, now),
                )

        http_requests: list[httpx.Request] = []
        http_bodies: list[str] = []

        async def _mock_handler(request: httpx.Request) -> httpx.Response:
            http_requests.append(request)
            http_bodies.append(request.content.decode("utf-8", errors="replace"))
            sse_body = (
                'data: {"choices":[{"delta":{"content":"1girl, solo, selfie, gentle smile"}}]}\n\n'
                "data: [DONE]\n\n"
            )
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=sse_body.encode("utf-8"),
            )

        http_client = httpx.AsyncClient(transport=httpx.MockTransport(_mock_handler))
        llm_client = LLMClient(
            db=db,
            secrets=secrets,
            wire_inspector=wire_inspector,
            settings=settings,
            http_client=http_client,
            owns_http_client=True,
            primary_retry_backoff_s=0.0,
        )

        primary_row = await db.fetchone("SELECT * FROM characters WHERE id = 'char_a'")
        assert primary_row is not None
        primary_char = dict(primary_row)

        shared_dm_msg = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            room_id=None,
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="ORDINARY_SHARED_SELFIE_R901：刚拍好一张日常自拍发给你！",
            metadata=None,
        )

        real_verify = chat_image_mod._verify_chat_image_world_incarnation
        real_load_pinned = chat_image_mod._load_pinned_world_incarnation

        stage_ctx: dict[str, str | None] = {"stage": None}
        hook_cfg: dict[str, Any] = {
            "mode": None,
            "dispatch_invocations": 0,
            "final_dispatch_reads": 0,
            "fired": False,
            "old_wca": "",
            "new_wca": "",
        }

        async def _tracking_verify(*args: Any, **kwargs: Any) -> tuple[str, str]:
            prev = stage_ctx["stage"]
            stage = kwargs.get("stage")
            stage_ctx["stage"] = stage
            if stage == "pre_prompt_llm_dispatch":
                hook_cfg["dispatch_invocations"] += 1
            try:
                return await real_verify(*args, **kwargs)
            finally:
                stage_ctx["stage"] = prev

        async def _racy_load_pinned(db_arg: Any, world_id: str) -> tuple[bool, str]:
            # LLMClient invokes pre_request_guard at stream_chat entry (#1, before resolve_route)
            # and strictly immediately before client.stream("POST", ...) (#2, final dispatch barrier).
            in_final_dispatch = (
                stage_ctx["stage"] == "pre_prompt_llm_dispatch"
                and hook_cfg["dispatch_invocations"] == 2
            )
            if in_final_dispatch:
                hook_cfg["final_dispatch_reads"] += 1
            mode = hook_cfg["mode"]
            if in_final_dispatch and mode == "operational_error":
                hook_cfg["fired"] = True
                real_fetchone = db_arg.fetchone

                async def _failing_fetchone(sql: str, params: Any = ()) -> Any:
                    if "FROM worlds WHERE id = ?" in sql:
                        raise sqlite3.OperationalError("simulated database locked during pinned check")
                    return await real_fetchone(sql, params)

                monkeypatch.setattr(db_arg, "fetchone", _failing_fetchone)
                try:
                    return await real_load_pinned(db_arg, world_id)
                finally:
                    monkeypatch.setattr(db_arg, "fetchone", real_fetchone)

            exists, wca = await real_load_pinned(db_arg, world_id)
            if in_final_dispatch and mode == "switch_only" and not hook_cfg["fired"]:
                hook_cfg["fired"] = True
                await world_svc.activate_world("world_b")
            elif in_final_dispatch and mode == "switch_and_delete" and not hook_cfg["fired"]:
                hook_cfg["fired"] = True
                await world_svc.activate_world("world_b")
                await world_svc.delete_world("world_a")
            elif in_final_dispatch and mode == "switch_delete_recreate" and not hook_cfg["fired"]:
                hook_cfg["fired"] = True
                hook_cfg["old_wca"] = wca
                await world_svc.activate_world("world_b")
                await world_svc.delete_world("world_a")
                await asyncio.sleep(0.002)
                await world_svc.import_world_pack(pack_a_v2, activate=True)
                new_row = await db.fetchone("SELECT created_at FROM worlds WHERE id = 'world_a'")
                assert new_row is not None
                hook_cfg["new_wca"] = str(new_row["created_at"] or "").strip()
            elif in_final_dispatch and mode == "churn":
                hook_cfg["fired"] = True
                bump_world_switch_generation(db)
            return exists, wca

        monkeypatch.setattr(chat_image_mod, "_verify_chat_image_world_incarnation", _tracking_verify)
        monkeypatch.setattr(chat_image_mod, "_load_pinned_world_incarnation", _racy_load_pinned)

        # (a) Normal activate_world(world_b) while World A still exists -> seqlock retries & succeeds (1 HTTP POST)
        await world_svc.activate_world("world_a")
        http_requests.clear()
        http_bodies.clear()
        hook_cfg.update(
            {"mode": "switch_only", "dispatch_invocations": 0, "final_dispatch_reads": 0, "fired": False}
        )

        composed_a = await compose_image_prompt_with_chat_main(
            db,
            llm_client,
            mode="selfie",
            backend_type="nai_native",
            target_msg=shared_dm_msg,
            primary_char=primary_char,
        )
        assert hook_cfg["fired"] is True
        assert hook_cfg["dispatch_invocations"] == 2
        assert hook_cfg["final_dispatch_reads"] == 2
        assert "1girl" in composed_a.prompt
        assert len(http_requests) == 1
        assert "ALPHA_R901_STYLE_V1" in http_bodies[0]
        assert "BETA_R901_STYLE" not in http_bodies[0]

        # Clear traces before negative assertions
        await db.execute_write("DELETE FROM llm_call_traces")

        # (b) Concurrent activate_world(world_b) + delete_world(world_a) right after stale read -> 0 HTTP POST, 409
        await world_svc.activate_world("world_a")
        http_requests.clear()
        http_bodies.clear()
        hook_cfg.update(
            {"mode": "switch_and_delete", "dispatch_invocations": 0, "final_dispatch_reads": 0, "fired": False}
        )

        with pytest.raises(AppError) as exc_del:
            await compose_image_prompt_with_chat_main(
                db,
                llm_client,
                mode="selfie",
                backend_type="nai_native",
                target_msg=shared_dm_msg,
                primary_char=primary_char,
            )
        assert hook_cfg["fired"] is True
        assert hook_cfg["dispatch_invocations"] == 2
        assert hook_cfg["final_dispatch_reads"] == 2
        assert exc_del.value.code == "ERR_STALE_WORLD_INCARNATION"
        assert exc_del.value.status_code == 409
        assert isinstance(exc_del.value.detail, dict)
        assert exc_del.value.detail.get("reason") == "world_deleted"
        assert len(http_requests) == 0
        trace_del = await db.fetchone("SELECT COUNT(*) AS cnt FROM llm_call_traces")
        assert trace_del is not None and int(trace_del["cnt"]) == 0

        # (c) Concurrent activate_world(world_b) + delete_world(world_a) + same-ID recreate -> 0 HTTP POST, 409
        await world_svc.import_world_pack(pack_a_v1, activate=True)
        http_requests.clear()
        http_bodies.clear()
        hook_cfg.update(
            {
                "mode": "switch_delete_recreate",
                "dispatch_invocations": 0,
                "final_dispatch_reads": 0,
                "fired": False,
                "old_wca": "",
                "new_wca": "",
            }
        )

        with pytest.raises(AppError) as exc_recreate:
            await compose_image_prompt_with_chat_main(
                db,
                llm_client,
                mode="selfie",
                backend_type="nai_native",
                target_msg=shared_dm_msg,
                primary_char=primary_char,
            )
        assert hook_cfg["fired"] is True
        assert hook_cfg["old_wca"] and hook_cfg["new_wca"]
        assert hook_cfg["old_wca"] != hook_cfg["new_wca"]
        assert hook_cfg["dispatch_invocations"] == 2
        assert hook_cfg["final_dispatch_reads"] == 2
        assert exc_recreate.value.code == "ERR_STALE_WORLD_INCARNATION"
        assert exc_recreate.value.status_code == 409
        assert isinstance(exc_recreate.value.detail, dict)
        assert exc_recreate.value.detail.get("reason") == "world_incarnation_mismatch"
        assert len(http_requests) == 0
        trace_recreate = await db.fetchone("SELECT COUNT(*) AS cnt FROM llm_call_traces")
        assert trace_recreate is not None and int(trace_recreate["cnt"]) == 0

        # (d) Continuous concurrent generation churn across all 4 seqlock retries -> fail-closed 409, 0 HTTP POST
        await world_svc.activate_world("world_a")
        http_requests.clear()
        hook_cfg.update(
            {"mode": "churn", "dispatch_invocations": 0, "final_dispatch_reads": 0, "fired": False}
        )

        with pytest.raises(AppError) as exc_churn:
            await compose_image_prompt_with_chat_main(
                db,
                llm_client,
                mode="selfie",
                backend_type="nai_native",
                target_msg=shared_dm_msg,
                primary_char=primary_char,
            )
        assert hook_cfg["fired"] is True
        assert hook_cfg["dispatch_invocations"] == 2
        assert hook_cfg["final_dispatch_reads"] == 4
        assert exc_churn.value.code == "ERR_STALE_WORLD_INCARNATION"
        assert exc_churn.value.status_code == 409
        assert isinstance(exc_churn.value.detail, dict)
        assert exc_churn.value.detail.get("reason") == "pinned_world_generation_unstable"
        assert len(http_requests) == 0

        # (e) sqlite3.OperationalError during pinned world lookup -> fail-closed 409, 0 HTTP POST
        http_requests.clear()
        hook_cfg.update(
            {"mode": "operational_error", "dispatch_invocations": 0, "final_dispatch_reads": 0, "fired": False}
        )

        with pytest.raises(AppError) as exc_operr:
            await compose_image_prompt_with_chat_main(
                db,
                llm_client,
                mode="selfie",
                backend_type="nai_native",
                target_msg=shared_dm_msg,
                primary_char=primary_char,
            )
        assert hook_cfg["fired"] is True
        assert hook_cfg["dispatch_invocations"] == 2
        assert hook_cfg["final_dispatch_reads"] == 1
        assert exc_operr.value.code == "ERR_STALE_WORLD_INCARNATION"
        assert exc_operr.value.status_code == 409
        assert isinstance(exc_operr.value.detail, dict)
        assert exc_operr.value.detail.get("reason") == "pinned_world_lookup_failed"
        assert len(http_requests) == 0
    finally:
        if llm_client is not None:
            await llm_client.aclose()
        await db.close()


# ===========================================================================
# 15. Codex R9 P1-R9-02: Shared phone post-prompt image_gen & transactional
#     attachment persistence enforce pinned-world existence & incarnation
# ===========================================================================


@pytest.mark.asyncio
async def test_p1_r9_02_shared_phone_post_prompt_image_gen_and_tx_attach_guard_pinned_world(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[STUB: LLM/ImageGen Provider] Verifies all 6 Codex R9 P1-R9-02 scenarios for ordinary
    shared phone selfies (`target_is_shared_phone=True`) with real `ImageGenService`,
    `TimelineService`, and `WorldService`:
      a) Normal A -> B switch during `get_raw_config()` -> provider called 1x, attachment persisted, `message.image_ready`;
      b) Delete A during `get_raw_config()` -> provider called 0x, `aclose()` called, 409, 0 attachments, `message.image_failed`;
      c) Delete + same-ID recreate A during `get_raw_config()` -> provider called 0x, `aclose()` called, 409, 0 attachments;
      d) Delete A during `provider.generate()` -> `pre_attach`/tx intercepts 409, unbinds `generated_images.message_id IS NULL`,
         0 attachments, no `message.image_ready`;
      e) Delete + same-ID recreate A during `provider.generate()` -> same 409, unbinds `generated_images.message_id IS NULL`,
         0 attachments, no `message.image_ready`;
      f) Direct `TimelineService.append_message_attachment` write-lock queuing race (bypassing `pre_attach`):
         write tx itself allows normal A -> B switch while rejecting deleted or recreated pinned world (409, 0 attachments).
    """
    db, settings = await _init_db_and_chars(tmp_path)
    try:
        world_svc = WorldService(db=db, settings=settings)
        timeline = TimelineService(db=db, settings=settings)
        secrets = SecretManager(settings.secret_path)

        pack_a_v1 = _make_world_pack(
            "world_a",
            name="星塔城",
            place_id="alpha_tower",
            room_id="alpha_hall",
            room_name="星塔大厅",
            bedroom_a_id="alpha_bed_a",
            bedroom_b_id="alpha_bed_b",
            visual_style_prompt="ALPHA_R902_STYLE_V1",
        )
        pack_a_v2 = _make_world_pack(
            "world_a",
            name="重建星塔城",
            place_id="alpha_tower_v2",
            room_id="alpha_hall_v2",
            room_name="新星塔大厅",
            bedroom_a_id="alpha_bed_a_v2",
            bedroom_b_id="alpha_bed_b_v2",
            visual_style_prompt="ALPHA_R902_STYLE_V2",
        )
        pack_b = _make_world_pack(
            "world_b",
            name="暗潮都市",
            place_id="beta_dock",
            room_id="beta_hall",
            room_name="暗潮主厅",
            bedroom_a_id="beta_bed_a",
            bedroom_b_id="beta_bed_b",
            visual_style_prompt="BETA_R902_STYLE",
        )
        await world_svc.import_world_pack(pack_a_v1, activate=True)
        await world_svc.import_world_pack(pack_b, activate=False)

        await db.set_config(
            "image_gen_config",
            {
                "enabled": True,
                "active_backend": "nai_native",
                "nai_native": {
                    "enable_char_reference": False,
                    "enable_user_char_reference": False,
                },
            },
        )

        async def _ensure_world_a_active() -> str:
            existing = await db.fetchone("SELECT created_at FROM worlds WHERE id = 'world_a'")
            if existing is None:
                await world_svc.import_world_pack(pack_a_v1, activate=True)
            else:
                await world_svc.activate_world("world_a")
            row = await db.fetchone("SELECT created_at FROM worlds WHERE id = 'world_a'")
            assert row is not None
            return str(row["created_at"] or "").strip()

        async def _new_shared_selfie_msg(tag: str) -> int:
            msg = await timeline.append_message(
                channel="phone",
                room_key="phone:dm:char_a",
                room_id=None,
                sender_type="character",
                sender_id="char_a",
                visible_char_ids=["char_a"],
                content=f"ORDINARY_SHARED_SELFIE_R902_{tag}：刚对着窗边拍好自拍啦！",
                metadata=None,
            )
            return int(msg["id"])

        async def _recreate_world_a_same_id() -> str:
            await world_svc.activate_world("world_b")
            await world_svc.delete_world("world_a")
            await asyncio.sleep(0.002)
            await world_svc.import_world_pack(pack_a_v2, activate=True)
            row = await db.fetchone("SELECT created_at FROM worlds WHERE id = 'world_a'")
            assert row is not None
            return str(row["created_at"] or "").strip()

        provider_hook_box: dict[str, Any] = {"fn": None}
        current_provider_box: dict[str, _RecordingMockImageProvider] = {}

        def _make_provider(_backend: str, _ctx: Any) -> _RecordingMockImageProvider:
            prov = _RecordingMockImageProvider(
                on_generate=lambda req, cnt: (
                    provider_hook_box["fn"](req, cnt)
                    if callable(provider_hook_box["fn"])
                    else None
                )
            )
            current_provider_box["provider"] = prov
            return prov

        image_gen_svc = ImageGenService(
            db=db,
            settings=settings,
            secrets=secrets,
            provider_factory=_make_provider,
        )

        real_generate_image = image_gen_svc.generate_image
        real_get_raw_config = image_gen_svc.get_raw_config
        cfg_race_ctx: dict[str, Any] = {
            "in_generate_image": False,
            "mode": None,
            "fired": False,
        }

        @functools.wraps(real_generate_image)
        async def _tracked_generate_image(*args: Any, **kwargs: Any) -> dict[str, Any]:
            cfg_race_ctx["in_generate_image"] = True
            try:
                return await real_generate_image(*args, **kwargs)
            finally:
                cfg_race_ctx["in_generate_image"] = False

        async def _racy_get_raw_config() -> dict[str, Any]:
            cfg = await real_get_raw_config()
            if cfg_race_ctx["in_generate_image"] and cfg_race_ctx["mode"] and not cfg_race_ctx["fired"]:
                cfg_race_ctx["fired"] = True
                mode = cfg_race_ctx["mode"]
                if mode == "switch_only":
                    await world_svc.activate_world("world_b")
                elif mode == "delete_a":
                    await world_svc.activate_world("world_b")
                    await world_svc.delete_world("world_a")
                elif mode == "recreate_a":
                    await _recreate_world_a_same_id()
            return cfg

        monkeypatch.setattr(image_gen_svc, "generate_image", _tracked_generate_image)
        monkeypatch.setattr(image_gen_svc, "get_raw_config", _racy_get_raw_config)

        # (a) Normal A -> B switch during get_raw_config() -> succeeds (provider 1x, attachment persisted, image_ready)
        await _ensure_world_a_active()
        msg_a = await _new_shared_selfie_msg("A_SWITCH")
        provider_hook_box["fn"] = None
        cfg_race_ctx.update({"mode": "switch_only", "fired": False})
        ws_a = _RecordingWSHub()
        res_a = await generate_image_for_message(
            db=db,
            llm_client=_StubImagePromptLLM(output_prompt="1girl, solo, selfie, warm daylight"),
            image_gen_service=image_gen_svc,
            timeline_service=timeline,
            ws_hub=ws_a,
            message_id=msg_a,
            mode="selfie",
        )
        assert cfg_race_ctx["fired"] is True
        assert res_a["ok"] is True
        assert len(current_provider_box["provider"].generate_calls) == 1
        assert current_provider_box["provider"].aclose_calls == 1
        row_a = await db.fetchone("SELECT attachments_json FROM timeline_messages WHERE id = ?", (msg_a,))
        assert row_a is not None and len(json.loads(row_a["attachments_json"] or "[]")) == 1
        ev_a = [ev for ev, _ in ws_a.events]
        assert "message.image_ready" in ev_a
        assert "message.image_failed" not in ev_a

        # (b) Delete A during get_raw_config() -> provider 0x, aclose 1x, 409, 0 attachments, image_failed
        await _ensure_world_a_active()
        msg_b = await _new_shared_selfie_msg("B_DELETE_CFG")
        provider_hook_box["fn"] = None
        cfg_race_ctx.update({"mode": "delete_a", "fired": False})
        ws_b = _RecordingWSHub()
        with pytest.raises(AppError) as exc_b:
            await generate_image_for_message(
                db=db,
                llm_client=_StubImagePromptLLM(output_prompt="1girl, solo, selfie, warm daylight"),
                image_gen_service=image_gen_svc,
                timeline_service=timeline,
                ws_hub=ws_b,
                message_id=msg_b,
                mode="selfie",
            )
        assert cfg_race_ctx["fired"] is True
        assert exc_b.value.code == "ERR_STALE_WORLD_INCARNATION"
        assert exc_b.value.status_code == 409
        assert len(current_provider_box["provider"].generate_calls) == 0
        assert current_provider_box["provider"].aclose_calls == 1
        row_b = await db.fetchone("SELECT attachments_json FROM timeline_messages WHERE id = ?", (msg_b,))
        assert row_b is not None and json.loads(row_b["attachments_json"] or "[]") == []
        ev_b = [ev for ev, _ in ws_b.events]
        assert "message.image_failed" in ev_b
        assert "message.image_ready" not in ev_b

        # (c) Delete + same-ID recreate A during get_raw_config() -> provider 0x, aclose 1x, 409, 0 attachments
        await _ensure_world_a_active()
        msg_c = await _new_shared_selfie_msg("C_RECREATE_CFG")
        provider_hook_box["fn"] = None
        cfg_race_ctx.update({"mode": "recreate_a", "fired": False})
        ws_c = _RecordingWSHub()
        with pytest.raises(AppError) as exc_c:
            await generate_image_for_message(
                db=db,
                llm_client=_StubImagePromptLLM(output_prompt="1girl, solo, selfie, warm daylight"),
                image_gen_service=image_gen_svc,
                timeline_service=timeline,
                ws_hub=ws_c,
                message_id=msg_c,
                mode="selfie",
            )
        assert cfg_race_ctx["fired"] is True
        assert exc_c.value.code == "ERR_STALE_WORLD_INCARNATION"
        assert exc_c.value.status_code == 409
        assert len(current_provider_box["provider"].generate_calls) == 0
        assert current_provider_box["provider"].aclose_calls == 1
        row_c = await db.fetchone("SELECT attachments_json FROM timeline_messages WHERE id = ?", (msg_c,))
        assert row_c is not None and json.loads(row_c["attachments_json"] or "[]") == []
        ev_c = [ev for ev, _ in ws_c.events]
        assert "message.image_failed" in ev_c
        assert "message.image_ready" not in ev_c

        # (d) Delete A during provider.generate() -> pre_attach/tx blocks 409, unbinds generated_images.message_id
        await _ensure_world_a_active()
        msg_d = await _new_shared_selfie_msg("D_DELETE_PROVIDER")
        cfg_race_ctx.update({"mode": None, "fired": False})
        d_fired = {"done": False}

        async def _delete_a_during_provider(_req: ImageGenRequest, _cnt: int) -> None:
            if not d_fired["done"]:
                d_fired["done"] = True
                await world_svc.activate_world("world_b")
                await world_svc.delete_world("world_a")

        provider_hook_box["fn"] = _delete_a_during_provider
        ws_d = _RecordingWSHub()
        before_gen_d = await db.fetchall("SELECT id FROM generated_images")
        before_ids_d = {str(r["id"]) for r in before_gen_d}

        with pytest.raises(AppError) as exc_d:
            await generate_image_for_message(
                db=db,
                llm_client=_StubImagePromptLLM(output_prompt="1girl, solo, selfie, warm daylight"),
                image_gen_service=image_gen_svc,
                timeline_service=timeline,
                ws_hub=ws_d,
                message_id=msg_d,
                mode="selfie",
            )
        assert d_fired["done"] is True
        assert exc_d.value.code == "ERR_STALE_WORLD_INCARNATION"
        assert exc_d.value.status_code == 409
        assert len(current_provider_box["provider"].generate_calls) == 1
        assert current_provider_box["provider"].aclose_calls == 1
        after_gen_d = await db.fetchall("SELECT id, message_id FROM generated_images")
        new_rows_d = [dict(r) for r in after_gen_d if str(r["id"]) not in before_ids_d]
        assert len(new_rows_d) == 1
        assert new_rows_d[0]["message_id"] is None
        row_d = await db.fetchone("SELECT attachments_json FROM timeline_messages WHERE id = ?", (msg_d,))
        assert row_d is not None and json.loads(row_d["attachments_json"] or "[]") == []
        ev_d = [ev for ev, _ in ws_d.events]
        assert "message.image_failed" in ev_d
        assert "message.image_ready" not in ev_d

        # (e) Delete + same-ID recreate A during provider.generate() -> 409, unbinds generated_images.message_id
        old_wca_e = await _ensure_world_a_active()
        msg_e = await _new_shared_selfie_msg("E_RECREATE_PROVIDER")
        cfg_race_ctx.update({"mode": None, "fired": False})
        e_state = {"done": False, "new_wca": ""}

        async def _recreate_a_during_provider(_req: ImageGenRequest, _cnt: int) -> None:
            if not e_state["done"]:
                e_state["done"] = True
                e_state["new_wca"] = await _recreate_world_a_same_id()

        provider_hook_box["fn"] = _recreate_a_during_provider
        ws_e = _RecordingWSHub()
        before_gen_e = await db.fetchall("SELECT id FROM generated_images")
        before_ids_e = {str(r["id"]) for r in before_gen_e}

        with pytest.raises(AppError) as exc_e:
            await generate_image_for_message(
                db=db,
                llm_client=_StubImagePromptLLM(output_prompt="1girl, solo, selfie, warm daylight"),
                image_gen_service=image_gen_svc,
                timeline_service=timeline,
                ws_hub=ws_e,
                message_id=msg_e,
                mode="selfie",
            )
        assert e_state["done"] is True
        assert e_state["new_wca"] and e_state["new_wca"] != old_wca_e
        assert exc_e.value.code == "ERR_STALE_WORLD_INCARNATION"
        assert exc_e.value.status_code == 409
        assert len(current_provider_box["provider"].generate_calls) == 1
        assert current_provider_box["provider"].aclose_calls == 1
        after_gen_e = await db.fetchall("SELECT id, message_id FROM generated_images")
        new_rows_e = [dict(r) for r in after_gen_e if str(r["id"]) not in before_ids_e]
        assert len(new_rows_e) == 1
        assert new_rows_e[0]["message_id"] is None
        row_e = await db.fetchone("SELECT attachments_json FROM timeline_messages WHERE id = ?", (msg_e,))
        assert row_e is not None and json.loads(row_e["attachments_json"] or "[]") == []
        ev_e = [ev for ev, _ in ws_e.events]
        assert "message.image_failed" in ev_e
        assert "message.image_ready" not in ev_e

        # (f) Direct TimelineService.append_message_attachment write-lock queuing race (bypassing pre_attach):
        #     Hold real SQLite write_transaction() inside WorldService mutation while append_message_attachment
        #     genuinely queues on db._write_lock, then release and verify transactional enforcement directly.
        real_write_tx = db.write_transaction

        async def _run_queued_attach_behind_world_tx(
            *,
            mutation_coro_factory: Callable[[], Any],
            msg_id: int,
            att_id: str,
            expected_world_id: str,
            expected_world_created_at: str,
        ) -> tuple[Any, dict[str, Any] | AppError]:
            tx_entered = asyncio.Event()
            allow_commit = asyncio.Event()
            armed = {"pause_next": True}

            @contextlib.asynccontextmanager
            async def _pausing_write_tx():
                async with real_write_tx() as conn:
                    if armed["pause_next"]:
                        armed["pause_next"] = False
                        tx_entered.set()
                        await allow_commit.wait()
                    yield conn

            monkeypatch.setattr(db, "write_transaction", _pausing_write_tx)
            mut_task = asyncio.create_task(mutation_coro_factory())
            try:
                await asyncio.wait_for(tx_entered.wait(), timeout=5.0)
                # Restore real write_transaction for append_message_attachment so it queues strictly on db._write_lock
                monkeypatch.setattr(db, "write_transaction", real_write_tx)
                att_payload = {
                    "id": att_id,
                    "asset_id": att_id,
                    "url": f"/api/image-gen/assets/{att_id}",
                    "mime": "image/png",
                    "source": "generated",
                    "mode": "selfie",
                }
                attach_task = asyncio.create_task(
                    timeline.append_message_attachment(
                        msg_id,
                        att_payload,
                        expected_world_id=expected_world_id,
                        expected_world_created_at=expected_world_created_at,
                    )
                )
                await asyncio.sleep(0.02)
                assert not attach_task.done(), "append_message_attachment must queue on db._write_lock"
                allow_commit.set()
                mut_res = await asyncio.wait_for(mut_task, timeout=5.0)
                try:
                    attach_res: dict[str, Any] | AppError = await asyncio.wait_for(attach_task, timeout=5.0)
                except AppError as exc:
                    attach_res = exc
                return mut_res, attach_res
            finally:
                allow_commit.set()
                monkeypatch.setattr(db, "write_transaction", real_write_tx)
                if not mut_task.done():
                    await mut_task

        # (f1) Write-lock queued behind ordinary A -> B activate_world -> SUCCEEDS (1 attachment)
        wca_f1 = await _ensure_world_a_active()
        msg_f1 = await _new_shared_selfie_msg("F1_TX_SWITCH")
        _mut_f1, res_f1 = await _run_queued_attach_behind_world_tx(
            mutation_coro_factory=lambda: world_svc.activate_world("world_b"),
            msg_id=msg_f1,
            att_id="gen_r902_f1_ok",
            expected_world_id="world_a",
            expected_world_created_at=wca_f1,
        )
        assert not isinstance(res_f1, AppError), f"Expected shared phone A->B switch exemption, got {res_f1}"
        row_f1 = await db.fetchone("SELECT attachments_json FROM timeline_messages WHERE id = ?", (msg_f1,))
        assert row_f1 is not None
        atts_f1 = json.loads(row_f1["attachments_json"] or "[]")
        assert len(atts_f1) == 1 and atts_f1[0]["id"] == "gen_r902_f1_ok"

        # (f2) Write-lock queued behind delete_world("world_a") -> tx itself blocks with 409 & 0 attachments
        msg_f2 = await _new_shared_selfie_msg("F2_TX_DELETE")
        mut_f2, res_f2 = await _run_queued_attach_behind_world_tx(
            mutation_coro_factory=lambda: world_svc.delete_world("world_a"),
            msg_id=msg_f2,
            att_id="gen_r902_f2_del",
            expected_world_id="world_a",
            expected_world_created_at=wca_f1,
        )
        assert mut_f2 == {"deleted": True, "id": "world_a"}
        assert isinstance(res_f2, AppError)
        assert res_f2.code == "ERR_STALE_WORLD_INCARNATION"
        assert res_f2.status_code == 409
        assert isinstance(res_f2.detail, dict) and res_f2.detail.get("reason") == "world_deleted"
        row_f2 = await db.fetchone("SELECT attachments_json FROM timeline_messages WHERE id = ?", (msg_f2,))
        assert row_f2 is not None and json.loads(row_f2["attachments_json"] or "[]") == []

        # (f3) Write-lock queued behind same-ID recreate import_world_pack(world_a) -> tx blocks 409 & 0 attachments
        msg_f3 = await _new_shared_selfie_msg("F3_TX_RECREATE")
        await asyncio.sleep(0.002)
        _mut_f3, res_f3 = await _run_queued_attach_behind_world_tx(
            mutation_coro_factory=lambda: world_svc.import_world_pack(pack_a_v2, activate=False),
            msg_id=msg_f3,
            att_id="gen_r902_f3_recreate",
            expected_world_id="world_a",
            expected_world_created_at=wca_f1,
        )
        recreated_row = await db.fetchone("SELECT created_at FROM worlds WHERE id = 'world_a'")
        assert recreated_row is not None
        assert str(recreated_row["created_at"] or "").strip() != wca_f1
        assert isinstance(res_f3, AppError)
        assert res_f3.code == "ERR_STALE_WORLD_INCARNATION"
        assert res_f3.status_code == 409
        assert isinstance(res_f3.detail, dict)
        assert res_f3.detail.get("reason") == "world_incarnation_mismatch"
        row_f3 = await db.fetchone("SELECT attachments_json FROM timeline_messages WHERE id = ?", (msg_f3,))
        assert row_f3 is not None and json.loads(row_f3["attachments_json"] or "[]") == []
    finally:
        await db.close()


# ===========================================================================
# 16. Codex R10 P1-R10-01 & P2-R10-01:
#     - Transient initial worlds.created_at DB error retains recovered prompt
#       incarnation across all post-prompt fences & transactional attachment
#     - Persistent DB error fails closed for shared-phone prompt composition
#     - Multi-image provider result unbinds EVERY generated asset on failure
# ===========================================================================


@pytest.mark.asyncio
async def test_p1_r10_01_transient_initial_world_lookup_error_retains_recovered_incarnation_protection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[STUB: LLM/ImageGen Provider] Exhaustively reproduces all 12 Codex P1-R10-01 fault-injection
    matrices (DM + Group x get_raw_config / mid-provider / attachment handoff x delete / recreate),
    plus positive ordinary A->B switch and double-fault fail-closed behavior.
    """
    import sqlite3 as _sqlite3

    db, settings = await _init_db_and_chars(tmp_path)
    try:
        world_svc = WorldService(db=db, settings=settings)
        timeline = TimelineService(db=db, settings=settings)
        secrets = SecretManager(settings.secret_path)

        pack_a = _make_world_pack(
            "world_a",
            name="星塔城",
            place_id="alpha_tower",
            room_id="alpha_hall",
            room_name="星塔大厅",
            bedroom_a_id="alpha_bed_a",
            bedroom_b_id="alpha_bed_b",
            visual_style_prompt="ALPHA_R1001_STYLE",
        )
        pack_a_v2 = _make_world_pack(
            "world_a",
            name="星塔城V2",
            place_id="alpha_tower_v2",
            room_id="alpha_hall_v2",
            room_name="新星塔大厅",
            bedroom_a_id="alpha_bed_a_v2",
            bedroom_b_id="alpha_bed_b_v2",
            visual_style_prompt="ALPHA_R1001_V2_STYLE",
        )
        pack_b = _make_world_pack(
            "world_b",
            name="暗潮都市",
            place_id="beta_dock",
            room_id="beta_hall",
            room_name="暗潮主厅",
            bedroom_a_id="beta_bed_a",
            bedroom_b_id="beta_bed_b",
            visual_style_prompt="BETA_R1001_STYLE",
        )
        await world_svc.import_world_pack(pack_b, activate=False)
        await db.set_config(
            "image_gen_config",
            {
                "enabled": True,
                "active_backend": "nai_native",
                "nai_native": {
                    "enable_char_reference": False,
                    "enable_user_char_reference": False,
                },
            },
        )

        async def _reset_world_a_active() -> None:
            await world_svc.activate_world("world_b")
            if await db.fetchone("SELECT id FROM worlds WHERE id = 'world_a'") is not None:
                await world_svc.delete_world("world_a")
            await world_svc.import_world_pack(pack_a, activate=True)

        async def _mutate_world(kind: str) -> None:
            await world_svc.activate_world("world_b")
            if kind == "delete":
                await world_svc.delete_world("world_a")
            elif kind == "recreate":
                await world_svc.delete_world("world_a")
                await asyncio.sleep(0.002)
                await world_svc.import_world_pack(pack_a_v2, activate=False)

        real_fetchone = db.fetchone
        real_append_att = timeline.append_message_attachment

        for room_key in ("phone:dm:char_a", "phone:group"):
            for stage in ("get_raw_config", "mid_provider", "attach_handoff"):
                for mut_kind in ("delete", "recreate"):
                    await _reset_world_a_active()
                    msg = await timeline.append_message(
                        channel="phone",
                        room_key=room_key,
                        room_id=None,
                        sender_type="character",
                        sender_id="char_a",
                        visible_char_ids=["char_a"],
                        content=f"SHARED_R1001_{room_key}_{stage}_{mut_kind}",
                        metadata=None,
                    )
                    msg_id = int(msg["id"])

                    # Inject ONE-SHOT sqlite3.OperationalError on initial worlds.created_at read
                    fault_state = {"fired": False}

                    async def _one_shot_locked_fetchone(
                        sql: str, params: Any = (), _st: dict[str, bool] = fault_state
                    ) -> Any:
                        if (
                            not _st["fired"]
                            and "SELECT created_at FROM worlds WHERE id = ?" in sql
                        ):
                            _st["fired"] = True
                            raise _sqlite3.OperationalError("database is locked")
                        return await real_fetchone(sql, params)

                    monkeypatch.setattr(db, "fetchone", _one_shot_locked_fetchone)

                    provider_calls = 0

                    class _HookedProvider(_RecordingMockImageProvider):
                        async def generate(self, req: ImageGenRequest) -> ImageGenResult:
                            nonlocal provider_calls
                            provider_calls += 1
                            if stage == "mid_provider":
                                await _mutate_world(mut_kind)
                            return await super().generate(req)

                    prov = _HookedProvider()
                    img_svc = ImageGenService(
                        db=db,
                        settings=settings,
                        secrets=secrets,
                        provider_factory=lambda _b, _ctx, _p=prov: _p,
                    )
                    real_gen_image = img_svc.generate_image
                    real_get_raw_cfg = img_svc.get_raw_config
                    cfg_ctx = {"in_gen": False, "mutated": False}

                    @functools.wraps(real_gen_image)
                    async def _wrapped_gen_image(
                        *args: Any,
                        _rg: Any = real_gen_image,
                        _ctx: dict[str, bool] = cfg_ctx,
                        **kwargs: Any,
                    ) -> dict[str, Any]:
                        _ctx["in_gen"] = True
                        try:
                            return await _rg(*args, **kwargs)
                        finally:
                            _ctx["in_gen"] = False

                    async def _wrapped_get_raw_cfg(
                        _rc: Any = real_get_raw_cfg,
                        _ctx: dict[str, bool] = cfg_ctx,
                        _st_name: str = stage,
                        _mk: str = mut_kind,
                    ) -> dict[str, Any]:
                        cfg = await _rc()
                        if _st_name == "get_raw_config" and _ctx["in_gen"] and not _ctx["mutated"]:
                            _ctx["mutated"] = True
                            await _mutate_world(_mk)
                        return cfg

                    monkeypatch.setattr(img_svc, "generate_image", _wrapped_gen_image)
                    monkeypatch.setattr(img_svc, "get_raw_config", _wrapped_get_raw_cfg)

                    attach_mutated = {"done": False}

                    @functools.wraps(real_append_att)
                    async def _wrapped_append_att(
                        *args: Any,
                        _st_name: str = stage,
                        _mk: str = mut_kind,
                        _am: dict[str, bool] = attach_mutated,
                        **kwargs: Any,
                    ) -> Any:
                        if _st_name == "attach_handoff" and not _am["done"]:
                            _am["done"] = True
                            await _mutate_world(_mk)
                        return await real_append_att(*args, **kwargs)

                    monkeypatch.setattr(timeline, "append_message_attachment", _wrapped_append_att)

                    prompt_llm = _StubImagePromptLLM(
                        output_prompt="1girl, solo, selfie, smiling, ALPHA_R1001_STYLE"
                    )
                    ws_hub = _RecordingWSHub()

                    with pytest.raises(AppError) as exc_info:
                        await generate_image_for_message(
                            db=db,
                            llm_client=prompt_llm,
                            image_gen_service=img_svc,
                            timeline_service=timeline,
                            ws_hub=ws_hub,
                            message_id=msg_id,
                            mode="selfie",
                        )

                    monkeypatch.setattr(db, "fetchone", real_fetchone)
                    monkeypatch.setattr(timeline, "append_message_attachment", real_append_att)

                    assert fault_state["fired"] is True
                    assert exc_info.value.code == "ERR_STALE_WORLD_INCARNATION"
                    assert exc_info.value.status_code == 409
                    if stage == "get_raw_config":
                        assert provider_calls == 0
                    row_after = await db.fetchone(
                        "SELECT attachments_json FROM timeline_messages WHERE id = ?",
                        (msg_id,),
                    )
                    assert row_after is not None and json.loads(row_after["attachments_json"] or "[]") == []
                    bound_rows = await db.fetchall(
                        "SELECT id FROM generated_images WHERE message_id = ?",
                        (msg_id,),
                    )
                    assert bound_rows == []
                    ev_names = [e for e, _ in ws_hub.events]
                    assert "message.image_ready" not in ev_names
                    assert "message.image_failed" in ev_names

        # Positive control: one-shot initial fault + ordinary A->B switch (A intact) -> SUCCEEDS
        await _reset_world_a_active()
        msg_ok = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            room_id=None,
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="SHARED_R1001_ORDINARY_SWITCH_OK",
            metadata=None,
        )
        ok_fault = {"fired": False}

        async def _one_shot_ok_fetchone(sql: str, params: Any = ()) -> Any:
            if not ok_fault["fired"] and "SELECT created_at FROM worlds WHERE id = ?" in sql:
                ok_fault["fired"] = True
                raise _sqlite3.OperationalError("database is locked")
            return await real_fetchone(sql, params)

        monkeypatch.setattr(db, "fetchone", _one_shot_ok_fetchone)
        prov_ok = _RecordingMockImageProvider()
        img_svc_ok = ImageGenService(
            db=db,
            settings=settings,
            secrets=secrets,
            provider_factory=lambda _b, _ctx: prov_ok,
        )
        real_ok_gen = img_svc_ok.generate_image
        real_ok_cfg = img_svc_ok.get_raw_config
        ok_ctx = {"in_gen": False, "switched": False}

        @functools.wraps(real_ok_gen)
        async def _ok_wrapped_gen(*args: Any, **kwargs: Any) -> dict[str, Any]:
            ok_ctx["in_gen"] = True
            try:
                return await real_ok_gen(*args, **kwargs)
            finally:
                ok_ctx["in_gen"] = False

        async def _ok_wrapped_cfg() -> dict[str, Any]:
            cfg = await real_ok_cfg()
            if ok_ctx["in_gen"] and not ok_ctx["switched"]:
                ok_ctx["switched"] = True
                await world_svc.activate_world("world_b")
            return cfg

        monkeypatch.setattr(img_svc_ok, "generate_image", _ok_wrapped_gen)
        monkeypatch.setattr(img_svc_ok, "get_raw_config", _ok_wrapped_cfg)

        ws_ok = _RecordingWSHub()
        res_ok = await generate_image_for_message(
            db=db,
            llm_client=_StubImagePromptLLM(output_prompt="1girl, solo, selfie, smiling"),
            image_gen_service=img_svc_ok,
            timeline_service=timeline,
            ws_hub=ws_ok,
            message_id=int(msg_ok["id"]),
            mode="selfie",
        )
        monkeypatch.setattr(db, "fetchone", real_fetchone)
        assert ok_fault["fired"] is True
        assert ok_ctx["switched"] is True
        assert res_ok["ok"] is True
        assert len(prov_ok.generate_calls) == 1
        assert "message.image_ready" in [e for e, _ in ws_ok.events]

        # Double-fault fail-closed: persistent DB error through compose_image_prompt_with_chat_main -> 409, 0 LLM
        await _reset_world_a_active()
        msg_df = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            room_id=None,
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="SHARED_R1001_DOUBLE_FAULT",
            metadata=None,
        )

        async def _always_locked_worlds_fetchone(sql: str, params: Any = ()) -> Any:
            if "SELECT created_at FROM worlds WHERE id = ?" in sql:
                raise _sqlite3.OperationalError("database is locked")
            return await real_fetchone(sql, params)

        monkeypatch.setattr(db, "fetchone", _always_locked_worlds_fetchone)
        llm_df = _StubImagePromptLLM()
        prov_df = _RecordingMockImageProvider()
        img_svc_df = ImageGenService(
            db=db,
            settings=settings,
            secrets=secrets,
            provider_factory=lambda _b, _ctx: prov_df,
        )
        ws_df = _RecordingWSHub()
        with pytest.raises(AppError) as exc_df:
            await generate_image_for_message(
                db=db,
                llm_client=llm_df,
                image_gen_service=img_svc_df,
                timeline_service=timeline,
                ws_hub=ws_df,
                message_id=int(msg_df["id"]),
                mode="selfie",
            )
        monkeypatch.setattr(db, "fetchone", real_fetchone)
        assert exc_df.value.code == "ERR_STALE_WORLD_INCARNATION"
        assert exc_df.value.status_code == 409
        assert len(llm_df.calls) == 0
        assert len(prov_df.generate_calls) == 0
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_p2_r10_01_multi_image_provider_failure_unbinds_all_generated_assets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[STUB: LLM/ImageGen Provider] Verifies that when an image provider returns multiple PNGs
    (e.g., 2 images in a NAI ZIP) and attachment fails due to stale world deletion/recreation,
    EVERY generated_images row produced by that operation has message_id=NULL and room_key=NULL
    in ImageGenService.query_history() (zero stale secondary image bindings).
    """
    db, settings = await _init_db_and_chars(tmp_path)
    try:
        world_svc = WorldService(db=db, settings=settings)
        timeline = TimelineService(db=db, settings=settings)
        secrets = SecretManager(settings.secret_path)

        pack_a = _make_world_pack(
            "world_a",
            name="星塔城",
            place_id="alpha_tower",
            room_id="alpha_hall",
            room_name="星塔大厅",
            bedroom_a_id="alpha_bed_a",
            bedroom_b_id="alpha_bed_b",
            visual_style_prompt="ALPHA_P2_R1001",
        )
        pack_a_v2 = _make_world_pack(
            "world_a",
            name="星塔城V2",
            place_id="alpha_tower_v2",
            room_id="alpha_hall_v2",
            room_name="新星塔大厅",
            bedroom_a_id="alpha_bed_a_v2",
            bedroom_b_id="alpha_bed_b_v2",
            visual_style_prompt="ALPHA_P2_R1001_V2",
        )
        pack_b = _make_world_pack(
            "world_b",
            name="暗潮都市",
            place_id="beta_dock",
            room_id="beta_hall",
            room_name="暗潮主厅",
            bedroom_a_id="beta_bed_a",
            bedroom_b_id="beta_bed_b",
            visual_style_prompt="BETA_P2_R1001",
        )
        await world_svc.import_world_pack(pack_b, activate=False)
        await db.set_config(
            "image_gen_config",
            {
                "enabled": True,
                "active_backend": "nai_native",
                "nai_native": {
                    "enable_char_reference": False,
                    "enable_user_char_reference": False,
                },
            },
        )

        real_append_att = timeline.append_message_attachment

        for stage in ("mid_provider", "attach_handoff"):
            for mut_kind in ("delete", "recreate"):
                await world_svc.activate_world("world_b")
                if await db.fetchone("SELECT id FROM worlds WHERE id = 'world_a'") is not None:
                    await world_svc.delete_world("world_a")
                await world_svc.import_world_pack(pack_a, activate=True)

                msg = await timeline.append_message(
                    channel="phone",
                    room_key="phone:dm:char_a",
                    room_id=None,
                    sender_type="character",
                    sender_id="char_a",
                    visible_char_ids=["char_a"],
                    content=f"MULTI_IMG_{stage}_{mut_kind}",
                    metadata=None,
                )
                msg_id = int(msg["id"])

                async def _do_mut(_mk: str = mut_kind) -> None:
                    await world_svc.activate_world("world_b")
                    await world_svc.delete_world("world_a")
                    if _mk == "recreate":
                        await asyncio.sleep(0.002)
                        await world_svc.import_world_pack(pack_a_v2, activate=False)

                class _TwoImageProvider:
                    async def generate(self, req: ImageGenRequest) -> ImageGenResult:
                        if stage == "mid_provider":
                            await _do_mut()
                        return ImageGenResult(
                            backend="nai_native",
                            model=req.model or "nai-diffusion-4-5-full",
                            final_prompt=req.prompt,
                            negative_prompt=req.negative_prompt,
                            seed=999,
                            elapsed_ms=30,
                            images=[
                                GeneratedImageBytes(
                                    data=_MINIMAL_VALID_PNG_1X1,
                                    mime="image/png",
                                    ext="png",
                                    width=1,
                                    height=1,
                                ),
                                GeneratedImageBytes(
                                    data=_MINIMAL_VALID_PNG_1X1,
                                    mime="image/png",
                                    ext="png",
                                    width=1,
                                    height=1,
                                ),
                            ],
                            meta={},
                        )

                    async def aclose(self) -> None:
                        return None

                img_svc = ImageGenService(
                    db=db,
                    settings=settings,
                    secrets=secrets,
                    provider_factory=lambda _b, _ctx: _TwoImageProvider(),
                )

                att_mutated = {"done": False}

                @functools.wraps(real_append_att)
                async def _wrapped_att(
                    *args: Any,
                    _st: str = stage,
                    _am: dict[str, bool] = att_mutated,
                    **kwargs: Any,
                ) -> Any:
                    if _st == "attach_handoff" and not _am["done"]:
                        _am["done"] = True
                        await _do_mut()
                    return await real_append_att(*args, **kwargs)

                monkeypatch.setattr(timeline, "append_message_attachment", _wrapped_att)
                ws_hub = _RecordingWSHub()

                with pytest.raises(AppError) as exc_info:
                    await generate_image_for_message(
                        db=db,
                        llm_client=_StubImagePromptLLM(output_prompt="1girl, solo, selfie, smiling"),
                        image_gen_service=img_svc,
                        timeline_service=timeline,
                        ws_hub=ws_hub,
                        message_id=msg_id,
                        mode="selfie",
                    )

                monkeypatch.setattr(timeline, "append_message_attachment", real_append_att)

                assert exc_info.value.code == "ERR_STALE_WORLD_INCARNATION"
                assert exc_info.value.status_code == 409
                assert "message.image_ready" not in [e for e, _ in ws_hub.events]

                # Verify ZERO rows remain bound to msg_id in generated_images AND in query_history()
                bound_rows = await db.fetchall(
                    "SELECT id, message_id FROM generated_images WHERE message_id = ?",
                    (msg_id,),
                )
                assert bound_rows == [], f"Stale generated_images bindings remained: {bound_rows}"

                hist = await img_svc.query_history(limit=20)
                items = hist.get("items") or []
                assert len(items) >= 2
                for item in items:
                    assert item.get("message_id") != msg_id
                    if item.get("message_id") is None:
                        assert item.get("room_key") is None
    finally:
        await db.close()


# ===========================================================================
# 17. Codex R11 P1-R11-01 & P2-R11-01:
#     - Recover & pin world incarnation BEFORE `_load_room_info()` so same-ID
#       recreation after `_load_room_info()`, during local-time/weather, or
#       before prompt composition yields 0 LLM / 0 provider / 0 attachments
#     - Partial multi-image batch failure inside `ImageGenService.generate_image()`
#       unbinds earlier persisted `generated_images.message_id` bindings
# ===========================================================================


@pytest.mark.asyncio
async def test_p1_r11_01_transient_lookup_fault_blocks_stale_room_info_on_same_id_recreate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[STUB: LLM/ImageGen Provider] Reproduces Codex P1-R11-01 across BOTH shared-phone DM and
    group targets when initial `worlds.created_at` fails transiently and World A1 is deleted &
    recreated as A2 (same ID) at 3 pre-composition points:
    1. Immediately after `_load_room_info()`
    2. During `_resolve_local_hour_and_date()` / weather resolution
    3. Immediately before `compose_image_prompt_with_chat_main()`
    Asserts 409 ERR_STALE_WORLD_INCARNATION, 0 LLM calls, 0 provider calls, 0 attachments,
    and no `message.image_ready`, while preserving ordinary A->B switch when A1 remains intact.
    """
    import sqlite3 as _sqlite3

    db, settings = await _init_db_and_chars(tmp_path)
    try:
        world_svc = WorldService(db=db, settings=settings)
        timeline = TimelineService(db=db, settings=settings)
        secrets = SecretManager(settings.secret_path)

        pack_a1 = _make_world_pack(
            "world_a",
            name="oldalpha",
            place_id="oldalpha_place",
            room_id="oldalpha_hall",
            room_name="oldalpha_hall",
            bedroom_a_id="oldalpha_bed_a",
            bedroom_b_id="oldalpha_bed_b",
            visual_style_prompt="oldalpha_style",
        )
        pack_a2 = _make_world_pack(
            "world_a",
            name="newalpha",
            place_id="newalpha_place",
            room_id="newalpha_hall",
            room_name="newalpha_hall",
            bedroom_a_id="newalpha_bed_a",
            bedroom_b_id="newalpha_bed_b",
            visual_style_prompt="newalpha_style",
        )
        pack_b = _make_world_pack(
            "world_b",
            name="beta",
            place_id="beta_place",
            room_id="beta_hall",
            room_name="beta_hall",
            bedroom_a_id="beta_bed_a",
            bedroom_b_id="beta_bed_b",
            visual_style_prompt="beta_style",
        )
        await world_svc.import_world_pack(pack_b, activate=False)
        await db.set_config(
            "image_gen_config",
            {
                "enabled": True,
                "active_backend": "nai_native",
                "nai_native": {
                    "enable_char_reference": False,
                    "enable_user_char_reference": False,
                },
            },
        )

        real_fetchone = db.fetchone
        real_load_room_info = chat_image_mod._load_room_info
        real_resolve_local_hour = chat_image_mod._resolve_local_hour_and_date
        real_compose = chat_image_mod.compose_image_prompt_with_chat_main

        async def _reset_a1() -> None:
            await world_svc.activate_world("world_b")
            if await db.fetchone("SELECT id FROM worlds WHERE id = 'world_a'") is not None:
                await world_svc.delete_world("world_a")
            await world_svc.import_world_pack(pack_a1, activate=True)
            await db.execute_write(
                "UPDATE character_states SET room_id = 'oldalpha_hall' WHERE character_id = 'char_a'"
            )

        async def _recreate_a1_to_a2_active() -> None:
            await world_svc.activate_world("world_b")
            await world_svc.delete_world("world_a")
            await asyncio.sleep(0.002)
            await world_svc.import_world_pack(pack_a2, activate=True)

        for room_key in ("phone:dm:char_a", "phone:group"):
            for inject_point in ("after_load_room_info", "during_local_time", "before_compose"):
                await _reset_a1()
                msg = await timeline.append_message(
                    channel="phone",
                    room_key=room_key,
                    room_id=None,
                    sender_type="character",
                    sender_id="char_a",
                    visible_char_ids=["char_a"],
                    content=f"R1101_{room_key}_{inject_point}",
                    metadata=None,
                )
                msg_id = int(msg["id"])

                fault_state = {"fired": False}

                async def _one_shot_locked(
                    sql: str, params: Any = (), _st: dict[str, bool] = fault_state
                ) -> Any:
                    if not _st["fired"] and "SELECT created_at FROM worlds WHERE id = ?" in sql:
                        _st["fired"] = True
                        raise _sqlite3.OperationalError("database is locked")
                    return await real_fetchone(sql, params)

                monkeypatch.setattr(db, "fetchone", _one_shot_locked)

                recreated = {"done": False}

                async def _hook_load_room(*args: Any, _pt: str = inject_point, _rec: dict[str, bool] = recreated, **kwargs: Any) -> Any:
                    res = await real_load_room_info(*args, **kwargs)
                    if _pt == "after_load_room_info" and not _rec["done"]:
                        _rec["done"] = True
                        await _recreate_a1_to_a2_active()
                    return res

                async def _hook_local_hour(*args: Any, _pt: str = inject_point, _rec: dict[str, bool] = recreated, **kwargs: Any) -> Any:
                    res = await real_resolve_local_hour(*args, **kwargs)
                    if _pt == "during_local_time" and not _rec["done"]:
                        _rec["done"] = True
                        await _recreate_a1_to_a2_active()
                    return res

                async def _hook_compose(*args: Any, _pt: str = inject_point, _rec: dict[str, bool] = recreated, **kwargs: Any) -> Any:
                    if _pt == "before_compose" and not _rec["done"]:
                        _rec["done"] = True
                        await _recreate_a1_to_a2_active()
                    return await real_compose(*args, **kwargs)

                monkeypatch.setattr(chat_image_mod, "_load_room_info", _hook_load_room)
                monkeypatch.setattr(chat_image_mod, "_resolve_local_hour_and_date", _hook_local_hour)
                monkeypatch.setattr(chat_image_mod, "compose_image_prompt_with_chat_main", _hook_compose)

                llm_stub = _StubImagePromptLLM()
                prov = _RecordingMockImageProvider()
                img_svc = ImageGenService(
                    db=db,
                    settings=settings,
                    secrets=secrets,
                    provider_factory=lambda _b, _ctx, _p=prov: _p,
                )
                ws_hub = _RecordingWSHub()

                with pytest.raises(AppError) as exc_info:
                    await generate_image_for_message(
                        db=db,
                        llm_client=llm_stub,
                        image_gen_service=img_svc,
                        timeline_service=timeline,
                        ws_hub=ws_hub,
                        message_id=msg_id,
                        mode="selfie",
                    )

                monkeypatch.setattr(db, "fetchone", real_fetchone)
                monkeypatch.setattr(chat_image_mod, "_load_room_info", real_load_room_info)
                monkeypatch.setattr(chat_image_mod, "_resolve_local_hour_and_date", real_resolve_local_hour)
                monkeypatch.setattr(chat_image_mod, "compose_image_prompt_with_chat_main", real_compose)

                assert fault_state["fired"] is True
                assert recreated["done"] is True
                assert exc_info.value.code == "ERR_STALE_WORLD_INCARNATION"
                assert exc_info.value.status_code == 409
                assert len(llm_stub.calls) == 0, f"Stale LLM call leaked at {room_key}/{inject_point}"
                assert len(prov.generate_calls) == 0
                row_after = await db.fetchone(
                    "SELECT attachments_json FROM timeline_messages WHERE id = ?",
                    (msg_id,),
                )
                assert row_after is not None and json.loads(row_after["attachments_json"] or "[]") == []
                assert "message.image_ready" not in [e for e, _ in ws_hub.events]
                assert "message.image_failed" in [e for e, _ in ws_hub.events]

        # Positive control: one-shot initial fault + ordinary A1->B switch after _load_room_info (A1 intact) -> SUCCEEDS
        await _reset_a1()
        msg_ok = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            room_id=None,
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="R1101_ORDINARY_SWITCH_OK",
            metadata=None,
        )
        ok_fault = {"fired": False}
        ok_switched = {"done": False}

        async def _ok_locked(sql: str, params: Any = ()) -> Any:
            if not ok_fault["fired"] and "SELECT created_at FROM worlds WHERE id = ?" in sql:
                ok_fault["fired"] = True
                raise _sqlite3.OperationalError("database is locked")
            return await real_fetchone(sql, params)

        async def _ok_load_room(*args: Any, **kwargs: Any) -> Any:
            res = await real_load_room_info(*args, **kwargs)
            if not ok_switched["done"]:
                ok_switched["done"] = True
                await world_svc.activate_world("world_b")
            return res

        monkeypatch.setattr(db, "fetchone", _ok_locked)
        monkeypatch.setattr(chat_image_mod, "_load_room_info", _ok_load_room)
        prov_ok = _RecordingMockImageProvider()
        img_svc_ok = ImageGenService(
            db=db,
            settings=settings,
            secrets=secrets,
            provider_factory=lambda _b, _ctx: prov_ok,
        )
        ws_ok = _RecordingWSHub()
        res_ok = await generate_image_for_message(
            db=db,
            llm_client=_StubImagePromptLLM(output_prompt="1girl, solo, selfie, smiling"),
            image_gen_service=img_svc_ok,
            timeline_service=timeline,
            ws_hub=ws_ok,
            message_id=int(msg_ok["id"]),
            mode="selfie",
        )
        monkeypatch.setattr(db, "fetchone", real_fetchone)
        monkeypatch.setattr(chat_image_mod, "_load_room_info", real_load_room_info)
        assert ok_fault["fired"] is True
        assert ok_switched["done"] is True
        assert res_ok["ok"] is True
        assert len(prov_ok.generate_calls) == 1
        assert "message.image_ready" in [e for e, _ in ws_ok.events]
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_p2_r11_01_partial_multi_image_batch_failure_unbinds_earlier_assets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[STUB: LLM/ImageGen Provider] Reproduces Codex P2-R11-01 for both partial-batch failures:
    1. Second image storage failure (ERR_IMAGE_GEN_STORAGE_FAILED)
    2. Second image invalid bytes (ERR_IMAGE_GEN_INVALID_IMAGE)
    Verifies ImageGenService.generate_image() unbinds message_id on the earlier committed image
    before raising, so ImageGenService.query_history() shows message_id=None and room_key=None.
    """
    from app.image_gen import service as image_gen_service_mod

    db, settings = await _init_db_and_chars(tmp_path)
    try:
        timeline = TimelineService(db=db, settings=settings)
        secrets = SecretManager(settings.secret_path)

        await db.set_config(
            "image_gen_config",
            {
                "enabled": True,
                "active_backend": "nai_native",
                "nai_native": {
                    "enable_char_reference": False,
                    "enable_user_char_reference": False,
                },
            },
        )

        # Case 1: Second image invalid bytes -> ERR_IMAGE_GEN_INVALID_IMAGE
        msg_1 = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            room_id=None,
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="PARTIAL_BATCH_INVALID_BYTES",
            metadata=None,
        )
        msg_1_id = int(msg_1["id"])

        class _InvalidSecondProvider:
            async def generate(self, req: ImageGenRequest) -> ImageGenResult:
                return ImageGenResult(
                    backend="nai_native",
                    model=req.model or "nai-diffusion-4-5-full",
                    final_prompt=req.prompt,
                    negative_prompt=req.negative_prompt,
                    seed=101,
                    elapsed_ms=20,
                    images=[
                        GeneratedImageBytes(data=_MINIMAL_VALID_PNG_1X1, mime="image/png", ext="png", width=1, height=1),
                        GeneratedImageBytes(data=b"NOT_A_VALID_IMAGE_HEADER", mime="image/png", ext="png", width=1, height=1),
                    ],
                    meta={},
                )

            async def aclose(self) -> None:
                return None

        img_svc_1 = ImageGenService(
            db=db,
            settings=settings,
            secrets=secrets,
            provider_factory=lambda _b, _ctx: _InvalidSecondProvider(),
        )
        ws_1 = _RecordingWSHub()
        with pytest.raises(AppError) as exc_1:
            await generate_image_for_message(
                db=db,
                llm_client=_StubImagePromptLLM(output_prompt="1girl, solo, selfie, smiling"),
                image_gen_service=img_svc_1,
                timeline_service=timeline,
                ws_hub=ws_1,
                message_id=msg_1_id,
                mode="selfie",
            )
        assert exc_1.value.code == "ERR_IMAGE_GEN_INVALID_IMAGE"
        assert "message.image_failed" in [e for e, _ in ws_1.events]
        assert "message.image_ready" not in [e for e, _ in ws_1.events]
        assert await db.fetchall("SELECT id FROM generated_images WHERE message_id = ?", (msg_1_id,)) == []
        hist_1 = await img_svc_1.query_history(limit=20)
        assert len(hist_1["items"]) == 1
        assert hist_1["items"][0]["message_id"] is None
        assert hist_1["items"][0]["room_key"] is None

        # Case 2: Second image storage failure -> ERR_IMAGE_GEN_STORAGE_FAILED
        msg_2 = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            room_id=None,
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="PARTIAL_BATCH_STORAGE_FAIL",
            metadata=None,
        )
        msg_2_id = int(msg_2["id"])

        class _TwoValidProvider:
            async def generate(self, req: ImageGenRequest) -> ImageGenResult:
                return ImageGenResult(
                    backend="nai_native",
                    model=req.model or "nai-diffusion-4-5-full",
                    final_prompt=req.prompt,
                    negative_prompt=req.negative_prompt,
                    seed=202,
                    elapsed_ms=20,
                    images=[
                        GeneratedImageBytes(data=_MINIMAL_VALID_PNG_1X1, mime="image/png", ext="png", width=1, height=1),
                        GeneratedImageBytes(data=_MINIMAL_VALID_PNG_1X1, mime="image/png", ext="png", width=1, height=1),
                    ],
                    meta={},
                )

            async def aclose(self) -> None:
                return None

        real_atomic_write = image_gen_service_mod._atomic_write_binary
        write_count = {"n": 0}

        def _fail_second_write(path: Path, data: bytes, mode: int = 0o600) -> None:
            write_count["n"] += 1
            if write_count["n"] == 2:
                raise OSError("simulated disk full on second image")
            real_atomic_write(path, data, mode=mode)

        monkeypatch.setattr(image_gen_service_mod, "_atomic_write_binary", _fail_second_write)
        img_svc_2 = ImageGenService(
            db=db,
            settings=settings,
            secrets=secrets,
            provider_factory=lambda _b, _ctx: _TwoValidProvider(),
        )
        ws_2 = _RecordingWSHub()
        with pytest.raises(AppError) as exc_2:
            await generate_image_for_message(
                db=db,
                llm_client=_StubImagePromptLLM(output_prompt="1girl, solo, selfie, smiling"),
                image_gen_service=img_svc_2,
                timeline_service=timeline,
                ws_hub=ws_2,
                message_id=msg_2_id,
                mode="selfie",
            )
        monkeypatch.setattr(image_gen_service_mod, "_atomic_write_binary", real_atomic_write)
        assert exc_2.value.code == "ERR_IMAGE_GEN_STORAGE_FAILED"
        assert "message.image_failed" in [e for e, _ in ws_2.events]
        assert "message.image_ready" not in [e for e, _ in ws_2.events]
        assert await db.fetchall("SELECT id FROM generated_images WHERE message_id = ?", (msg_2_id,)) == []
        hist_2 = await img_svc_2.query_history(limit=20)
        assert len(hist_2["items"]) == 2
        for item in hist_2["items"]:
            assert item["message_id"] is None
            assert item["room_key"] is None
    finally:
        await db.close()


# ===========================================================================
# 18. Codex R12 P1-R12-01, P2-R12-01 & P2-R12-02:
#     - Pre-pin joined room_name/place_name on shared-phone incidental room_id
#       MUST be discarded & never leak after A1 deletion/recreation as A2
#     - Incomplete `(world_id, "")` incarnation (blank created_at or missing row)
#       MUST fail closed instead of bypassing recovery
#     - Cancellation during SQLite COMMIT on 2nd image in multi-image batch
#       MUST still unbind EVERY candidate asset including the committing 2nd image
# ===========================================================================


@pytest.mark.asyncio
async def test_p1_r12_01_and_p2_r12_01_shared_phone_incidental_room_and_incomplete_incarnation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[STUB: LLM/ImageGen Provider] Reproduces Codex P1-R12-01 (DM + Group with non-null
    incidental room_id from deleted World A1 recreated as A2 during initial lookup fault) and
    P2-R12-01 (blank worlds.created_at or missing initial worlds row).
    """
    import sqlite3 as _sqlite3

    db, settings = await _init_db_and_chars(tmp_path)
    try:
        world_svc = WorldService(db=db, settings=settings)
        timeline = TimelineService(db=db, settings=settings)
        secrets = SecretManager(settings.secret_path)

        pack_a1 = _make_world_pack(
            "world_a",
            name="oldalpha",
            place_id="oldalpha_place",
            room_id="oldalpha_hall",
            room_name="DELETED_A1_HALL_NAME",
            bedroom_a_id="oldalpha_bed_a",
            bedroom_b_id="oldalpha_bed_b",
            visual_style_prompt="OLDALPHA_STYLE_R12",
        )
        pack_a2 = _make_world_pack(
            "world_a",
            name="newalpha",
            place_id="newalpha_place",
            room_id="newalpha_hall",
            room_name="NEWALPHA_HALL_NAME",
            bedroom_a_id="newalpha_bed_a",
            bedroom_b_id="newalpha_bed_b",
            visual_style_prompt="NEWALPHA_STYLE_R12",
        )
        pack_b = _make_world_pack(
            "world_b",
            name="beta",
            place_id="beta_place",
            room_id="beta_hall",
            room_name="BETA_HALL_NAME",
            bedroom_a_id="beta_bed_a",
            bedroom_b_id="beta_bed_b",
            visual_style_prompt="BETA_STYLE_R12",
        )
        await world_svc.import_world_pack(pack_b, activate=False)
        await db.set_config(
            "image_gen_config",
            {
                "enabled": True,
                "active_backend": "nai_native",
                "nai_native": {
                    "enable_char_reference": False,
                    "enable_user_char_reference": False,
                },
            },
        )

        real_fetchone = db.fetchone

        # Part 1 (P1-R12-01): DM + Group shared-phone messages with non-null incidental room_id
        for room_key in ("phone:dm:char_a", "phone:group"):
            await world_svc.activate_world("world_b")
            if await db.fetchone("SELECT id FROM worlds WHERE id = 'world_a'") is not None:
                await world_svc.delete_world("world_a")
            await world_svc.import_world_pack(pack_a1, activate=True)

            # Create ordinary shared-phone message carrying incidental room_id='oldalpha_hall'
            msg = await timeline.append_message(
                channel="phone",
                room_key=room_key,
                room_id="oldalpha_hall",
                sender_type="character",
                sender_id="char_a",
                visible_char_ids=["char_a"],
                content=f"R1201_SHARED_{room_key}",
                metadata=None,
            )
            msg_id = int(msg["id"])
            loaded_pre = await timeline.get_message(msg_id)
            assert loaded_pre is not None
            assert loaded_pre["room_id"] == "oldalpha_hall"
            assert loaded_pre["room_name"] == "DELETED_A1_HALL_NAME"

            # During initial world lookup fault: delete A1 -> recreate & activate A2, and ensure
            # char_a has room_id=NULL so fresh _load_room_info returns no usable room
            fault_state = {"fired": False}

            async def _fault_and_recreate(
                sql: str, params: Any = (), _st: dict[str, bool] = fault_state
            ) -> Any:
                if not _st["fired"] and "SELECT created_at FROM worlds WHERE id = ?" in sql:
                    _st["fired"] = True
                    await world_svc.activate_world("world_b")
                    await world_svc.delete_world("world_a")
                    await asyncio.sleep(0.002)
                    await world_svc.import_world_pack(pack_a2, activate=True)
                    await db.execute_write(
                        "UPDATE character_states SET room_id = NULL WHERE character_id = 'char_a'"
                    )
                    raise _sqlite3.OperationalError("database is locked")
                return await real_fetchone(sql, params)

            monkeypatch.setattr(db, "fetchone", _fault_and_recreate)
            llm_stub = _StubImagePromptLLM(output_prompt="1girl, solo, selfie, smiling")
            prov = _RecordingMockImageProvider()
            img_svc = ImageGenService(
                db=db,
                settings=settings,
                secrets=secrets,
                provider_factory=lambda _b, _ctx, _p=prov: _p,
            )
            ws_hub = _RecordingWSHub()

            res = await generate_image_for_message(
                db=db,
                llm_client=llm_stub,
                image_gen_service=img_svc,
                timeline_service=timeline,
                ws_hub=ws_hub,
                message_id=msg_id,
                mode="selfie",
            )
            monkeypatch.setattr(db, "fetchone", real_fetchone)

            assert fault_state["fired"] is True
            assert res["ok"] is True
            assert len(llm_stub.calls) == 1
            prompt_blob = str(llm_stub.calls[0]["system_prompt"]) + "\n" + "\n".join(
                str(m.get("content") or "") for m in llm_stub.calls[0]["messages"]
            )
            assert "DELETED_A1_HALL_NAME" not in prompt_blob
            assert "oldalpha" not in prompt_blob
            assert "NEWALPHA_STYLE_R12" in prompt_blob

        # Also test direct compose_image_prompt_with_chat_main() with stale pre-loaded dict carrying
        # deleted incidental room_id + pre-pin room_name/place_name
        primary_row = await db.fetchone("SELECT * FROM characters WHERE id = 'char_a'")
        assert primary_row is not None
        direct_llm = _StubImagePromptLLM(output_prompt="1girl, solo, selfie, smiling")
        await compose_image_prompt_with_chat_main(
            db,
            direct_llm,
            mode="selfie",
            backend_type="nai_native",
            target_msg={
                "id": msg_id,
                "channel": "phone",
                "room_key": "phone:dm:char_a",
                "room_id": "oldalpha_hall",
                "room_name": "DELETED_A1_HALL_NAME",
                "place_name": "oldalpha主建筑",
                "sender_id": "char_a",
                "content": "direct stale dict",
            },
            primary_char=dict(primary_row),
        )
        direct_blob = str(direct_llm.calls[0]["system_prompt"]) + "\n" + "\n".join(
            str(m.get("content") or "") for m in direct_llm.calls[0]["messages"]
        )
        assert "DELETED_A1_HALL_NAME" not in direct_blob
        assert "oldalpha主建筑" not in direct_blob

        # Part 2 (P2-R12-01): Blank worlds.created_at MUST fail closed (not return half-pinned pair)
        await db.execute_write("UPDATE worlds SET created_at = '' WHERE id = 'world_a'")
        msg_blank = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            room_id=None,
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="R1201_BLANK_CREATED_AT",
            metadata=None,
        )
        llm_blank = _StubImagePromptLLM()
        prov_blank = _RecordingMockImageProvider()
        img_svc_blank = ImageGenService(
            db=db,
            settings=settings,
            secrets=secrets,
            provider_factory=lambda _b, _ctx: prov_blank,
        )
        ws_blank = _RecordingWSHub()
        with pytest.raises(AppError) as exc_blank:
            await generate_image_for_message(
                db=db,
                llm_client=llm_blank,
                image_gen_service=img_svc_blank,
                timeline_service=timeline,
                ws_hub=ws_blank,
                message_id=int(msg_blank["id"]),
                mode="selfie",
            )
        assert exc_blank.value.code == "ERR_STALE_WORLD_INCARNATION"
        assert exc_blank.value.status_code == 409
        assert len(llm_blank.calls) == 0
        assert len(prov_blank.generate_calls) == 0
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_p2_r12_02_cancellation_during_sqlite_commit_unbinds_committing_asset(
    tmp_path: Path,
) -> None:
    """[STUB: ImageGen Provider] Reproduces Codex P2-R12-02: asyncio task cancellation arriving
    right as SQLite executes COMMIT for the 2nd image in a 2-image batch MUST still unbind
    message_id on BOTH the 1st image AND the committing 2nd image.
    """
    db, settings = await _init_db_and_chars(tmp_path)
    try:
        timeline = TimelineService(db=db, settings=settings)
        secrets = SecretManager(settings.secret_path)

        await db.set_config(
            "image_gen_config",
            {
                "enabled": True,
                "active_backend": "nai_native",
                "nai_native": {
                    "enable_char_reference": False,
                    "enable_user_char_reference": False,
                },
            },
        )
        msg = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            room_id=None,
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="CANCEL_DURING_SECOND_COMMIT",
            metadata=None,
        )
        msg_id = int(msg["id"])

        class _TwoPngProvider:
            async def generate(self, req: ImageGenRequest) -> ImageGenResult:
                return ImageGenResult(
                    backend="nai_native",
                    model=req.model or "nai-diffusion-4-5-full",
                    final_prompt=req.prompt,
                    negative_prompt=req.negative_prompt,
                    seed=303,
                    elapsed_ms=10,
                    images=[
                        GeneratedImageBytes(data=_MINIMAL_VALID_PNG_1X1, mime="image/png", ext="png", width=1, height=1),
                        GeneratedImageBytes(data=_MINIMAL_VALID_PNG_1X1, mime="image/png", ext="png", width=1, height=1),
                    ],
                    meta={},
                )

            async def aclose(self) -> None:
                return None

        img_svc = ImageGenService(
            db=db,
            settings=settings,
            secrets=secrets,
            provider_factory=lambda _b, _ctx: _TwoPngProvider(),
        )

        loop = asyncio.get_running_loop()
        task_holder: dict[str, asyncio.Task[Any] | None] = {"task": None}
        insert_commits = {"inserts": 0, "cancelled": False}

        def _trace_cb(sql: str) -> None:
            upper = sql.strip().upper()
            if "INSERT INTO GENERATED_IMAGES" in upper:
                insert_commits["inserts"] += 1
            elif upper.startswith("COMMIT") and insert_commits["inserts"] == 2 and not insert_commits["cancelled"]:
                insert_commits["cancelled"] = True
                t = task_holder["task"]
                if t is not None:
                    loop.call_soon_threadsafe(t.cancel)

        await db.conn.set_trace_callback(_trace_cb)
        try:
            task = asyncio.create_task(
                img_svc.generate_image(
                    prompt="1girl, solo, selfie",
                    character_id="char_a",
                    message_id=msg_id,
                    kind="chat_selfie",
                )
            )
            task_holder["task"] = task
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            await db.conn.set_trace_callback(None)

        assert insert_commits["cancelled"] is True
        bound_rows = await db.fetchall(
            "SELECT id, message_id FROM generated_images WHERE message_id = ?",
            (msg_id,),
        )
        assert bound_rows == [], f"Stale bound rows survived commit-boundary cancellation: {bound_rows}"
        hist = await img_svc.query_history(limit=20)
        assert len(hist["items"]) >= 1
        for item in hist["items"]:
            assert item["message_id"] is None
            assert item["room_key"] is None
    finally:
        await db.close()


# ===========================================================================
# 19. Codex R13 P1-R13-01:
#     Direct `compose_image_prompt_with_chat_main()` with same-slug room
#     recreation injected BETWEEN `_resolve_target_provenance_probe()` and
#     `_resolve_active_world_context()` MUST refresh DB `room_id` post-pin
#     and NEVER leak pre-pin caller `room_name`/`place_name` (DM & Group)
# ===========================================================================


@pytest.mark.asyncio
async def test_p1_r13_01_direct_composer_same_slug_recreate_between_probe_and_world_pin(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[STUB: LLM] Reproduces Codex P1-R13-01 for both shared-phone DM and group messages:
    1. A1 contains room slug `alpha_hall` named `oldalpha_HALL`.
    2. Shared-phone message references `alpha_hall`; pre-loaded dict carries `oldalpha_HALL`
       and `oldalpha主建筑`.
    3. Direct `compose_image_prompt_with_chat_main()` reads authoritative A1 `target_probe`.
    4. Immediately between `_resolve_target_provenance_probe()` and `_resolve_active_world_context()`,
       A1 is deleted (`ON DELETE SET NULL` clears DB `timeline_messages.room_id = NULL`) and
       recreated as A2 reusing the EXACT SAME room slug `alpha_hall` (`newalpha_HALL`).
    5. Asserts the outbound prompt contains ZERO `oldalpha_HALL` / `oldalpha主建筑` and carries
       only A2's `newalpha_STYLE`.
    """
    db, settings = await _init_db_and_chars(tmp_path)
    try:
        world_svc = WorldService(db=db, settings=settings)
        timeline = TimelineService(db=db, settings=settings)

        pack_a1 = _make_world_pack(
            "world_a",
            name="oldalpha",
            place_id="alpha_place",
            room_id="alpha_hall",
            room_name="oldalpha_HALL",
            bedroom_a_id="alpha_bed_a",
            bedroom_b_id="alpha_bed_b",
            visual_style_prompt="oldalpha_STYLE",
        )
        pack_a2 = _make_world_pack(
            "world_a",
            name="newalpha",
            place_id="alpha_place",
            room_id="alpha_hall",
            room_name="newalpha_HALL",
            bedroom_a_id="alpha_bed_a",
            bedroom_b_id="alpha_bed_b",
            visual_style_prompt="newalpha_STYLE",
        )
        pack_b = _make_world_pack(
            "world_b",
            name="beta",
            place_id="beta_place",
            room_id="beta_hall",
            room_name="beta_HALL",
            bedroom_a_id="beta_bed_a",
            bedroom_b_id="beta_bed_b",
            visual_style_prompt="beta_STYLE",
        )
        await world_svc.import_world_pack(pack_b, activate=False)

        primary_row = await db.fetchone("SELECT * FROM characters WHERE id = 'char_a'")
        assert primary_row is not None
        primary_char = dict(primary_row)

        real_resolve_probe = chat_image_mod._resolve_target_provenance_probe

        for room_key in ("phone:dm:char_a", "phone:group"):
            await world_svc.activate_world("world_b")
            if await db.fetchone("SELECT id FROM worlds WHERE id = 'world_a'") is not None:
                await world_svc.delete_world("world_a")
            await world_svc.import_world_pack(pack_a1, activate=True)

            msg = await timeline.append_message(
                channel="phone",
                room_key=room_key,
                room_id="alpha_hall",
                sender_type="character",
                sender_id="char_a",
                visible_char_ids=["char_a"],
                content=f"P1_R13_01_{room_key}",
                metadata=None,
            )
            msg_id = int(msg["id"])
            preloaded_msg = await timeline.get_message(msg_id)
            assert preloaded_msg is not None
            assert preloaded_msg["room_id"] == "alpha_hall"
            assert preloaded_msg["room_name"] == "oldalpha_HALL"

            recreated = {"done": False}

            async def _probe_then_recreate_same_slug(
                *args: Any, _rec: dict[str, bool] = recreated, **kwargs: Any
            ) -> Any:
                res = await real_resolve_probe(*args, **kwargs)
                if not _rec["done"]:
                    _rec["done"] = True
                    # Probe captured A1's `alpha_hall` before recreation!
                    assert res[0].get("room_id") == "alpha_hall"
                    await world_svc.activate_world("world_b")
                    await world_svc.delete_world("world_a")
                    await asyncio.sleep(0.002)
                    await world_svc.import_world_pack(pack_a2, activate=True)
                return res

            monkeypatch.setattr(
                chat_image_mod,
                "_resolve_target_provenance_probe",
                _probe_then_recreate_same_slug,
            )

            llm_calls: list[dict[str, Any]] = []

            class _GuardRunningLLM:
                async def complete(
                    self,
                    *,
                    pre_request_guard: Any = None,
                    **kwargs: Any,
                ) -> LLMResult:
                    if callable(pre_request_guard):
                        gres = pre_request_guard()
                        if asyncio.iscoroutine(gres):
                            await gres
                    llm_calls.append(kwargs)
                    return LLMResult(
                        content="1girl, solo, selfie, smiling",
                        thought_content="",
                        raw_reasoning="",
                        trace_id="tr_r1301",
                        usage={},
                        provider_id="stub",
                        model_id="stub",
                        latency_ms=1,
                    )

            await compose_image_prompt_with_chat_main(
                db,
                _GuardRunningLLM(),
                mode="selfie",
                backend_type="nai_native",
                target_msg=preloaded_msg,
                primary_char=primary_char,
            )
            monkeypatch.setattr(
                chat_image_mod, "_resolve_target_provenance_probe", real_resolve_probe
            )

            assert recreated["done"] is True
            # Confirm DB row's room_id was indeed cleared to NULL by ON DELETE SET NULL
            db_row = await db.fetchone("SELECT room_id FROM timeline_messages WHERE id = ?", (msg_id,))
            assert db_row is not None and db_row["room_id"] is None

            assert len(llm_calls) == 1
            prompt_blob = str(llm_calls[0]["system_prompt"]) + "\n" + "\n".join(
                str(m.get("content") or "") for m in llm_calls[0]["messages"]
            )
            assert "oldalpha_HALL" not in prompt_blob
            assert "oldalpha" not in prompt_blob
            assert "newalpha_STYLE" in prompt_blob
    finally:
        await db.close()


# ===========================================================================
# 20. Codex R14 P1-R14-01 & P1-R14-02:
#     - Preloaded A1 `room_info` (both from `_load_room_info()` carrying
#       `world_created_at` AND manually stripped of `world_created_at`) MUST
#       NOT leak into A2 prompts for DB-backed shared-phone DM/group targets
#     - Transient `sqlite3.OperationalError` during initial provenance query
#       MUST fail closed (409 ERR_STALE_WORLD_INCARNATION) and NEVER downgrade
#       a DB-backed target into an untrusted caller dict allowing A1 fallback
# ===========================================================================


@pytest.mark.asyncio
async def test_p1_r14_01_and_p1_r14_02_preloaded_room_info_and_initial_probe_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[STUB: LLM] Reproduces BOTH Codex R14 P1 findings across DM & Group targets:
    - P1-R14-01: preloaded A1 `_load_room_info()` (with `world_created_at` AND stripped
      of `world_created_at`) passed to `compose_image_prompt_with_chat_main()` after A1 -> A2
      same-slug recreation MUST NOT leak A1 room name, description, or bg_prompt.
    - P1-R14-02: one-shot `sqlite3.OperationalError` on initial `_resolve_target_provenance_probe()`
      MUST fail closed with 409 `ERR_STALE_WORLD_INCARNATION` (0 LLM calls).
    """
    import sqlite3 as _sqlite3

    db, settings = await _init_db_and_chars(tmp_path)
    try:
        world_svc = WorldService(db=db, settings=settings)
        timeline = TimelineService(db=db, settings=settings)

        pack_a1 = _make_world_pack(
            "world_a",
            name="oldalpha",
            place_id="alpha_place",
            room_id="alpha_hall",
            room_name="oldalpha_HALL",
            bedroom_a_id="alpha_bed_a",
            bedroom_b_id="alpha_bed_b",
            visual_style_prompt="oldalpha_STYLE",
        )
        pack_a2 = _make_world_pack(
            "world_a",
            name="newalpha",
            place_id="alpha_place",
            room_id="alpha_hall",
            room_name="newalpha_HALL",
            bedroom_a_id="alpha_bed_a",
            bedroom_b_id="alpha_bed_b",
            visual_style_prompt="newalpha_STYLE",
        )
        pack_b = _make_world_pack(
            "world_b",
            name="beta",
            place_id="beta_place",
            room_id="beta_hall",
            room_name="beta_HALL",
            bedroom_a_id="beta_bed_a",
            bedroom_b_id="beta_bed_b",
            visual_style_prompt="beta_STYLE",
        )
        await world_svc.import_world_pack(pack_b, activate=False)

        primary_row = await db.fetchone("SELECT * FROM characters WHERE id = 'char_a'")
        assert primary_row is not None
        primary_char = dict(primary_row)

        real_fetchone = db.fetchone

        for room_key in ("phone:dm:char_a", "phone:group"):
            await world_svc.activate_world("world_b")
            if await db.fetchone("SELECT id FROM worlds WHERE id = 'world_a'") is not None:
                await world_svc.delete_world("world_a")
            await world_svc.import_world_pack(pack_a1, activate=True)

            msg = await timeline.append_message(
                channel="phone",
                room_key=room_key,
                room_id="alpha_hall",
                sender_type="character",
                sender_id="char_a",
                visible_char_ids=["char_a"],
                content=f"P1_R14_{room_key}",
                metadata=None,
            )
            msg_id = int(msg["id"])
            preloaded_msg = await timeline.get_message(msg_id)
            assert preloaded_msg is not None

            # Preload legitimate A1 room_info via `_load_room_info()` BEFORE recreation
            preloaded_room_a1 = await chat_image_mod._load_room_info(
                db, "alpha_hall", "char_a", active_world_id="world_a"
            )
            assert preloaded_room_a1 is not None
            assert preloaded_room_a1.get("world_created_at"), (
                "_load_room_info() MUST populate world_created_at"
            )
            stripped_room_a1 = {
                k: v for k, v in preloaded_room_a1.items() if k != "world_created_at"
            }

            # Delete A1 and recreate as A2 reusing exact same room slug `alpha_hall`
            await world_svc.activate_world("world_b")
            await world_svc.delete_world("world_a")
            await asyncio.sleep(0.002)
            await world_svc.import_world_pack(pack_a2, activate=True)

            # P1-R14-01A: Preloaded A1 room_info (with world_created_at) MUST be discarded
            # P1-R14-01B: Preloaded A1 room_info (WITHOUT world_created_at) MUST ALSO be discarded
            for variant_name, stale_room in (
                ("with_wca", preloaded_room_a1),
                ("without_wca", stripped_room_a1),
            ):
                llm_stub = _StubImagePromptLLM(output_prompt="1girl, solo, selfie, smiling")
                await compose_image_prompt_with_chat_main(
                    db,
                    llm_stub,
                    mode="selfie",
                    backend_type="nai_native",
                    target_msg=preloaded_msg,
                    primary_char=primary_char,
                    room_info=stale_room,
                )
                assert len(llm_stub.calls) == 1
                blob = str(llm_stub.calls[0]["system_prompt"]) + "\n" + "\n".join(
                    str(m.get("content") or "") for m in llm_stub.calls[0]["messages"]
                )
                assert "oldalpha_HALL" not in blob, (
                    f"A1 room leaked in {room_key}/{variant_name}: {blob}"
                )
                assert "oldalpha" not in blob, (
                    f"A1 world text leaked in {room_key}/{variant_name}: {blob}"
                )
                assert "newalpha_STYLE" in blob

            # P1-R14-02: One-shot sqlite3.OperationalError on initial provenance query
            # MUST fail closed with 409 ERR_STALE_WORLD_INCARNATION and 0 LLM calls
            probe_fault = {"fired": False}

            async def _fault_initial_probe(
                sql: str, params: Any = (), _st: dict[str, bool] = probe_fault
            ) -> Any:
                if (
                    not _st["fired"]
                    and "FROM timeline_messages" in sql
                    and "reply_to_message_id" in sql
                ):
                    _st["fired"] = True
                    raise _sqlite3.OperationalError("database is locked")
                return await real_fetchone(sql, params)

            monkeypatch.setattr(db, "fetchone", _fault_initial_probe)
            llm_probe_err = _StubImagePromptLLM(output_prompt="1girl, solo, selfie, smiling")
            with pytest.raises(AppError) as exc_probe:
                await compose_image_prompt_with_chat_main(
                    db,
                    llm_probe_err,
                    mode="selfie",
                    backend_type="nai_native",
                    target_msg=preloaded_msg,
                    primary_char=primary_char,
                )
            monkeypatch.setattr(db, "fetchone", real_fetchone)
            assert probe_fault["fired"] is True
            assert exc_probe.value.code == "ERR_STALE_WORLD_INCARNATION"
            assert exc_probe.value.status_code == 409
            assert len(llm_probe_err.calls) == 0
    finally:
        await db.close()
