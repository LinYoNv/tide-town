"""End-to-end regression tests for Codex R5 P1-R5-02: AirCoordinator world isolation & cache keys.

Verifies:
1. Room slug reuse across worlds (`world_alpha` overwrite deletes `alpha_hall` -> `room_id=NULL`
   with `metadata.world_id="world_alpha"`, then `world_beta` reuses `alpha_hall`):
   - `build_shared_blackboard` and `decide_speakers` strictly exclude World A messages and
     legacy `room_id=NULL` orphans from both the blackboard and real requests sent to
     `air_judge_a` and `air_judge_b`.
   - `_load_last_spoke_map` excludes World A speaks and stale `character_read_cursors`.
   - Cross-world `reply_to` quoting World A is scrubbed before Level 3.5 and Level 4 judge prompts.
2. Shared `phone:dm:*` and `phone:group`:
   - Cross-world directed reports (both metadata-stamped and legacy `directed_scenes`-only) are
     filtered out when switching worlds, while ordinary untagged shared phone messages survive
     even across multi-page `tm.seq < cursor_seq` cursor pagination.
3. Same-ID world delete + recreate (`world_created_at` incarnation change):
   - Blackboard cache keys incorporate `(active_world_id, active_world_created_at)`, preventing
     cache hits across incarnations (including synchronous `get_cached_blackboard`, async
     `get_cached_blackboard_for_active_world`, Level 1 fast-path, and `decide_followup_speaker`).
   - Lingering prior-incarnation rows with mismatched `world_created_at` are filtered out.
4. `_advance_blackboard_after_reply` fallback `seq` lookup never adopts cross-world rows.

All database, world, timeline, and coordinator paths run against real SQLite + real migrations
+ real services. Only the upstream decision model client is explicitly marked `[STUB: Decision]`.
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from app.chat.air_coordinator import AirCoordinator
from app.chat.timeline_service import TimelineService
from app.chat.window_summary import load_world_created_at
from app.config import Settings
from app.db.database import Database, utc_now_iso
from app.db.migrations import BUILTIN_TIDE_TOWN_WORLD_ID, run_migrations
from app.llm.decision_client import DecisionAnswer, DecisionResult
from app.world.world_service import (
    WORLD_PACK_FORMAT,
    WORLD_PACK_SCHEMA_VERSION,
    WorldService,
)

CHAR_A = "char_a"
CHAR_B = "char_b"


class _CapturingDecisionClient:
    """[STUB: Decision] Captures every state/questions/manifest sent to air_judge_a / air_judge_b."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def resolve_route(self, purpose: str) -> Any:
        if purpose == "air_judge_a":
            return SimpleNamespace(
                provider_id="prov_judge_a",
                provider_key_id="key_a",
                model_id="judge-model-a",
                protocol="decision_systemone",
                enabled=True,
            )
        if purpose == "air_judge_b":
            return SimpleNamespace(
                provider_id="prov_judge_b",
                provider_key_id="key_b",
                model_id="judge-model-b",
                protocol="decision_gemini",
                enabled=True,
            )
        return None

    async def decide(
        self,
        *,
        purpose: str,
        state: str,
        questions: dict[str, Any],
        timeout_s: float = 6.0,
        cancel_event: asyncio.Event | None = None,
        manifest: dict[str, Any] | None = None,
        allow_fallback: bool = True,
        task: str | None = None,
        **_kwargs: Any,
    ) -> DecisionResult:
        _ = (timeout_s, cancel_event, allow_fallback)
        self.calls.append(
            {
                "purpose": purpose,
                "task": task,
                "state": state,
                "questions": dict(questions),
                "manifest": dict(manifest) if isinstance(manifest, dict) else None,
            }
        )
        answers: dict[str, DecisionAnswer] = {}
        if "primary_speaker" in questions:
            answers["primary_speaker"] = DecisionAnswer(
                type="choice",
                choice="c1",
                probabilities={"c0": 0.15, "c1": 0.85},
            )
        for q_key in questions:
            if q_key.startswith("speak_"):
                answers[q_key] = DecisionAnswer(
                    type="noul",
                    noul=0.85 if q_key == "speak_1" else 0.15,
                )
        if "allow_followup" in questions:
            answers["allow_followup"] = DecisionAnswer(type="noul", noul=0.20)
        if "address_all" in questions:
            answers["address_all"] = DecisionAnswer(type="noul", noul=0.10)
        if "followup_action" in questions:
            answers["followup_action"] = DecisionAnswer(
                type="choice",
                choice="STOP",
                probabilities={"STOP": 0.90, "banter": 0.04, "add_on": 0.03, "answer": 0.03},
            )
        if "should_followup" in questions:
            answers["should_followup"] = DecisionAnswer(type="noul", noul=0.10)
        if "next_speaker" in questions:
            answers["next_speaker"] = DecisionAnswer(
                type="choice",
                choice="STOP",
                probabilities={"STOP": 0.92},
            )
        if "followup_style" in questions:
            answers["followup_style"] = DecisionAnswer(type="choice", choice="add_on")

        return DecisionResult(
            answers=answers,
            model_id=f"model-{purpose}",
            provider_id=f"prov-{purpose}",
            protocol="decision_systemone",
            trace_id=f"tr_{purpose}_{len(self.calls)}",
        )


def _make_pack(
    world_id: str,
    *,
    name: str,
    place_id: str,
    hall_room_id: str,
    hall_name: str,
    bedroom_a_id: str,
    bedroom_b_id: str,
) -> dict[str, Any]:
    return {
        "format": WORLD_PACK_FORMAT,
        "schema_version": WORLD_PACK_SCHEMA_VERSION,
        "world": {
            "id": world_id,
            "name": name,
            "badge_char": name[0],
            "subtitle": f"{name}测试世界",
            "genre_style": "slice_of_life",
            "theme_key": "warm_paper",
            "world_prompt": f"{name}独立世界设定。",
            "home_place_id": place_id,
            "default_spawn_room_id": hall_room_id,
            "user_bedroom_room_id": bedroom_a_id,
        },
        "places": [
            {
                "id": place_id,
                "name": f"{name}主建筑",
                "category": "residential",
                "floors": [{"id": "1f", "name": "一层", "sort_order": 1}],
                "rooms": [
                    {
                        "id": hall_room_id,
                        "floor_id": "1f",
                        "name": hall_name,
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


async def _init_env(
    tmp_path: Path,
) -> tuple[Settings, Database, WorldService, TimelineService, _CapturingDecisionClient, AirCoordinator]:
    settings = Settings(
        data_dir=tmp_path / "data",
        admin_password="AirWorldIsolationPassword!2026",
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
              (id, name, aliases_json, short_bio, persona_text, default_routine_json,
               sort_order, enabled, created_at, updated_at)
            VALUES
              ('char_a', '林小晚', '["小晚"]', '细心室友', '林小晚温柔自然。',
               '{"wake_hour":7,"sleep_hour":23,"bedroom_room_id":"home_char_a_bedroom"}', 1, 1, ?, ?),
              ('char_b', '苏晴', '["阿晴"]', '冷静室友', '苏晴温和冷静。',
               '{"wake_hour":7,"sleep_hour":23,"bedroom_room_id":"home_char_b_bedroom"}', 2, 1, ?, ?)
            """,
            (now, now, now, now),
        )
        await conn.execute(
            """
            INSERT INTO character_states
              (character_id, room_id, activity_text, activity_basis, sleep_state, mood_updated_at, updated_at)
            VALUES
              ('char_a', 'home_living', '整理书架', 'planned', 'awake', ?, ?),
              ('char_b', 'home_living', '泡热茶', 'planned', 'awake', ?, ?)
            """,
            (now, now, now, now),
        )

    world_svc = WorldService(db=db, settings=settings)
    timeline = TimelineService(db=db, settings=settings)
    decision_stub = _CapturingDecisionClient()
    coord = AirCoordinator(
        db=db,
        settings=settings,
        timeline_service=timeline,
        decision_client=decision_stub,
        hedge_delay_s=0.0,
    )
    return settings, db, world_svc, timeline, decision_stub, coord


# ===========================================================================
# 1. Codex R5 P1-R5-02: Room slug reuse after World A overwrite -> World B
# ===========================================================================


@pytest.mark.asyncio
async def test_room_slug_reuse_after_overwrite_blocks_alpha_leak_to_blackboard_and_judges(
    tmp_path: Path,
) -> None:
    """World A overwrites & drops `alpha_hall` (`room_id=NULL`, `metadata.world_id="world_alpha"`),
    then World B reuses `alpha_hall`: neither shared blackboard nor `air_judge_a`/`air_judge_b`
    may receive `ALPHA_OLD_USER`, `ALPHA_OLD_REPLY`, legacy orphan rows, stale presence, or
    cross-world `reply_to` quotes.
    """
    _, db, world_svc, timeline, decision_stub, coord = await _init_env(tmp_path)
    try:
        # 1. Create & activate World A with room `alpha_hall`.
        pack_a_v1 = _make_pack(
            "world_alpha",
            name="阿尔法城",
            place_id="alpha_place",
            hall_room_id="alpha_hall",
            hall_name="阿尔法大厅",
            bedroom_a_id="alpha_bed_a",
            bedroom_b_id="alpha_bed_b",
        )
        await world_svc.import_world_pack(pack_a_v1, activate=True)

        # 2. Persist co-visible World A user message + character reply + read cursor.
        old_user = await timeline.append_message(
            channel="in_person",
            room_key="room:alpha_hall",
            room_id="alpha_hall",
            sender_type="user",
            sender_id="user",
            visible_char_ids=[CHAR_A, CHAR_B],
            content="ALPHA_OLD_USER: 昨晚在阿尔法大厅藏好的钥匙在哪里？",
        )
        old_reply = await timeline.append_message(
            channel="in_person",
            room_key="room:alpha_hall",
            room_id="alpha_hall",
            sender_type="character",
            sender_id=CHAR_A,
            visible_char_ids=[CHAR_A, CHAR_B],
            content="ALPHA_OLD_REPLY: 钥匙就在阿尔法大厅壁炉右边。",
        )
        await timeline.update_read_cursor(CHAR_A, "room:alpha_hall", old_reply["seq"], spoke=True)

        # Also plant a legacy pre-stamp orphan row (room_id=NULL, metadata_json=NULL) in room:alpha_hall.
        async with db.write_transaction() as conn:
            orphan_seq = await db.next_timeline_seq(conn)
            await conn.execute(
                """
                INSERT INTO timeline_messages (
                  seq, channel, room_key, room_id, sender_type, sender_id,
                  visible_char_ids_json, content, attachments_json,
                  is_proactive, recalled_at, metadata_json, created_at
                )
                VALUES (?, 'in_person', 'room:alpha_hall', NULL, 'character', ?,
                        ?, 'LEGACY_ORPHAN_ALPHA_MSG', '[]', 0, NULL, NULL, ?)
                """,
                (orphan_seq, CHAR_B, json.dumps([CHAR_A, CHAR_B]), utc_now_iso()),
            )

        # Warm World A blackboard cache under room:alpha_hall to verify cache cannot leak either.
        board_alpha = await coord.build_shared_blackboard("room:alpha_hall", [CHAR_A, CHAR_B])
        assert board_alpha.world_id == "world_alpha"
        assert "ALPHA_OLD_REPLY" in board_alpha.formatted_text
        assert "ALPHA_OLD_USER" in board_alpha.formatted_text

        # 3. Overwrite World A removing `alpha_hall` (FK ON DELETE SET NULL nulls room_id on old rows).
        pack_a_v2 = _make_pack(
            "world_alpha",
            name="阿尔法城改建版",
            place_id="alpha_place_v2",
            hall_room_id="alpha_plaza",
            hall_name="阿尔法广场",
            bedroom_a_id="alpha_bed_a2",
            bedroom_b_id="alpha_bed_b2",
        )
        await world_svc.import_world_pack(pack_a_v2, overwrite_world_id="world_alpha")

        # Verify precondition in SQLite: old World A messages survived overwrite with room_id IS NULL
        # and immutable metadata.world_id == "world_alpha".
        for mid in (old_user["id"], old_reply["id"]):
            row = await db.fetchone(
                "SELECT room_id, room_key, metadata_json FROM timeline_messages WHERE id = ?",
                (mid,),
            )
            assert row is not None
            assert row["room_id"] is None
            assert row["room_key"] == "room:alpha_hall"
            assert json.loads(row["metadata_json"])["world_id"] == "world_alpha"

        # 4. Create & activate World B reusing the EXACT SAME room slug `alpha_hall`.
        pack_b = _make_pack(
            "world_beta",
            name="贝塔港",
            place_id="beta_place",
            hall_room_id="alpha_hall",
            hall_name="贝塔大厅",
            bedroom_a_id="beta_bed_a",
            bedroom_b_id="beta_bed_b",
        )
        await world_svc.import_world_pack(pack_b, activate=True)
        beta_created_at = await load_world_created_at(db, "world_beta")
        assert beta_created_at

        # Cached blackboard MUST miss for World B before rebuild.
        assert await coord.get_cached_blackboard_for_active_world("room:alpha_hall") is None

        # 5. Persist new World B user message in reused room:alpha_hall.
        new_beta_user = await timeline.append_message(
            channel="in_person",
            room_key="room:alpha_hall",
            room_id="alpha_hall",
            sender_type="user",
            sender_id="user",
            visible_char_ids=[CHAR_A, CHAR_B],
            content="BETA_NEW_USER: 今天贝塔大厅的窗外风真大。",
        )

        # 6. Verify build_shared_blackboard strictly isolates to World B.
        board_beta = await coord.build_shared_blackboard("room:alpha_hall", [CHAR_A, CHAR_B])
        assert board_beta.world_id == "world_beta"
        assert board_beta.world_created_at == beta_created_at
        assert [e["id"] for e in board_beta.entries] == [new_beta_user["id"]]
        assert "BETA_NEW_USER" in board_beta.formatted_text
        assert "ALPHA_OLD_REPLY" not in board_beta.formatted_text
        assert "ALPHA_OLD_USER" not in board_beta.formatted_text
        assert "LEGACY_ORPHAN_ALPHA_MSG" not in board_beta.formatted_text

        # Stale World A speak + stale character_read_cursors MUST NOT mark char_a as "在场".
        presence_map = {p["id"]: p["presence_status"] for p in board_beta.participants}
        assert presence_map == {CHAR_A: "旁听", CHAR_B: "旁听"}

        # 7. Run decide_speakers with hedge_delay_s=0.0 so BOTH air_judge_a and air_judge_b
        #    are invoked and inspect their actual captured requests!
        decision_stub.calls.clear()
        decision = await coord.decide_speakers(
            "room:alpha_hall",
            "BETA_NEW_USER: 今天贝塔大厅的窗外风真大。",
            [CHAR_A, CHAR_B],
            hedge_delay_s=0.0,
        )
        assert decision.targets == [CHAR_B]
        purposes_seen = {c["purpose"] for c in decision_stub.calls}
        assert purposes_seen == {"air_judge_a", "air_judge_b"}

        for call in decision_stub.calls:
            sent_state = call["state"]
            manifest_blob = json.dumps(call["manifest"], ensure_ascii=False)
            assert "BETA_NEW_USER" in sent_state
            for forbidden in ("ALPHA_OLD_REPLY", "ALPHA_OLD_USER", "LEGACY_ORPHAN_ALPHA_MSG"):
                assert forbidden not in sent_state
                assert forbidden not in manifest_blob

        # 8. Cross-world reply_to quoting World A's old_reply MUST be scrubbed (no Level 3.5 hijack
        #    and no excerpt leak into Level 4 judge state).
        decision_stub.calls.clear()
        cross_world_reply_to = {
            "id": old_reply["id"],
            "sender_type": "character",
            "sender_id": CHAR_A,
            "sender_name": "林小晚",
            "excerpt": "ALPHA_OLD_REPLY: 钥匙就在阿尔法大厅壁炉右边。",
            "recalled": False,
        }
        decision_with_bad_quote = await coord.decide_speakers(
            "room:alpha_hall",
            "嗯，窗外起风了。",
            [CHAR_A, CHAR_B],
            reply_to=cross_world_reply_to,
            hedge_delay_s=0.0,
        )
        assert decision_with_bad_quote.level != "level3_reply_quote"
        assert decision_stub.calls
        for call in decision_stub.calls:
            assert "ALPHA_OLD_REPLY" not in call["state"]
            assert "壁炉右边" not in call["state"]
    finally:
        await db.close()


# ===========================================================================
# 2. Shared phone DM & Group: drop cross-world directed reports, keep ordinary shared chats
# ===========================================================================


@pytest.mark.asyncio
async def test_shared_phone_dm_and_group_filter_directed_reports_and_paginate_ordinary_messages(
    tmp_path: Path,
) -> None:
    """Switching World A -> World B filters World A directed reports (stamped & legacy scene-table)
    out of `phone:dm:*` and `phone:group` blackboards while preserving ordinary shared phone
    messages even when >1 page of newer World A reports sits ahead of them.
    """
    _, db, world_svc, timeline, decision_stub, coord = await _init_env(tmp_path)
    try:
        pack_a = _make_pack(
            "world_alpha",
            name="阿尔法城",
            place_id="alpha_place",
            hall_room_id="alpha_hall",
            hall_name="阿尔法大厅",
            bedroom_a_id="alpha_bed_a",
            bedroom_b_id="alpha_bed_b",
        )
        pack_b = _make_pack(
            "world_beta",
            name="贝塔港",
            place_id="beta_place",
            hall_room_id="beta_hall",
            hall_name="贝塔大厅",
            bedroom_a_id="beta_bed_a",
            bedroom_b_id="beta_bed_b",
        )
        await world_svc.import_world_pack(pack_a, activate=True)
        await world_svc.import_world_pack(pack_b, activate=False)

        # Register a World A directed_scenes row to verify legacy directed_scene_id-only resolution.
        now = utc_now_iso()
        await db.execute_write(
            """
            INSERT INTO directed_scenes (
              scene_id, world_id, initiator_id, target_id,
              transport, directive, status, created_at, updated_at
            )
            VALUES ('scene_alpha_legacy', 'world_alpha', ?, ?, 'phone', '问候对方', 'completed', ?, ?)
            """,
            (CHAR_A, CHAR_B, now, now),
        )

        # (a) Shared DM: ordinary proactive DM (even with incidental room_id="alpha_hall") +
        #     two World A directed reports (one metadata-stamped, one legacy directed_scene_id only).
        shared_proactive_dm = await timeline.append_message(
            channel="phone",
            room_key=f"phone:dm:{CHAR_A}",
            room_id="alpha_hall",
            sender_type="character",
            sender_id=CHAR_A,
            visible_char_ids=[CHAR_A],
            content="SHARED_PROACTIVE_DM_KEEP: 早安，今天记得按时吃午饭呀。",
            is_proactive=True,
            metadata={"proactive_trigger": "morning_care"},
        )
        await timeline.append_message(
            channel="phone",
            room_key=f"phone:dm:{CHAR_A}",
            room_id=None,
            sender_type="character",
            sender_id=CHAR_A,
            visible_char_ids=[CHAR_A],
            content="ALPHA_DIRECTED_REPORT_STAMPED: 我帮你在阿尔法大厅问完苏晴了。",
            metadata={
                "directed_scene_id": "scene_alpha_stamped",
                "directed_report": True,
                "world_id": "world_alpha",
            },
        )
        # Insert a legacy directed report carrying ONLY directed_scene_id (no world_id in JSON).
        async with db.write_transaction() as conn:
            legacy_seq = await db.next_timeline_seq(conn)
            await conn.execute(
                """
                INSERT INTO timeline_messages (
                  seq, channel, room_key, room_id, sender_type, sender_id,
                  visible_char_ids_json, content, attachments_json,
                  is_proactive, recalled_at, metadata_json, created_at
                )
                VALUES (?, 'phone', ?, NULL, 'character', ?, ?,
                        'ALPHA_DIRECTED_REPORT_LEGACY_SCENE: 旧版定向汇报内容',
                        '[]', 0, NULL, ?, ?)
                """,
                (
                    legacy_seq,
                    f"phone:dm:{CHAR_A}",
                    CHAR_A,
                    json.dumps([CHAR_A]),
                    json.dumps({"directed_scene_id": "scene_alpha_legacy", "directed_report": True}),
                    utc_now_iso(),
                ),
            )

        # (b) Shared phone:group: 4 ordinary shared messages buried under 25 newer World A reports
        #     (forces multiple `tm.seq < cursor_seq` pages when limit=4).
        kept_group_ids: list[int] = []
        for idx in range(1, 5):
            m = await timeline.append_message(
                channel="phone",
                room_key="phone:group",
                room_id="alpha_hall",
                sender_type="user" if idx % 2 == 1 else "character",
                sender_id="user" if idx % 2 == 1 else CHAR_A,
                visible_char_ids=[CHAR_A, CHAR_B],
                content=f"SHARED_GROUP_KEEP_{idx}",
            )
            kept_group_ids.append(m["id"])

        for idx in range(1, 26):
            await timeline.append_message(
                channel="phone",
                room_key="phone:group",
                room_id=None,
                sender_type="character",
                sender_id=CHAR_B,
                visible_char_ids=[CHAR_A, CHAR_B],
                content=f"ALPHA_GROUP_REPORT_FLOOD_{idx}",
                metadata={
                    "directed_scene_id": f"scene_alpha_flood_{idx}",
                    "directed_report": True,
                    "world_id": "world_alpha",
                },
            )

        # Switch active world to World B.
        await world_svc.activate_world("world_beta")

        # Verify shared DM blackboard keeps ordinary proactive DM and drops both World A reports.
        dm_board = await coord.build_shared_blackboard(f"phone:dm:{CHAR_A}", [CHAR_A], limit=8)
        assert dm_board.world_id == "world_beta"
        assert [e["id"] for e in dm_board.entries] == [shared_proactive_dm["id"]]
        assert "SHARED_PROACTIVE_DM_KEEP" in dm_board.formatted_text
        assert "ALPHA_DIRECTED_REPORT_STAMPED" not in dm_board.formatted_text
        assert "ALPHA_DIRECTED_REPORT_LEGACY_SCENE" not in dm_board.formatted_text

        # Verify shared group blackboard paginates past all 25 World A reports and recovers all 4 ordinary chats.
        group_board = await coord.build_shared_blackboard("phone:group", [CHAR_A, CHAR_B], limit=4)
        assert [e["id"] for e in group_board.entries] == kept_group_ids
        assert [e["content"] for e in group_board.entries] == [
            f"SHARED_GROUP_KEEP_{i}" for i in range(1, 5)
        ]
        assert "ALPHA_GROUP_REPORT_FLOOD" not in group_board.formatted_text

        # Verify decide_speakers on phone:group passes only ordinary shared messages to judges.
        decision_stub.calls.clear()
        await coord.decide_speakers(
            "phone:group",
            "今晚大家想吃火锅吗？",
            [CHAR_A, CHAR_B],
            blackboard_limit=4,
            hedge_delay_s=0.0,
        )
        assert decision_stub.calls
        for call in decision_stub.calls:
            assert "SHARED_GROUP_KEEP_4" in call["state"]
            assert "ALPHA_GROUP_REPORT_FLOOD" not in call["state"]
    finally:
        await db.close()


# ===========================================================================
# 3. Same-ID world delete & recreate: cache key incarnation isolation + ghost filter
# ===========================================================================


@pytest.mark.asyncio
async def test_same_id_world_delete_and_recreate_isolates_blackboard_cache_and_incarnation(
    tmp_path: Path,
) -> None:
    """Deleting and recreating the exact same `world_id` with a new `worlds.created_at` MUST
    prevent blackboard cache hits across incarnations (both direct cache lookups and followup
    judge fallback) and filter any lingering prior-incarnation rows.
    """
    _, db, world_svc, timeline, decision_stub, coord = await _init_env(tmp_path)
    try:
        pack_v1 = _make_pack(
            "world_reborn",
            name="星港一代",
            place_id="reborn_place",
            hall_room_id="reborn_hall",
            hall_name="星港大厅",
            bedroom_a_id="reborn_bed_a",
            bedroom_b_id="reborn_bed_b",
        )
        await world_svc.import_world_pack(pack_v1, activate=True)
        t1 = "2026-01-01T00:00:00.000000Z"
        await db.execute_write(
            "UPDATE worlds SET created_at = ? WHERE id = 'world_reborn'",
            (t1,),
        )

        # Persist incarnation-1 messages and populate blackboard cache.
        await timeline.append_message(
            channel="in_person",
            room_key="room:reborn_hall",
            room_id="reborn_hall",
            sender_type="user",
            sender_id="user",
            visible_char_ids=[CHAR_A, CHAR_B],
            content="REBORN_V1_USER: 一代星港暗号。",
        )
        await timeline.append_message(
            channel="in_person",
            room_key="room:reborn_hall",
            room_id="reborn_hall",
            sender_type="character",
            sender_id=CHAR_A,
            visible_char_ids=[CHAR_A, CHAR_B],
            content="REBORN_V1_REPLY: 我记下一代暗号了。",
        )

        board_v1 = await coord.build_shared_blackboard("room:reborn_hall", [CHAR_A, CHAR_B])
        assert board_v1.world_id == "world_reborn"
        assert board_v1.world_created_at == t1
        assert "REBORN_V1_REPLY" in board_v1.formatted_text
        assert coord.get_cached_blackboard("room:reborn_hall") is board_v1
        assert await coord.get_cached_blackboard_for_active_world("room:reborn_hall") is board_v1

        # Switch away so WorldService.delete_world can delete `world_reborn`, then recreate the
        # SAME world_id + SAME room slug with a new created_at.
        await world_svc.activate_world(BUILTIN_TIDE_TOWN_WORLD_ID)
        await world_svc.delete_world("world_reborn")
        pack_v2 = _make_pack(
            "world_reborn",
            name="星港二代",
            place_id="reborn_place",
            hall_room_id="reborn_hall",
            hall_name="全新星港大厅",
            bedroom_a_id="reborn_bed_a",
            bedroom_b_id="reborn_bed_b",
        )
        await world_svc.import_world_pack(pack_v2, activate=True)
        t2 = "2026-06-01T12:00:00.000000Z"
        await db.execute_write(
            "UPDATE worlds SET created_at = ? WHERE id = 'world_reborn'",
            (t2,),
        )
        assert t2 != t1

        # (a) Explicit & live active-world cache lookups MUST miss incarnation 1's cached board!
        assert (
            coord.get_cached_blackboard(
                "room:reborn_hall",
                world_id="world_reborn",
                world_created_at=t2,
            )
            is None
        )
        assert await coord.get_cached_blackboard_for_active_world("room:reborn_hall") is None

        # (b) Even after a 0ms Level 1 `@mention` fast-path (which skips build_shared_blackboard),
        #     synchronous get_cached_blackboard(room_key) MUST return None (never board_v1!).
        dec_at = await coord.decide_speakers("room:reborn_hall", "@林小晚 你好", [CHAR_A, CHAR_B])
        assert dec_at.level == "level1_at_mention"
        assert coord.get_cached_blackboard("room:reborn_hall") is None

        # (c) decide_followup_speaker with recent_messages=None MUST NOT pull board_v1 into judge state.
        decision_stub.calls.clear()
        profiles_v2 = await coord.resolve_profiles([CHAR_A, CHAR_B], room_key="room:reborn_hall")
        await coord.decide_followup_speaker(
            room_key="room:reborn_hall",
            speak_counts={CHAR_A: 1},
            last_speaker_id=CHAR_A,
            eligible_profiles=[p for p in profiles_v2 if p.id == CHAR_B],
            bot_chain_count=0,
            max_bot_chain=2,
            recent_messages=None,
            latest_reply_text="刚到新大厅，感觉很宽敞呢。",
            all_profiles=profiles_v2,
            followup_mode="judge",
        )
        assert decision_stub.calls
        for call in decision_stub.calls:
            assert "REBORN_V1_REPLY" not in call["state"]
            assert "REBORN_V1_USER" not in call["state"]

        # (d) Even if a prior-incarnation row (world_id="world_reborn", world_created_at=t1)
        #     lingers in timeline_messages, build_shared_blackboard MUST filter it out by created_at.
        async with db.write_transaction() as conn:
            ghost_seq = await db.next_timeline_seq(conn)
            await conn.execute(
                """
                INSERT INTO timeline_messages (
                  seq, channel, room_key, room_id, sender_type, sender_id,
                  visible_char_ids_json, content, attachments_json,
                  is_proactive, recalled_at, metadata_json, created_at
                )
                VALUES (?, 'in_person', 'room:reborn_hall', 'reborn_hall', 'character', ?,
                        ?, 'GHOST_INCARNATION_V1_ROW', '[]', 0, NULL, ?, ?)
                """,
                (
                    ghost_seq,
                    CHAR_A,
                    json.dumps([CHAR_A, CHAR_B]),
                    json.dumps({"world_id": "world_reborn", "world_created_at": t1}),
                    utc_now_iso(),
                ),
            )
        msg_v2 = await timeline.append_message(
            channel="in_person",
            room_key="room:reborn_hall",
            room_id="reborn_hall",
            sender_type="user",
            sender_id="user",
            visible_char_ids=[CHAR_A, CHAR_B],
            content="REBORN_V2_USER: 欢迎来到全新的星港二代。",
        )

        board_v2 = await coord.build_shared_blackboard("room:reborn_hall", [CHAR_A, CHAR_B])
        assert board_v2.world_id == "world_reborn"
        assert board_v2.world_created_at == t2
        assert [e["id"] for e in board_v2.entries] == [msg_v2["id"]]
        assert "REBORN_V2_USER" in board_v2.formatted_text
        assert "GHOST_INCARNATION_V1_ROW" not in board_v2.formatted_text
        assert "REBORN_V1_REPLY" not in board_v2.formatted_text

        # Both incarnations occupy distinct cache keys; active lookup resolves strictly to board_v2.
        assert coord.get_cached_blackboard("room:reborn_hall") is board_v2
        assert coord.get_cached_blackboard(
            "room:reborn_hall",
            world_id="world_reborn",
            world_created_at=t1,
        ) is board_v1
        assert coord.get_cached_blackboard(
            "room:reborn_hall",
            world_id="world_reborn",
            world_created_at=t2,
        ) is board_v2
    finally:
        await db.close()


# ===========================================================================
# 4. _advance_blackboard_after_reply fallback seq query obeys active world
# ===========================================================================


@pytest.mark.asyncio
async def test_advance_blackboard_after_reply_fallback_seq_ignores_cross_world_rows(
    tmp_path: Path,
) -> None:
    """When `message_dict` is None and `persist_if_missing=False`, `_advance_blackboard_after_reply`
    must not adopt a foreign-world `timeline_messages.seq` from a reused `room_key`.
    """
    _, db, world_svc, timeline, _, coord = await _init_env(tmp_path)
    try:
        pack_a_v1 = _make_pack(
            "world_alpha",
            name="阿尔法城",
            place_id="alpha_place",
            hall_room_id="alpha_hall",
            hall_name="阿尔法大厅",
            bedroom_a_id="alpha_bed_a",
            bedroom_b_id="alpha_bed_b",
        )
        await world_svc.import_world_pack(pack_a_v1, activate=True)

        alpha_reply = await timeline.append_message(
            channel="in_person",
            room_key="room:alpha_hall",
            room_id="alpha_hall",
            sender_type="character",
            sender_id=CHAR_A,
            visible_char_ids=[CHAR_A, CHAR_B],
            content="ALPHA_ONLY_REPLY",
        )

        # Overwrite World A dropping alpha_hall, then activate World B reusing alpha_hall.
        pack_a_v2 = _make_pack(
            "world_alpha",
            name="阿尔法城改建版",
            place_id="alpha_place_v2",
            hall_room_id="alpha_plaza",
            hall_name="阿尔法广场",
            bedroom_a_id="alpha_bed_a2",
            bedroom_b_id="alpha_bed_b2",
        )
        await world_svc.import_world_pack(pack_a_v2, overwrite_world_id="world_alpha")

        pack_b = _make_pack(
            "world_beta",
            name="贝塔港",
            place_id="beta_place",
            hall_room_id="alpha_hall",
            hall_name="贝塔大厅",
            bedroom_a_id="beta_bed_a",
            bedroom_b_id="beta_bed_b",
        )
        await world_svc.import_world_pack(pack_b, activate=True)

        # Clear any cursor and call _advance_blackboard_after_reply with no saved_msg in World B.
        await db.execute_write(
            "DELETE FROM character_read_cursors WHERE character_id = ? AND scope_key = 'room:alpha_hall'",
            (CHAR_A,),
        )
        _, board = await coord._advance_blackboard_after_reply(
            room_key="room:alpha_hall",
            char_id=CHAR_A,
            visible_char_ids=[CHAR_A, CHAR_B],
            content="",
            message_dict=None,
            channel="in_person",
            room_id="alpha_hall",
            persist_if_missing=False,
            blackboard_limit=8,
            now_utc=datetime.now(timezone.utc),
        )
        assert board.entries == []
        assert board.latest_seq == 0
        cursor_row = await db.fetchone(
            "SELECT last_seen_seq FROM character_read_cursors WHERE character_id = ? AND scope_key = 'room:alpha_hall'",
            (CHAR_A,),
        )
        assert cursor_row is None or int(cursor_row["last_seen_seq"]) != int(alpha_reply["seq"])
    finally:
        await db.close()
