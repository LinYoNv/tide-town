"""Focused tests for AI free-dressing switch, DB migration, and chat free_change."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from app.config import AppError, Settings
from app.db.database import Database, utc_now_iso
from app.db.migrations import run_migrations
from app.llm.client import LLMResult
from app.world import free_dressing as free
from app.world.wardrobe_ai import process_chat_outfit_turn
from app.world.wardrobe_state import EMPTY_NOTE
from app.world.wardrobe_store import (
    compute_outfit_fingerprint,
    create_wardrobe_item,
    get_current_outfit,
    get_current_outfit_raw_for_cas,
    set_outfit_lock,
    wear_outfit_if_unchanged,
)


class _RecordingWSHub:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    async def broadcast(self, event_type: str, payload: dict[str, Any]) -> None:
        self.events.append((event_type, payload))


class _StubChatLLM:
    def __init__(self, payloads: list[dict[str, Any]]) -> None:
        self._payloads = list(payloads)
        self.calls: list[dict[str, Any]] = []

    async def complete(
        self,
        *,
        purpose: str,
        system_prompt: str,
        messages: list[dict[str, Any]],
        manifest: dict[str, Any] | Any,
        character_id: str | None = None,
        params: dict[str, Any] | None = None,
    ) -> LLMResult:
        self.calls.append(
            {
                "purpose": purpose,
                "system_prompt": system_prompt,
                "messages": messages,
                "character_id": character_id,
            }
        )
        payload = self._payloads.pop(0) if self._payloads else {"changes": [], "gift": {"is_clothing_gift": False}}
        return LLMResult(
            content=json.dumps(payload, ensure_ascii=False),
            thought_content="",
            raw_reasoning="",
            model_id="stub-text-model",
            provider_id="stub-provider",
            trace_id=f"tr_llm_{len(self.calls)}",
            latency_ms=5,
        )


async def _init_db(tmp_path: Path) -> tuple[Settings, Database]:
    settings = Settings(data_dir=tmp_path / "data")
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    await run_migrations(db)
    now = utc_now_iso()
    async with db.write_transaction() as conn:
        for cid, name in (("char_a", "角色甲"), ("char_b", "角色乙")):
            await conn.execute(
                """
                INSERT INTO characters (
                    id, name, short_bio, persona_text,
                    default_routine_json, enabled, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, 1, ?, ?)
                """,
                (
                    cid,
                    name,
                    "测试简介",
                    "测试人设",
                    json.dumps({"default_outfit": "米白毛衣配牛仔裤"}, ensure_ascii=False),
                    now,
                    now,
                ),
            )
    return settings, db


@pytest.mark.asyncio
async def test_ai_dressing_switch_and_reset_on_free_off(tmp_path: Path) -> None:
    _, db = await _init_db(tmp_path)
    try:
        assert await free.preferences(db, "char_a") == {"free_dressing": False, "ai_dressing": False}
        assert await free.ai_enabled(db, "char_a") is False

        with pytest.raises(AppError) as exc:
            await free.set_ai_enabled(db, "char_a", True)
        assert exc.value.code == "ERR_FREE_DRESSING_OFF"

        await free.set_enabled(db, "char_a", True)
        assert await free.preferences(db, "char_a") == {"free_dressing": True, "ai_dressing": False}

        await free.set_ai_enabled(db, "char_a", True)
        assert await free.preferences(db, "char_a") == {"free_dressing": True, "ai_dressing": True}
        assert await free.preferences(db, "char_b") == {"free_dressing": False, "ai_dressing": False}

        # Turning off free_dressing clears ai_dressing; re-enabling does not restore it.
        await free.set_enabled(db, "char_a", False)
        assert await free.preferences(db, "char_a") == {"free_dressing": False, "ai_dressing": False}

        await free.set_enabled(db, "char_a", True)
        assert await free.preferences(db, "char_a") == {"free_dressing": True, "ai_dressing": False}
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_ai_dressing_migration_adds_column(tmp_path: Path) -> None:
    _, db = await _init_db(tmp_path)
    try:
        async with db.write_transaction() as conn:
            await conn.execute("DROP TABLE wardrobe_preferences")
            await conn.execute(
                """
                CREATE TABLE wardrobe_preferences (
                  character_id TEXT PRIMARY KEY NOT NULL REFERENCES characters(id) ON DELETE CASCADE,
                  free_dressing INTEGER NOT NULL DEFAULT 0 CHECK (free_dressing IN (0,1))
                )
                """
            )
            await conn.execute(
                "INSERT INTO wardrobe_preferences(character_id, free_dressing) VALUES ('char_a', 1)"
            )

        await run_migrations(db)

        row = await db.fetchone(
            "SELECT free_dressing, ai_dressing FROM wardrobe_preferences WHERE character_id = 'char_a'"
        )
        assert row is not None
        assert int(row["free_dressing"]) == 1
        assert int(row["ai_dressing"]) == 0
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_chat_outfit_turn_free_change_equip_remove_restore_and_favorite(tmp_path: Path) -> None:
    settings, db = await _init_db(tmp_path)
    try:
        hub = _RecordingWSHub()
        await free.set_enabled(db, "char_a", True)
        await free.set_ai_enabled(db, "char_a", True)
        fav = await free.collect(
            db,
            "char_a",
            free.Piece(
                slot="outerwear",
                name="蓝色风衣",
                description="藏青色长款风衣",
                visual_tags="navy trench coat",
            ),
        )

        # Turn 1: equip saved favorite coat + two custom pieces
        llm_1 = _StubChatLLM(
            [
                {
                    "changes": [
                        {
                            "character_id": "char_a",
                            "action": "free_change",
                            "equip_piece_ids": [fav["id"]],
                            "equip_pieces": [
                                {
                                    "slot": "top",
                                    "name": "白色衬衫",
                                    "description": "修身白衬衫",
                                    "visual_tags": "white shirt",
                                },
                                {
                                    "slot": "bottom",
                                    "name": "黑色短裙",
                                    "description": "黑色百褶短裙",
                                    "visual_tags": "black pleated skirt",
                                },
                            ],
                        }
                    ],
                    "gift": {"is_clothing_gift": False},
                }
            ]
        )
        res_1 = await process_chat_outfit_turn(
            db,
            llm_1,
            settings,
            hub,
            room_key="in_person:home_a",
            room_char_ids=["char_a"],
            trigger_message_id=101,
            user_text="外面起风了，换上蓝色风衣配白衬衫和短裙吧",
            reply_items=[{"character_id": "char_a", "character_name": "角色甲", "content": "好呀，我这就穿上"}],
            pre_decision={"has_outfit_change": True, "has_text_gift": False, "trace_id": "tr_1"},
        )
        assert res_1["processed"] is True
        assert fav["id"] in llm_1.calls[0]["messages"][0]["content"]

        cur_1 = await get_current_outfit(db, "char_a")
        assert cur_1 is not None
        assert cur_1["free_layers"]["removed"] == []
        assert len(cur_1["free_layers"]["pieces"]) == 3
        assert "navy trench coat" in cur_1["visual_tags"]
        assert "white shirt" in cur_1["visual_tags"]
        assert "black pleated skirt" in cur_1["visual_tags"]

        # Turn 2: remove outerwear
        llm_2 = _StubChatLLM(
            [
                {
                    "changes": [
                        {
                            "character_id": "char_a",
                            "action": "free_change",
                            "remove_slots": ["outerwear"],
                        }
                    ],
                    "gift": {"is_clothing_gift": False},
                }
            ]
        )
        await process_chat_outfit_turn(
            db,
            llm_2,
            settings,
            hub,
            room_key="in_person:home_a",
            room_char_ids=["char_a"],
            trigger_message_id=102,
            user_text="屋里挺暖和的，把外套脱了吧",
            reply_items=[{"character_id": "char_a", "character_name": "角色甲", "content": "嗯，我把风衣脱掉"}],
            pre_decision={"has_outfit_change": True, "has_text_gift": False, "trace_id": "tr_2"},
        )
        cur_2 = await get_current_outfit(db, "char_a")
        assert cur_2 is not None
        assert cur_2["free_layers"]["removed"] == ["outerwear"]
        assert "navy trench coat" not in cur_2["visual_tags"]
        assert "white shirt" in cur_2["visual_tags"]

        # Turn 3: restore exact original coat
        llm_3 = _StubChatLLM(
            [
                {
                    "changes": [
                        {
                            "character_id": "char_a",
                            "action": "free_change",
                            "restore_slots": ["outerwear"],
                        }
                    ],
                    "gift": {"is_clothing_gift": False},
                }
            ]
        )
        await process_chat_outfit_turn(
            db,
            llm_3,
            settings,
            hub,
            room_key="in_person:home_a",
            room_char_ids=["char_a"],
            trigger_message_id=103,
            user_text="又要出门了，把刚刚的风衣穿回来吧",
            reply_items=[{"character_id": "char_a", "character_name": "角色甲", "content": "好，我把风衣重新穿好"}],
            pre_decision={"has_outfit_change": True, "has_text_gift": False, "trace_id": "tr_3"},
        )
        cur_3 = await get_current_outfit(db, "char_a")
        assert cur_3 is not None
        assert cur_3["free_layers"]["removed"] == []
        coat = next(p for p in cur_3["free_layers"]["pieces"] if p["slot"] == "outerwear")
        assert coat["name"] == "蓝色风衣"
        assert coat["description"] == "藏青色长款风衣"
        assert "navy trench coat" in cur_3["visual_tags"]

        # Turn 4: remove all slots -> keeps valid outfit with EMPTY_NOTE
        llm_4 = _StubChatLLM(
            [
                {
                    "changes": [
                        {
                            "character_id": "char_a",
                            "action": "free_change",
                            "remove_slots": ["outerwear", "top", "bottom"],
                        }
                    ],
                    "gift": {"is_clothing_gift": False},
                }
            ]
        )
        await process_chat_outfit_turn(
            db,
            llm_4,
            settings,
            hub,
            room_key="in_person:home_a",
            room_char_ids=["char_a"],
            trigger_message_id=104,
            user_text="去泡澡啦，把衣服都脱下来吧",
            reply_items=[{"character_id": "char_a", "character_name": "角色甲", "content": "嗯，我把衣服脱了"}],
            pre_decision={"has_outfit_change": True, "has_text_gift": False, "trace_id": "tr_4"},
        )
        cur_4 = await get_current_outfit(db, "char_a")
        assert cur_4 is not None
        assert cur_4["description"] == EMPTY_NOTE
        assert cur_4["visual_tags"] == ""
        assert set(cur_4["free_layers"]["removed"]) == {"outerwear", "top", "bottom"}
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_chat_outfit_turn_free_change_respects_switch_lock_and_cas(tmp_path: Path) -> None:
    settings, db = await _init_db(tmp_path)
    try:
        hub = _RecordingWSHub()
        await free.set_enabled(db, "char_a", True)
        # Seed a current free-dressing outfit manually.
        seed_ver = compute_outfit_fingerprint(await get_current_outfit(db, "char_a"))
        await free.apply(
            db,
            "char_a",
            free.ApplyDraft(
                version=seed_ver,
                pieces=[
                    free.Piece(
                        slot="top",
                        name="白色衬衫",
                        description="修身白衬衫",
                        visual_tags="white shirt",
                    )
                ],
            ),
            local_date="2026-05-01",
        )
        before = await get_current_outfit(db, "char_a")
        assert before is not None

        # 1) ai_dressing is False -> context omitted and free_change skipped
        llm_off = _StubChatLLM(
            [
                {
                    "changes": [
                        {
                            "character_id": "char_a",
                            "action": "free_change",
                            "remove_slots": ["top"],
                        }
                    ],
                    "gift": {"is_clothing_gift": False},
                }
            ]
        )
        await process_chat_outfit_turn(
            db,
            llm_off,
            settings,
            hub,
            room_key="in_person:home_a",
            room_char_ids=["char_a"],
            trigger_message_id=201,
            user_text="把衬衫脱了吧",
            reply_items=[{"character_id": "char_a", "character_name": "角色甲", "content": "嗯，我脱掉衬衫"}],
            pre_decision={"has_outfit_change": True, "has_text_gift": False, "trace_id": "tr_off"},
        )
        assert "AI 自主穿搭：已开启" not in llm_off.calls[0]["messages"][0]["content"]
        after_off = await get_current_outfit(db, "char_a")
        assert after_off is not None
        assert after_off["free_layers"] == before["free_layers"]

        # 2) ai_dressing True + locked_by_user True -> free_change skipped
        await free.set_ai_enabled(db, "char_a", True)
        await set_outfit_lock(db, "char_a", True)
        llm_lock = _StubChatLLM(
            [
                {
                    "changes": [
                        {
                            "character_id": "char_a",
                            "action": "free_change",
                            "remove_slots": ["top"],
                        }
                    ],
                    "gift": {"is_clothing_gift": False},
                }
            ]
        )
        await process_chat_outfit_turn(
            db,
            llm_lock,
            settings,
            hub,
            room_key="in_person:home_a",
            room_char_ids=["char_a"],
            trigger_message_id=202,
            user_text="把衬衫脱了吧",
            reply_items=[{"character_id": "char_a", "character_name": "角色甲", "content": "嗯，我脱掉衬衫"}],
            pre_decision={"has_outfit_change": True, "has_text_gift": False, "trace_id": "tr_lock"},
        )
        after_lock = await get_current_outfit(db, "char_a")
        assert after_lock is not None
        assert after_lock["free_layers"] == before["free_layers"]
        assert after_lock["locked_by_user"] is True

        # 3) Mid-flight free_dressing turned off -> returns skipped_ai_disabled instead of raising
        await set_outfit_lock(db, "char_a", False)
        cur_unlocked = await get_current_outfit(db, "char_a")
        assert cur_unlocked is not None
        fp = compute_outfit_fingerprint(cur_unlocked)
        await free.set_enabled(db, "char_a", False)
        res_mid = await wear_outfit_if_unchanged(
            db,
            "char_a",
            expected_fingerprint=fp,
            free_layers={"pieces": [], "removed": []},
            name="自由穿搭",
            category="outdoor",
            description=EMPTY_NOTE,
            visual_tags="",
            source="chat_change",
            trigger_message_id=203,
        )
        assert res_mid["status"] == "skipped_ai_disabled"

        # 4) Stale CAS snapshot -> does not overwrite newer manual outfit
        await free.set_enabled(db, "char_a", True)
        await free.set_ai_enabled(db, "char_a", True)
        await free.apply(
            db,
            "char_a",
            free.ApplyDraft(
                version=fp,
                pieces=[
                    free.Piece(
                        slot="top",
                        name="黑色针织衫",
                        description="黑色修身针织衫",
                        visual_tags="black knit sweater",
                    )
                ],
            ),
            local_date="2026-05-01",
        )
        res_stale = await wear_outfit_if_unchanged(
            db,
            "char_a",
            expected_fingerprint=fp,
            free_layers={"pieces": cur_unlocked["free_layers"]["pieces"], "removed": ["top"]},
            name="自由穿搭",
            category="outdoor",
            description=EMPTY_NOTE,
            visual_tags="",
            source="chat_change",
            trigger_message_id=204,
        )
        assert res_stale["status"] in ("skipped_changed", "skipped_stale_message", "skipped_conflict")
        final_outfit = await get_current_outfit(db, "char_a")
        assert final_outfit is not None
        assert final_outfit["free_layers"]["pieces"][0]["name"] == "黑色针织衫"
        assert final_outfit["free_layers"]["removed"] == []
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_prompt_disambiguation_and_legacy_actions_protect_manual_free_outfit(tmp_path: Path) -> None:
    settings, db = await _init_db(tmp_path)
    try:
        hub = _RecordingWSHub()
        await free.set_enabled(db, "char_a", True)
        await free.set_ai_enabled(db, "char_a", False)

        # Put a manual wardrobe item in DB for legacy wear_item test
        item_rec = await create_wardrobe_item(
            db,
            "char_a",
            name="普通连衣裙",
            category="outdoor",
            description="一条普通连衣裙",
            visual_tags="simple dress",
            source="user",
        )
        item_id = item_rec["id"]

        # Apply a manual free outfit
        cur = await get_current_outfit(db, "char_a")
        fp = compute_outfit_fingerprint(cur)
        await free.apply(
            db,
            "char_a",
            free.ApplyDraft(
                version=fp,
                pieces=[
                    free.Piece(
                        slot="top",
                        name="白衬衫",
                        description="宽松白衬衫",
                        visual_tags="white shirt",
                    ),
                    free.Piece(
                        slot="bottom",
                        name="牛仔裤",
                        description="直筒牛仔裤",
                        visual_tags="jeans",
                    ),
                ],
            ),
            local_date="2026-05-01",
        )
        manual_before = await get_current_outfit(db, "char_a")
        assert manual_before is not None
        assert manual_before["free_layers"] is not None

        # 1) ai_enabled=False: prompt omits free_change, legacy wear_item skipped
        llm_wear = _StubChatLLM(
            [
                {
                    "changes": [
                        {
                            "character_id": "char_a",
                            "action": "wear_item",
                            "wardrobe_item_id": item_id,
                            "name": "普通连衣裙",
                        }
                    ],
                    "gift": {"is_clothing_gift": False},
                }
            ]
        )
        await process_chat_outfit_turn(
            db,
            llm_wear,
            settings,
            hub,
            room_key="in_person:home_a",
            room_char_ids=["char_a"],
            trigger_message_id=301,
            user_text="换件裙子",
            reply_items=[{"character_id": "char_a", "character_name": "角色甲", "content": "好呀"}],
            pre_decision={"has_outfit_change": True, "has_text_gift": False, "trace_id": "tr_legacy_wear"},
        )
        sys_off = llm_wear.calls[0]["system_prompt"]
        assert '"free_change"' not in sys_off
        after_wear = await get_current_outfit(db, "char_a")
        assert after_wear is not None
        assert after_wear["free_layers"] == manual_before["free_layers"]
        assert after_wear["wardrobe_item_id"] is None

        # 2) ai_enabled=False: legacy custom_change attempting to replace outfit skipped
        llm_custom = _StubChatLLM(
            [
                {
                    "changes": [
                        {
                            "character_id": "char_a",
                            "action": "custom_change",
                            "name": "蓝色风衣",
                            "description": "外面披了件蓝色风衣",
                            "visual_tags": "blue trench coat",
                        }
                    ],
                    "gift": {"is_clothing_gift": False},
                }
            ]
        )
        await process_chat_outfit_turn(
            db,
            llm_custom,
            settings,
            hub,
            room_key="in_person:home_a",
            room_char_ids=["char_a"],
            trigger_message_id=302,
            user_text="外面冷，披个风衣",
            reply_items=[{"character_id": "char_a", "character_name": "角色甲", "content": "我披上了"}],
            pre_decision={"has_outfit_change": True, "has_text_gift": False, "trace_id": "tr_legacy_custom"},
        )
        after_custom = await get_current_outfit(db, "char_a")
        assert after_custom is not None
        assert after_custom["free_layers"] == manual_before["free_layers"]
        assert after_custom["name"] == manual_before["name"]

        # 3) ai_enabled=False: pure state_note update preserves manual free_layers
        llm_state = _StubChatLLM(
            [
                {
                    "changes": [
                        {
                            "character_id": "char_a",
                            "action": "custom_change",
                            "name": "蓝色风衣",
                            "description": "外面披了件蓝色风衣",
                            "accessories_text": "黑色雨伞",
                            "state_note": "肩头微湿",
                        }
                    ],
                    "gift": {"is_clothing_gift": False},
                }
            ]
        )
        await process_chat_outfit_turn(
            db,
            llm_state,
            settings,
            hub,
            room_key="in_person:home_a",
            room_char_ids=["char_a"],
            trigger_message_id=303,
            user_text="下雨了肩膀打湿了",
            reply_items=[{"character_id": "char_a", "character_name": "角色甲", "content": "嗯，肩膀湿了一点"}],
            pre_decision={"has_outfit_change": True, "has_text_gift": False, "trace_id": "tr_legacy_state"},
        )
        after_state = await get_current_outfit(db, "char_a")
        assert after_state is not None
        assert after_state["free_layers"] == manual_before["free_layers"]
        assert after_state["name"] == manual_before["name"]
        assert after_state["accessories_text"] == manual_before["accessories_text"]
        assert after_state["state_note"] == "肩头微湿"

        # 4) ai_enabled=True: system prompt explicitly routes single-piece edits to free_change
        await free.set_ai_enabled(db, "char_a", True)
        llm_on = _StubChatLLM([{"changes": [], "gift": {"is_clothing_gift": False}}])
        await process_chat_outfit_turn(
            db,
            llm_on,
            settings,
            hub,
            room_key="in_person:home_a",
            room_char_ids=["char_a"],
            trigger_message_id=304,
            user_text="外面冷，披个风衣",
            reply_items=[{"character_id": "char_a", "character_name": "角色甲", "content": "嗯，我披上风衣"}],
            pre_decision={"has_outfit_change": True, "has_text_gift": False, "trace_id": "tr_prompt_on"},
        )
        assert llm_on.calls
        sys_on = llm_on.calls[0]["system_prompt"]
        assert '"action": "free_change"' in sys_on
        assert '不要**改用 `"custom_change"` 覆盖整套搭配' in sys_on
        assert "严禁输出" in sys_on
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_direct_switch_blocked_when_manual_free_outfit_and_ai_dressing_off(tmp_path: Path) -> None:
    """0-LLM `is_plain_switch` fast path must not bypass a disabled AI dressing switch."""
    settings, db = await _init_db(tmp_path)
    try:
        hub = _RecordingWSHub()
        await free.set_enabled(db, "char_a", True)
        item_rec = await create_wardrobe_item(
            db,
            "char_a",
            name="普通连衣裙",
            category="outdoor",
            description="一条普通连衣裙",
            visual_tags="simple dress",
            source="user",
        )
        fp = compute_outfit_fingerprint(await get_current_outfit(db, "char_a"))
        await free.apply(
            db,
            "char_a",
            free.ApplyDraft(
                version=fp,
                pieces=[
                    free.Piece(slot="top", name="白衬衫", description="宽松白衬衫", visual_tags="white shirt"),
                ],
            ),
            local_date="2026-05-01",
        )
        before = await get_current_outfit(db, "char_a")
        assert before is not None and before["free_layers"] is not None

        llm = _StubChatLLM([{"changes": [], "gift": {"is_clothing_gift": False}}])
        await process_chat_outfit_turn(
            db,
            llm,
            settings,
            hub,
            room_key="in_person:home_a",
            room_char_ids=["char_a"],
            trigger_message_id=401,
            user_text="你换上那条普通连衣裙吧",
            reply_items=[{"character_id": "char_a", "character_name": "角色甲", "content": "好呀"}],
            pre_decision={
                "has_outfit_change": True,
                "has_text_gift": False,
                "is_plain_switch": True,
                "matched_item_id": item_rec["id"],
                "matched_confidence": 0.99,
                "trace_id": "tr_direct_blocked",
            },
        )
        # Fast path was skipped, so the text-extraction LLM still ran.
        assert llm.calls, "0-LLM direct switch should have been blocked"
        after = await get_current_outfit(db, "char_a")
        assert after is not None
        assert after["free_layers"] == before["free_layers"]
        assert after["wardrobe_item_id"] is None
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_atomic_writer_refuses_legacy_wear_item_over_manual_free_outfit(tmp_path: Path) -> None:
    """Atomic layer: an old-style whole-outfit `chat_change` cannot clobber free layers while AI dressing is off."""
    _, db = await _init_db(tmp_path)
    try:
        await free.set_enabled(db, "char_a", True)
        await free.set_ai_enabled(db, "char_a", False)
        item_rec = await create_wardrobe_item(
            db,
            "char_a",
            name="普通连衣裙",
            category="outdoor",
            description="一条普通连衣裙",
            visual_tags="simple dress",
            source="user",
        )
        fp = compute_outfit_fingerprint(await get_current_outfit(db, "char_a"))
        await free.apply(
            db,
            "char_a",
            free.ApplyDraft(
                version=fp,
                pieces=[
                    free.Piece(slot="top", name="白衬衫", description="宽松白衬衫", visual_tags="white shirt"),
                ],
            ),
            local_date="2026-05-01",
        )
        before = await get_current_outfit(db, "char_a")
        assert before is not None

        res = await wear_outfit_if_unchanged(
            db,
            "char_a",
            expected_fingerprint=compute_outfit_fingerprint(before),
            forbid_override_if_locked=True,
            wardrobe_item_id=item_rec["id"],
            source="chat_change",
            trigger_message_id=501,
        )
        assert res["status"] == "skipped_ai_disabled"
        assert res["current_outfit"] == before
        assert res["log"] is None

        after = await get_current_outfit(db, "char_a")
        assert after is not None
        assert after["free_layers"] == before["free_layers"]
        assert after["wardrobe_item_id"] is None
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_set_outfit_lock_preserves_concurrent_free_layers(tmp_path: Path) -> None:
    """set_outfit_lock reads the snapshot inside its write transaction, so free layers survive."""
    _, db = await _init_db(tmp_path)
    try:
        await free.set_enabled(db, "char_a", True)
        await free.set_ai_enabled(db, "char_a", True)
        fp = compute_outfit_fingerprint(await get_current_outfit(db, "char_a"))
        await free.apply(
            db,
            "char_a",
            free.ApplyDraft(
                version=fp,
                pieces=[
                    free.Piece(slot="top", name="白衬衫", description="宽松白衬衫", visual_tags="white shirt"),
                    free.Piece(slot="bottom", name="牛仔裤", description="直筒牛仔裤", visual_tags="jeans"),
                ],
            ),
            local_date="2026-05-01",
        )
        before = await get_current_outfit(db, "char_a")
        assert before is not None

        locked = await set_outfit_lock(db, "char_a", True)
        assert locked["locked_by_user"] is True
        after = await get_current_outfit(db, "char_a")
        assert after is not None
        assert after["free_layers"] == before["free_layers"]
        assert after["locked_by_user"] is True

        unlocked = await set_outfit_lock(db, "char_a", False)
        assert unlocked["locked_by_user"] is False
        after_unlock = await get_current_outfit(db, "char_a")
        assert after_unlock is not None
        assert after_unlock["free_layers"] == before["free_layers"]
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_free_dressing_apply_skips_when_world_switched(tmp_path: Path) -> None:
    """A stale expected_world_id must abort the free-dressing write without mutating state."""
    _, db = await _init_db(tmp_path)
    try:
        await free.set_enabled(db, "char_a", True)
        fp = compute_outfit_fingerprint(await get_current_outfit(db, "char_a"))
        with pytest.raises(AppError) as exc:
            await free.apply(
                db,
                "char_a",
                free.ApplyDraft(
                    version=fp,
                    pieces=[
                        free.Piece(slot="top", name="白衬衫", description="宽松白衬衫", visual_tags="white shirt"),
                    ],
                ),
                local_date="2026-05-01",
                expected_world_id="world_that_no_longer_exists",
            )
        assert exc.value.code == "ERR_OUTFIT_CHANGED"
        assert exc.value.status_code == 409

        after = await get_current_outfit(db, "char_a")
        assert after is None or not after.get("free_layers")
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_piece_description_over_300_chars_is_rejected() -> None:
    """`Piece.description` is capped at 300 chars, matching the composer limit."""
    with pytest.raises(ValueError):
        free.Piece(slot="top", name="白衬衫", description="长" * 301, visual_tags="white shirt")
    ok = free.Piece(slot="top", name="白衬衫", description="长" * 300, visual_tags="white shirt")
    assert len(ok.description) == 300


@pytest.mark.asyncio
async def test_fallback_source_with_explicit_ai_guard_preserves_manual_free_layers(tmp_path: Path) -> None:
    """`fallback` + `respect_ai_dressing_guard=True` must refuse to clobber a manual free outfit.

    `fallback` is not in `AI_DRESSING_GUARDED_SOURCES`, so the daily planner passes the
    flag explicitly; without it a fallback-driven auto-wear would silently replace the
    user's hand-composed layers while AI dressing is off.
    """
    _, db = await _init_db(tmp_path)
    try:
        await free.set_enabled(db, "char_a", True)
        await free.set_ai_enabled(db, "char_a", False)
        fp = compute_outfit_fingerprint(await get_current_outfit(db, "char_a"))
        await free.apply(
            db,
            "char_a",
            free.ApplyDraft(
                version=fp,
                pieces=[
                    free.Piece(slot="top", name="白衬衫", description="宽松白衬衫", visual_tags="white shirt"),
                    free.Piece(slot="bottom", name="牛仔裤", description="直筒牛仔裤", visual_tags="jeans"),
                ],
            ),
            local_date="2026-05-02",
        )
        before = await get_current_outfit(db, "char_a")
        assert before is not None
        manual_layers = before["free_layers"]
        assert manual_layers["pieces"]

        res = await wear_outfit_if_unchanged(
            db,
            "char_a",
            expected_fingerprint=compute_outfit_fingerprint(before),
            respect_ai_dressing_guard=True,
            forbid_override_if_locked=True,
            name="焦糖色毛呢外套",
            description="焦糖色毛呢外套配羊绒围巾",
            category="outdoor",
            source="fallback",
            local_date="2026-05-03",
            hour=8,
        )
        assert res["status"] == "skipped_ai_disabled"
        assert res["current_outfit"] == before
        assert res["log"] is None

        after = await get_current_outfit(db, "char_a")
        assert after is not None
        assert after["free_layers"] == manual_layers
        assert after["name"] == before["name"]
        assert after["local_date"] == before["local_date"]

        # Explicitly opting out of the guard is the only way `fallback` may overwrite.
        res_off = await wear_outfit_if_unchanged(
            db,
            "char_a",
            expected_fingerprint=compute_outfit_fingerprint(after),
            respect_ai_dressing_guard=False,
            forbid_override_if_locked=True,
            name="焦糖色毛呢外套",
            description="焦糖色毛呢外套配羊绒围巾",
            category="outdoor",
            source="fallback",
            local_date="2026-05-03",
            hour=8,
        )
        assert res_off["status"] == "applied"
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_get_current_outfit_raw_for_cas_ignores_legacy_config_fallback(tmp_path: Path) -> None:
    """CAS snapshot helper reads ONLY ``character_states.current_outfit_json``.

    When only the legacy `daily_outfit_by_char_date` config holds an outfit, the helper
    returns None — matching the writer's empty fingerprint — so the CAS write succeeds
    instead of being rejected as `skipped_changed`.
    """
    _, db = await _init_db(tmp_path)
    try:
        today = utc_now_iso()[:10]
        await db.set_config("daily_outfit_by_char_date", {"char_a:" + today: "米白毛衣配牛仔裤"})
        async with db.write_transaction() as conn:
            await conn.execute("DELETE FROM character_states WHERE character_id = ?", ("char_a",))

        # The public reader still surfaces the legacy entry...
        assert (await get_current_outfit(db, "char_a")) is not None
        # ...but the CAS snapshot source stays strictly state-based.
        raw = await get_current_outfit_raw_for_cas(db, "char_a")
        assert raw is None
        fp = compute_outfit_fingerprint(raw)
        assert fp != compute_outfit_fingerprint(await get_current_outfit(db, "char_a"))

        res = await wear_outfit_if_unchanged(
            db,
            "char_a",
            expected_fingerprint=fp,
            forbid_override_if_locked=True,
            name="雪白连衣裙",
            description="雪白色连衣裙",
            category="outdoor",
            source="daily_gen",
            local_date=today,
            hour=9,
        )
        assert res["status"] == "applied"
        assert res["current_outfit"]["name"] == "雪白连衣裙"
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_apply_chat_reply_outfit_signal_skips_when_world_switched(tmp_path: Path) -> None:
    """A world switch during reply processing aborts the 0ms signal write."""
    from app.world.map_service import get_active_world_id
    from app.world.wardrobe_neatness import apply_chat_reply_outfit_signal
    from app.world.wardrobe_store import wear_outfit

    _, db = await _init_db(tmp_path)
    try:
        await wear_outfit(
            db,
            "char_a",
            name="米白针织衫",
            description="米白色针织衫配牛仔裤",
            category="outdoor",
            source="manual",
            locked_by_user=False,
        )
        before = await get_current_outfit(db, "char_a")
        assert before is not None

        result = await apply_chat_reply_outfit_signal(
            db,
            "char_a",
            "扣子松了，衣衫不整，我去客厅看看",
            trigger_message_id=901,
            expected_world_id="world_that_no_longer_exists",
        )
        assert result is None

        after = await get_current_outfit(db, "char_a")
        assert after is not None
        assert after["state_note"] == before["state_note"]
        assert after["updated_at"] == before["updated_at"]
        # Sanity: the active world is the builtin one, not the stale expectation above.
        assert await get_active_world_id(db) != "world_that_no_longer_exists"
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_same_garment_annotation_does_not_wipe_free_layers(tmp_path: Path) -> None:
    """Re-wearing the *identical* garment name/description must not bypass the AI guard.

    `daily_gen` names the very same garment (same empty ``wardrobe_item_id``, same
    ``name`` and ``description``) but passes neither ``free_layers`` nor
    ``preserve_free_layers``, so this write would drop the hand-composed
    ``free_layers``. The same-garment annotation exemption must therefore NOT apply:
    with ``ai_dressing=False`` the writer refuses with ``skipped_ai_disabled`` and the
    stored ``free_layers`` survive untouched.

    The same holds when ``free_layers`` IS passed but differs from the stored one —
    neither an empty ``{}`` nor an edited layer set may replace the hand-composed
    layers behind the guard.
    """
    _, db = await _init_db(tmp_path)
    try:
        await free.set_enabled(db, "char_a", True)
        await free.set_ai_enabled(db, "char_a", False)
        fp = compute_outfit_fingerprint(await get_current_outfit(db, "char_a"))
        await free.apply(
            db,
            "char_a",
            free.ApplyDraft(
                version=fp,
                pieces=[
                    free.Piece(slot="top", name="白衬衫", description="宽松白衬衫", visual_tags="white shirt"),
                    free.Piece(slot="bottom", name="牛仔裤", description="直筒牛仔裤", visual_tags="jeans"),
                ],
            ),
            local_date="2026-05-04",
        )
        before = await get_current_outfit(db, "char_a")
        assert before is not None
        manual_layers = before["free_layers"]
        assert manual_layers["pieces"]

        res = await wear_outfit_if_unchanged(
            db,
            "char_a",
            expected_fingerprint=compute_outfit_fingerprint(before),
            respect_ai_dressing_guard=True,
            forbid_override_if_locked=True,
            name=str(before["name"]),
            description=str(before["description"]),
            category="outdoor",
            source="daily_gen",
            local_date="2026-05-05",
            hour=8,
        )
        assert res["status"] == "skipped_ai_disabled"
        assert res["current_outfit"] == before
        assert res["log"] is None

        after = await get_current_outfit(db, "char_a")
        assert after is not None
        assert after["free_layers"] == manual_layers
        assert after["name"] == before["name"]
        assert after["description"] == before["description"]
        assert after["local_date"] == before["local_date"]

        # An explicitly passed *empty* `free_layers` is not equal to the stored one,
        # so it does not keep the same-garment exemption either.
        res_empty = await wear_outfit_if_unchanged(
            db,
            "char_a",
            expected_fingerprint=compute_outfit_fingerprint(after),
            respect_ai_dressing_guard=True,
            forbid_override_if_locked=True,
            free_layers={},
            name=str(after["name"]),
            description=str(after["description"]),
            category="outdoor",
            source="daily_gen",
            local_date="2026-05-06",
            hour=8,
        )
        assert res_empty["status"] == "skipped_ai_disabled"
        assert res_empty["current_outfit"] == after
        assert res_empty["log"] is None

        after_empty = await get_current_outfit(db, "char_a")
        assert after_empty is not None
        assert after_empty["free_layers"] == manual_layers
        assert after_empty["name"] == before["name"]
        assert after_empty["description"] == before["description"]
        assert after_empty["local_date"] == before["local_date"]

        # Explicitly passing a *modified* layer set (top taken off, one piece changed)
        # is likewise refused: it would rewrite the hand-composed layers.
        modified_layers = {
            "pieces": [
                {
                    "slot": "top",
                    "name": "白衬衫",
                    "description": "宽松白衬衫",
                    "visual_tags": "white shirt",
                },
                {
                    "slot": "bottom",
                    "name": "黑西裤",
                    "description": "修身黑西裤",
                    "visual_tags": "black trousers",
                },
            ],
            "removed": ["top"],
        }
        res_modified = await wear_outfit_if_unchanged(
            db,
            "char_a",
            expected_fingerprint=compute_outfit_fingerprint(after_empty),
            respect_ai_dressing_guard=True,
            forbid_override_if_locked=True,
            free_layers=modified_layers,
            name=str(after_empty["name"]),
            description=str(after_empty["description"]),
            category="outdoor",
            source="daily_gen",
            local_date="2026-05-07",
            hour=8,
        )
        assert res_modified["status"] == "skipped_ai_disabled"
        assert res_modified["current_outfit"] == after_empty
        assert res_modified["log"] is None

        after_modified = await get_current_outfit(db, "char_a")
        assert after_modified is not None
        assert after_modified["free_layers"] == manual_layers
        assert after_modified["name"] == before["name"]
        assert after_modified["description"] == before["description"]
        assert after_modified["local_date"] == before["local_date"]
    finally:
        await db.close()
