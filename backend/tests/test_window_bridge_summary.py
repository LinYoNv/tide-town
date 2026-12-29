"""Unit & integration tests for KV-cache-safe stepped sliding-window bridge summaries.

Covers:
- `TimelineService` stepped anchor callback triggers ONLY on real anchor advancement
  (never during pure-append steady state), supports sync/async callbacks, and isolates errors.
- `WindowBridgeSummaryService.compress_evicted_messages`: formats timestamps/channels/senders/
  `[图片]`/`[动图]` tags, truncates input to <= 4500 chars, calls `utility_default`
  (`temperature=0.2`, `max_tokens=450`), merges prior same-world summary, strips `<thought>`
  and raw character IDs, and strictly enforces `<= 360` chars.
- `get_valid_summary`: strict `world_id` isolation and `upto_seq < current_window_first_seq`
  non-overlap enforcement.
- Recall-race fence: discards mid-flight writes on `input_epoch` change, anchor rollback/clear,
  evicted message recall, or character deletion.
- Recall invalidation: `recall_message` (when `recalled_seq <= upto_seq`) and `_clear_window_anchor`
  atomically clear stale bridge summaries while keeping unaffected summaries intact.
- Character deletion API (`DELETE /api/characters/{id}`): cleans up `window_bridge_summary:{id}`
  and `character_window_anchors` without touching sibling characters.
- Toggle/unavailable/timeout guards, per-character lock serialization, and `shutdown()` cleanup.
- System config API (`GET/PUT /api/system/config`): defaults, `SCHEMA_VERSION == 16`,
  `context_bridge_summary_enabled` bool validation, and `context_max_input_tokens` boundary
  validation (`0` or `4000..1_000_000`, rejecting bool/out-of-range without clamping).

Note: External LLM calls are stubbed (`[STUB]`); all SQLite, TimelineService,
WindowBridgeSummaryService, and FastAPI routes execute against real local SQLite DBs.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.api.auth import router as auth_router
from app.api.characters import router as characters_router
from app.api.prompt import router as prompt_router
from app.api.system import PUBLIC_CONFIG_KEYS, router as system_router
from app.auth.service import AuthService
from app.chat.timeline_service import TimelineService
from app.chat.window_summary import (
    BRIDGE_INPUT_MAX_CHARS,
    BRIDGE_INVGEN_KEY_PREFIX,
    BRIDGE_SUMMARY_KEY_PREFIX,
    BRIDGE_SUMMARY_MAX_CHARS,
    WindowBridgeSummary,
    WindowBridgeSummaryService,
    bridge_invgen_config_key,
    bridge_summary_config_key,
    bump_mem_invalidation_gen,
    check_message_world_ownership,
    filter_messages_by_world_provenance,
    get_mem_invalidation_gen,
    invalidate_bridge_summaries_for_world_in_conn,
    invalidate_bridge_summary_in_conn,
    is_ordinary_shared_phone_message,
    load_world_created_at,
    read_bridge_invalidation_gen,
)
from app.config import APP_VERSION, AppError, Settings
from app.db.crypto import SecretManager
from app.db.database import TIMELINE_SEQ_HWM_CONFIG_KEY, Database, utc_now_iso
from app.db.migrations import SCHEMA_VERSION, run_migrations
from app.llm.client import LLMResult
from app.prompt.composer import PromptComposer
from app.runtime import AppContainer

TEST_PASSWORD = "BridgeSummaryTestPassword!2026"


class _StubUtilityLLM:
    """Deterministic stub for `llm_client.complete(purpose='utility_default', ...)`."""

    def __init__(
        self,
        replies: list[str] | None = None,
        *,
        on_call: Any = None,
    ) -> None:
        self._replies = list(replies) if replies is not None else ["林阳和林小雨刚才聊了晚饭安排，约定七点一起去买菜。"]
        self._on_call = on_call
        self.calls: list[dict[str, Any]] = []
        self.in_flight: int = 0
        self.max_in_flight: int = 0

    async def complete(
        self,
        *,
        purpose: str,
        system_prompt: str,
        messages: list[dict[str, Any]],
        manifest: dict[str, Any] | Any,
        character_id: str | None = None,
        params: dict[str, Any] | None = None,
        cancel_event: asyncio.Event | None = None,
        **_kwargs: Any,
    ) -> LLMResult:
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        call_record = {
            "purpose": purpose,
            "system_prompt": system_prompt,
            "messages": messages,
            "manifest": manifest,
            "character_id": character_id,
            "params": dict(params or {}),
        }
        self.calls.append(call_record)
        try:
            if callable(self._on_call):
                res = self._on_call(call_record)
                if asyncio.iscoroutine(res):
                    await res
            idx = min(len(self.calls) - 1, len(self._replies) - 1)
            return LLMResult(
                content=self._replies[idx],
                thought_content="",
                raw_reasoning="",
                trace_id=f"trace_bridge_{len(self.calls)}",
            )
        finally:
            self.in_flight -= 1


async def _init_db(tmp_path: Path) -> tuple[Database, Settings]:
    settings = Settings(
        data_dir=tmp_path / "data",
        admin_password=TEST_PASSWORD,
        cookie_secure=False,
    )
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    await run_migrations(db)

    now = utc_now_iso()
    await db.set_config("system_timezone", "Asia/Shanghai")
    await db.set_config("user_persona", {"name": "林阳", "description": "住在海边小镇的插画师。"})

    async with db.write_transaction() as conn:
        await conn.execute(
            """
            INSERT OR IGNORE INTO characters
              (id, name, aliases_json, short_bio, persona_text, sort_order, enabled, created_at, updated_at)
            VALUES
              ('char_a', '林小雨', '["小雨"]', '温柔细心的室友', '你是林小雨。', 0, 1, ?, ?),
              ('char_beta_02', '苏晚晴', '["晚晴"]', '冷静幽默的咖啡师', '你是苏晚晴。', 1, 1, ?, ?)
            """,
            (now, now, now, now),
        )
        await conn.execute(
            """
            INSERT OR IGNORE INTO character_states
              (character_id, room_id, activity_text, mood_updated_at, updated_at)
            VALUES
              ('char_a', 'home_living', '在客厅看书', ?, ?),
              ('char_beta_02', 'cafe_window', '在咖啡馆冲咖啡', ?, ?)
            """,
            (now, now, now, now),
        )
    return db, settings


async def _seed_alternating_turns(
    timeline: TimelineService,
    *,
    character_id: str,
    count: int,
    start_index: int = 1,
    room_key: str = "phone:dm:char_a",
    channel: str = "phone",
    visible_char_ids: list[str] | None = None,
    content_prefix: str = "日常消息",
) -> list[dict[str, Any]]:
    created: list[dict[str, Any]] = []
    vis = list(visible_char_ids) if visible_char_ids is not None else [character_id]
    for i in range(start_index, start_index + count):
        is_user = (i % 2) == 1
        msg = await timeline.append_message(
            channel=channel,
            room_key=room_key,
            sender_type="user" if is_user else "character",
            sender_id="user" if is_user else character_id,
            visible_char_ids=vis,
            content=f"{content_prefix}_{i:03d}",
        )
        created.append(msg)
    return created


async def _set_anchor(db: Database, character_id: str, anchor_seq: int) -> None:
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


async def _seed_bridge_summary(
    db: Database,
    *,
    character_id: str,
    summary: str,
    upto_seq: int,
    anchor_seq: int,
    world_id: str = "tide_town",
    input_epoch: int = 0,
    max_group_seq: int = 0,
    revision: int = 1,
    invalidation_gen: int = 0,
    world_created_at: str = "",
) -> WindowBridgeSummary:
    record = WindowBridgeSummary(
        character_id=character_id,
        summary=summary,
        upto_seq=upto_seq,
        anchor_seq=anchor_seq,
        world_id=world_id,
        input_epoch=input_epoch,
        updated_at=utc_now_iso(),
        max_group_seq=max_group_seq,
        revision=revision,
        invalidation_gen=invalidation_gen,
        world_created_at=world_created_at,
    )
    await db.set_config(bridge_summary_config_key(character_id), record.to_dict())
    return record


# ===========================================================================
# 1. TimelineService stepped anchor callback: fires ONLY on step, never steady state
# ===========================================================================


@pytest.mark.asyncio
async def test_timeline_step_callback_fires_only_on_actual_anchor_step_not_steady_state(
    tmp_path: Path,
) -> None:
    db, settings = await _init_db(tmp_path)
    try:
        timeline = TimelineService(db, settings)
        events: list[tuple[str, list[dict[str, Any]], int]] = []
        timeline.set_window_step_callback(lambda cid, evicted, anchor: events.append((cid, evicted, anchor)))

        # Seed 48 messages (initial anchor lock, zero evicted) -> must NOT trigger callback.
        await _seed_alternating_turns(timeline, character_id="char_a", count=48, start_index=1)
        hist_48 = await timeline.get_visible_history_for_character("char_a")
        assert len(hist_48) == 48
        assert events == []

        # Steady-state pure-append growth up to hard_max=64 -> must NEVER trigger callback.
        next_idx = 49
        for target_total in (52, 58, 64):
            add_n = target_total - (next_idx - 1)
            await _seed_alternating_turns(timeline, character_id="char_a", count=add_n, start_index=next_idx)
            next_idx += add_n
            hist = await timeline.get_visible_history_for_character("char_a")
            assert len(hist) == target_total
            assert events == [], f"Steady-state growth to {target_total} must not fire step callback"

        # Message #65 exceeds hard_max (64) -> triggers exactly ONE step forward!
        await _seed_alternating_turns(timeline, character_id="char_a", count=1, start_index=65)
        hist_65 = await timeline.get_visible_history_for_character("char_a")
        assert len(events) == 1
        step_cid, evicted, new_anchor = events[0]
        assert step_cid == "char_a"
        assert new_anchor == hist_65[0]["seq"]
        assert len(evicted) >= 18
        assert all(int(m["seq"]) < new_anchor for m in evicted)
        assert int(evicted[-1]["seq"]) < int(hist_65[0]["seq"])

        # Subsequent steady-state growth after step -> still no additional callback.
        await _seed_alternating_turns(timeline, character_id="char_a", count=10, start_index=66)
        hist_75 = await timeline.get_visible_history_for_character("char_a")
        assert hist_75[0]["seq"] == new_anchor
        assert len(events) == 1

        # Async callback executes fire-and-forget without blocking; failing callback never breaks read.
        async_seen: list[tuple[str, int, int]] = []
        async_done = asyncio.Event()

        async def _async_step_cb(cid: str, ev: list[dict[str, Any]], anchor: int) -> None:
            async_seen.append((cid, len(ev), anchor))
            async_done.set()

        timeline.set_window_step_callback(_async_step_cb)
        await _seed_alternating_turns(timeline, character_id="char_a", count=15, start_index=76)
        hist_90 = await timeline.get_visible_history_for_character("char_a")
        await asyncio.wait_for(async_done.wait(), timeout=2.0)
        assert len(async_seen) == 1
        assert async_seen[0][0] == "char_a"
        assert async_seen[0][2] == hist_90[0]["seq"]

        def _exploding_cb(_cid: str, _ev: list[dict[str, Any]], _anchor: int) -> None:
            raise RuntimeError("boom in callback")

        timeline.set_window_step_callback(_exploding_cb)
        await _seed_alternating_turns(timeline, character_id="char_a", count=25, start_index=91)
        hist_115 = await timeline.get_visible_history_for_character("char_a")
        assert len(hist_115) >= 40
    finally:
        await db.close()


# ===========================================================================
# 2. Compression, media labels, <=4500 input cap, merging, and <=360 char cap
# ===========================================================================


@pytest.mark.asyncio
async def test_compress_and_merge_prior_summary_clamps_to_max_chars_and_formats_media(
    tmp_path: Path,
) -> None:
    db, settings = await _init_db(tmp_path)
    try:
        oversized_reply = (
            "<thought>内部思考不能泄露</thought>\n"
            "摘要：" + ("林阳和林小雨以及char_beta_02在海边咖啡馆讨论了周末野餐计划，情绪轻松愉快，约定周六上午九点集合并带上手冲壶与抹茶蛋糕。" * 10)
        )
        llm = _StubUtilityLLM(
            replies=[
                "林阳和林小雨聊了海边散步计划，发送了猫猫动图和风景照，约定明天傍晚一起看日落。",
                oversized_reply,
            ]
        )
        timeline = TimelineService(db, settings)
        svc = WindowBridgeSummaryService(db, llm_client=llm)

        # Build evicted batch 1 as real DB messages containing image, gif, peer message, and > 5000 chars total text.
        m1 = await timeline.append_message(
            channel="phone",
            room_key="phone:group",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a", "char_beta_02"],
            content="很长的背景故事：" + ("海水拍打堤岸。" * 700),
        )
        m2 = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="看这张夕阳",
            attachments=[
                {"id": "img_1", "mime": "image/png", "filename": "sunset.png"},
                {"id": "img_2", "mime": "image/gif", "filename": "cat.gif"},
            ],
        )
        m3 = await timeline.append_message(
            channel="phone",
            room_key="phone:group",
            sender_type="character",
            sender_id="char_beta_02",
            visible_char_ids=["char_a", "char_beta_02"],
            content="明天我也来喝咖啡",
        )
        # Cross-character private message MUST be filtered out before LLM prompt!
        m4 = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_beta_02",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_beta_02"],
            content="绝密信息_char_a不可见",
        )
        evicted_1: list[dict[str, Any]] = [m1, m2, m3, m4]
        await _set_anchor(db, "char_a", 10)

        res1 = await svc.compress_evicted_messages(
            character_id="char_a",
            character_name="林小雨",
            evicted_messages=evicted_1,
            new_anchor_seq=10,
            active_world_id="tide_town",
            user_name="林阳",
        )
        assert res1 is not None
        assert res1.character_id == "char_a"
        assert res1.upto_seq == m3["seq"]
        assert res1.max_group_seq == m3["seq"]
        assert res1.revision == 1
        assert res1.anchor_seq == 10
        assert res1.world_id == "tide_town"
        assert len(res1.summary) <= BRIDGE_SUMMARY_MAX_CHARS

        assert len(llm.calls) == 1
        call1 = llm.calls[0]
        assert call1["purpose"] == "utility_default"
        assert call1["params"]["temperature"] == 0.2
        assert call1["params"]["max_tokens"] == 450
        prompt1 = call1["messages"][0]["content"]
        assert len(prompt1) <= BRIDGE_INPUT_MAX_CHARS
        assert "[图片]" in prompt1
        assert "[动图]" in prompt1
        assert "苏晚晴" in prompt1
        assert "绝密信息_char_a不可见" not in prompt1

        # Step 2: advance anchor to 25 and compress newer messages -> merges prior summary & clamps <= 360.
        m10 = await timeline.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="那周六上午九点我们一起去野餐吧。",
        )
        m11 = await timeline.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="好呀，我带抹茶蛋糕！",
        )
        evicted_2 = [
            {**m10, "room_name": "客厅"},
            {**m11, "room_name": "客厅"},
        ]
        await _set_anchor(db, "char_a", 25)
        res2 = await svc.compress_evicted_messages(
            character_id="char_a",
            character_name="林小雨",
            evicted_messages=evicted_2,
            new_anchor_seq=25,
            active_world_id="tide_town",
            user_name="林阳",
        )
        assert res2 is not None
        assert res2.upto_seq == m11["seq"]
        assert res2.max_group_seq == m3["seq"]
        assert res2.revision == 2
        assert res2.anchor_seq == 25
        assert len(res2.summary) <= BRIDGE_SUMMARY_MAX_CHARS
        assert "<thought>" not in res2.summary
        assert "内部思考不能泄露" not in res2.summary
        assert "char_beta_02" not in res2.summary
        assert "苏晚晴" in res2.summary
        assert not res2.summary.startswith("摘要：")

        # Verify prior summary was passed into step 2 prompt for continuous compression.
        assert len(llm.calls) == 2
        prompt2 = llm.calls[1]["messages"][0]["content"]
        assert "此前的前情交接摘要" in prompt2
        assert "明天傍晚一起看日落" in prompt2
    finally:
        await db.close()


# ===========================================================================
# 3. Cross-world isolation & non-overlap (`upto_seq < current_window_first_seq`)
# ===========================================================================


@pytest.mark.asyncio
async def test_get_valid_summary_enforces_world_isolation_and_non_overlap(tmp_path: Path) -> None:
    db, _settings = await _init_db(tmp_path)
    try:
        llm = _StubUtilityLLM(replies=["新世界刚刚开场，两人初次在星际车站碰面。"])
        svc = WindowBridgeSummaryService(db, llm_client=llm)

        await _seed_bridge_summary(
            db,
            character_id="char_a",
            summary="潮汐小镇的旧前情摘要：约定去海边吃冰。",
            upto_seq=20,
            anchor_seq=21,
            world_id="tide_town",
        )

        # Valid same-world + strictly before current window first seq
        valid = await svc.get_valid_summary(
            "char_a",
            active_world_id="tide_town",
            current_window_first_seq=21,
        )
        assert valid is not None
        assert valid.upto_seq == 20
        assert valid.world_id == "tide_town"

        # Valid when current_window_first_seq is None
        valid_none_seq = await svc.get_valid_summary(
            "char_a",
            active_world_id="tide_town",
            current_window_first_seq=None,
        )
        assert valid_none_seq is not None

        # Rejected when world_id differs
        cross_world = await svc.get_valid_summary(
            "char_a",
            active_world_id="world_cyber",
            current_window_first_seq=21,
        )
        assert cross_world is None

        # Rejected when upto_seq == current_window_first_seq or upto_seq > current_window_first_seq
        assert (
            await svc.get_valid_summary(
                "char_a",
                active_world_id="tide_town",
                current_window_first_seq=20,
            )
            is None
        )
        assert (
            await svc.get_valid_summary(
                "char_a",
                active_world_id="tide_town",
                current_window_first_seq=12,
            )
            is None
        )

        # Rejected for another character
        assert (
            await svc.get_valid_summary(
                "char_beta_02",
                active_world_id="tide_town",
                current_window_first_seq=21,
            )
            is None
        )

        # Compressing in a different world MUST NOT leak/merge the tide_town prior summary
        now = utc_now_iso()
        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT OR IGNORE INTO worlds (id, name, badge_char, subtitle, genre_style, theme_key, created_at, updated_at)
                VALUES ('world_cyber', '霓虹城', '霓', '赛博都市', 'scifi', 'cyber_neon', ?, ?)
                """,
                (now, now),
            )
            await conn.execute(
                """
                INSERT OR IGNORE INTO town_places (id, world_id, name, description, category, created_at)
                VALUES ('cyber_hub', 'world_cyber', '星际枢纽', '换乘大厅', 'transit', ?)
                """,
                (now,),
            )
            await conn.execute(
                """
                INSERT OR IGNORE INTO rooms (id, place_id, name, description, created_at)
                VALUES ('station', 'cyber_hub', '星际车站', '月台', ?)
                """,
                (now,),
            )
        await db.set_config("active_world_id", "world_cyber")
        timeline = TimelineService(db, _settings)
        m_station = await timeline.append_message(
            channel="in_person",
            room_key="room:station",
            room_id="station",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="欢迎来到星际车站",
        )
        await _set_anchor(db, "char_a", m_station["seq"] + 10)
        res_other = await svc.compress_evicted_messages(
            character_id="char_a",
            character_name="林小雨",
            evicted_messages=[m_station],
            new_anchor_seq=m_station["seq"] + 10,
            active_world_id="world_cyber",
            user_name="林阳",
        )
        assert res_other is not None
        assert res_other.world_id == "world_cyber"
        assert "海边吃冰" not in llm.calls[0]["messages"][0]["content"]
    finally:
        await db.close()


# ===========================================================================
# 4. Recall-race fence: epoch mismatch, anchor rollback, character deletion
# ===========================================================================


@pytest.mark.asyncio
async def test_recall_race_fence_discards_write_on_epoch_anchor_and_delete(tmp_path: Path) -> None:
    db, settings = await _init_db(tmp_path)
    try:
        timeline = TimelineService(db, settings)
        seeded = await _seed_alternating_turns(timeline, character_id="char_a", count=4, start_index=1)
        await _set_anchor(db, "char_a", 10)

        # Case A: input_epoch bumps mid-LLM due to concurrent recall -> MUST discard write!
        async def _bump_epoch_mid_call(_call: dict[str, Any]) -> None:
            await timeline.recall_message(seeded[0]["id"], recall_pair=False)

        llm_a = _StubUtilityLLM(replies=["不该被落盘的撤回竞态摘要"], on_call=_bump_epoch_mid_call)
        svc_a = WindowBridgeSummaryService(db, llm_client=llm_a)
        res_a = await svc_a.compress_evicted_messages(
            character_id="char_a",
            character_name="林小雨",
            evicted_messages=seeded,
            new_anchor_seq=10,
            active_world_id="tide_town",
            user_name="林阳",
        )
        assert res_a is None
        assert await db.get_config(bridge_summary_config_key("char_a")) is None

        # Case B: window anchor rolled back (< new_anchor_seq) mid-LLM -> MUST discard write!
        seeded_b = await _seed_alternating_turns(timeline, character_id="char_a", count=2, start_index=5)
        await _set_anchor(db, "char_a", 20)

        async def _rollback_anchor_mid_call(_call: dict[str, Any]) -> None:
            await _set_anchor(db, "char_a", 12)

        llm_b = _StubUtilityLLM(replies=["锚点回滚后不该落盘"], on_call=_rollback_anchor_mid_call)
        svc_b = WindowBridgeSummaryService(db, llm_client=llm_b)
        res_b = await svc_b.compress_evicted_messages(
            character_id="char_a",
            character_name="林小雨",
            evicted_messages=seeded_b,
            new_anchor_seq=20,
            active_world_id="tide_town",
            user_name="林阳",
        )
        assert res_b is None
        assert await db.get_config(bridge_summary_config_key("char_a")) is None

        # Case C: character deleted mid-LLM -> MUST discard write!
        m_char_b = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_beta_02",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_beta_02"],
            content="测试删角色竞态",
        )
        await _set_anchor(db, "char_beta_02", m_char_b["seq"] + 10)

        async def _delete_char_mid_call(_call: dict[str, Any]) -> None:
            await db.execute_write("DELETE FROM characters WHERE id = 'char_beta_02'")

        llm_c = _StubUtilityLLM(replies=["角色删除后不该落盘"], on_call=_delete_char_mid_call)
        svc_c = WindowBridgeSummaryService(db, llm_client=llm_c)
        res_c = await svc_c.compress_evicted_messages(
            character_id="char_beta_02",
            character_name="苏晚晴",
            evicted_messages=[m_char_b],
            new_anchor_seq=m_char_b["seq"] + 10,
            active_world_id="tide_town",
            user_name="林阳",
        )
        assert res_c is None
        assert len(llm_c.calls) == 1
        assert await db.get_config(bridge_summary_config_key("char_beta_02")) is None
    finally:
        await db.close()


# ===========================================================================
# 5. Recall invalidation & `_clear_window_anchor` prevent ghost resurrection
# ===========================================================================


@pytest.mark.asyncio
async def test_recall_message_and_clear_anchor_invalidate_stale_bridge_summary(tmp_path: Path) -> None:
    db, settings = await _init_db(tmp_path)
    try:
        timeline = TimelineService(db, settings)
        svc = WindowBridgeSummaryService(db, llm_client=None)
        callback_log: list[tuple[str, int | None]] = []

        async def _on_recall(character_id: str, *, recalled_min_seq: int | None = None) -> None:
            callback_log.append((character_id, recalled_min_seq))
            await svc.invalidate_if_recalled(character_id, recalled_min_seq=recalled_min_seq)

        timeline.set_recall_invalidation_callback(_on_recall)

        # Create 6 messages for char_a (seq 1..6)
        msgs = await _seed_alternating_turns(timeline, character_id="char_a", count=6, start_index=1)

        # Bridge summary for char_a covers upto_seq=3 (anchor=4); char_beta_02 also has a summary.
        await _seed_bridge_summary(
            db,
            character_id="char_a",
            summary="包含 seq 1..3 的前情交接摘要",
            upto_seq=msgs[2]["seq"],
            anchor_seq=msgs[3]["seq"],
            world_id="tide_town",
        )
        await _seed_bridge_summary(
            db,
            character_id="char_beta_02",
            summary="苏晚晴自己的独立前情交接摘要",
            upto_seq=10,
            anchor_seq=11,
            world_id="tide_town",
        )

        # Recalling seq 5 (> upto_seq=3) keeps char_a's non-overlapping bridge summary intact.
        await timeline.recall_message(msgs[4]["id"], recall_pair=False)
        still_valid = await svc.get_valid_summary(
            "char_a",
            active_world_id="tide_town",
            current_window_first_seq=msgs[3]["seq"],
        )
        assert still_valid is not None
        assert ("char_a", msgs[4]["seq"]) in callback_log

        # Recalling seq 2 (<= upto_seq=3) MUST atomically delete char_a's bridge summary!
        await timeline.recall_message(msgs[1]["id"], recall_pair=False)
        assert await db.get_config(bridge_summary_config_key("char_a")) is None
        assert (
            await svc.get_valid_summary(
                "char_a",
                active_world_id="tide_town",
                current_window_first_seq=msgs[3]["seq"],
            )
            is None
        )
        # Sibling character's summary must remain untouched.
        char_b_valid = await svc.get_valid_summary(
            "char_beta_02",
            active_world_id="tide_town",
            current_window_first_seq=11,
        )
        assert char_b_valid is not None

        # Clearing char_beta_02's window anchor MUST unconditionally invalidate its bridge summary.
        await _set_anchor(db, "char_beta_02", 11)
        await timeline._clear_window_anchor("char_beta_02")
        assert await db.get_config(bridge_summary_config_key("char_beta_02")) is None
        assert ("char_beta_02", None) in callback_log
    finally:
        await db.close()


# ===========================================================================
# 6. DELETE /api/characters/{char_id} cleans bridge summary & anchor
# ===========================================================================


@pytest.mark.asyncio
async def test_delete_character_cleans_bridge_summary_and_window_anchor_via_api(tmp_path: Path) -> None:
    db, settings = await _init_db(tmp_path)
    secrets = SecretManager(settings.secret_path)
    auth_service = AuthService(db, settings)
    bridge_svc = WindowBridgeSummaryService(db, llm_client=None)
    container = AppContainer(settings=settings, db=db, secrets=secrets, auth_service=auth_service)
    container.window_bridge_summary_service = bridge_svc

    app = FastAPI(version=APP_VERSION)
    app.state.container = container

    @app.exception_handler(AppError)
    async def handle_app_error(_request: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content=exc.to_dict())

    app.include_router(auth_router)
    app.include_router(characters_router)

    try:
        await _seed_bridge_summary(
            db,
            character_id="char_a",
            summary="将被角色删除清理的摘要",
            upto_seq=12,
            anchor_seq=13,
            world_id="tide_town",
        )
        await _seed_bridge_summary(
            db,
            character_id="char_beta_02",
            summary="不应被误删的同伴摘要",
            upto_seq=12,
            anchor_seq=13,
            world_id="tide_town",
        )
        await db.set_config(bridge_invgen_config_key("char_a"), 3)
        await db.set_config(bridge_invgen_config_key("char_beta_02"), 5)
        await _set_anchor(db, "char_a", 13)
        await _set_anchor(db, "char_beta_02", 13)

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver", trust_env=False) as client:
            login_resp = await client.post(
                "/api/auth/login",
                json={"password": TEST_PASSWORD, "issue_token": True},
            )
            assert login_resp.status_code == 200
            headers = {"Authorization": f"Bearer {login_resp.json()['token']}"}

            del_resp = await client.delete("/api/characters/char_a", headers=headers)
            assert del_resp.status_code == 200
            assert del_resp.json() == {"deleted": True, "id": "char_a"}

        assert await db.get_config(bridge_summary_config_key("char_a")) is None
        assert await db.get_config(bridge_invgen_config_key("char_a")) is None
        anchor_a = await db.fetchone(
            "SELECT anchor_seq FROM character_window_anchors WHERE character_id = 'char_a'"
        )
        assert anchor_a is None

        # Sibling character's summary, invgen, and anchor remain intact.
        assert await db.get_config(bridge_summary_config_key("char_beta_02")) is not None
        assert await db.get_config(bridge_invgen_config_key("char_beta_02")) == 5
        anchor_b = await db.fetchone(
            "SELECT anchor_seq FROM character_window_anchors WHERE character_id = 'char_beta_02'"
        )
        assert anchor_b is not None and int(anchor_b["anchor_seq"]) == 13
    finally:
        await db.close()


# ===========================================================================
# 7. Disabled switch, missing LLM, empty slice, and timeout fail-safe
# ===========================================================================


@pytest.mark.asyncio
async def test_disabled_toggle_missing_llm_and_timeout_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db, settings = await _init_db(tmp_path)
    try:
        timeline = TimelineService(db, settings)
        llm = _StubUtilityLLM(replies=["不应被调用"])
        svc = WindowBridgeSummaryService(db, llm_client=llm)
        m_sample = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="测试开关关闭",
        )
        await _set_anchor(db, "char_a", m_sample["seq"] + 10)
        sample_evicted = [m_sample]

        # Seed an existing summary, then disable context_bridge_summary_enabled -> neither reads nor calls LLM.
        await _seed_bridge_summary(
            db,
            character_id="char_a",
            summary="已有摘要",
            upto_seq=max(1, m_sample["seq"] - 1) if m_sample["seq"] > 1 else 1,
            anchor_seq=m_sample["seq"] + 10,
            world_id="tide_town",
        )
        await db.set_config("context_bridge_summary_enabled", False)

        assert (
            await svc.get_valid_summary(
                "char_a",
                active_world_id="tide_town",
                current_window_first_seq=m_sample["seq"] + 10,
            )
            is None
        )
        assert (
            await svc.compress_evicted_messages(
                character_id="char_a",
                character_name="林小雨",
                evicted_messages=sample_evicted,
                new_anchor_seq=m_sample["seq"] + 10,
                active_world_id="tide_town",
            )
            is None
        )
        assert llm.calls == []

        # Re-enable: missing LLM client or empty evicted list returns None safely.
        await db.set_config("context_bridge_summary_enabled", True)
        svc_no_llm = WindowBridgeSummaryService(db, llm_client=None)
        assert (
            await svc_no_llm.compress_evicted_messages(
                character_id="char_a",
                character_name="林小雨",
                evicted_messages=sample_evicted,
                new_anchor_seq=m_sample["seq"] + 10,
                active_world_id="tide_town",
            )
            is None
        )
        assert (
            svc_no_llm.schedule_step_compression(
                character_id="char_a",
                character_name="林小雨",
                evicted_messages=sample_evicted,
                new_anchor_seq=m_sample["seq"] + 10,
                active_world_id="tide_town",
            )
            is None
        )
        assert (
            await svc.compress_evicted_messages(
                character_id="char_a",
                character_name="林小雨",
                evicted_messages=[],
                new_anchor_seq=m_sample["seq"] + 10,
                active_world_id="tide_town",
            )
            is None
        )
        assert llm.calls == []

        # LLM timeout degrades gracefully to None without crashing.
        import app.chat.window_summary as ws_mod

        monkeypatch.setattr(ws_mod, "BRIDGE_LLM_TIMEOUT_S", 0.05)

        async def _slow_call(_call: dict[str, Any]) -> None:
            await asyncio.sleep(0.5)

        slow_llm = _StubUtilityLLM(replies=["超时结果"], on_call=_slow_call)
        slow_svc = WindowBridgeSummaryService(db, llm_client=slow_llm)
        m_timeout = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="测试超时降级",
        )
        await _set_anchor(db, "char_a", m_timeout["seq"] + 10)
        timed_out = await slow_svc.compress_evicted_messages(
            character_id="char_a",
            character_name="林小雨",
            evicted_messages=[m_timeout],
            new_anchor_seq=m_timeout["seq"] + 10,
            active_world_id="tide_town",
        )
        assert timed_out is None
        assert len(slow_llm.calls) == 1
    finally:
        await db.close()


# ===========================================================================
# 8. Per-character serialization lock & clean shutdown task cancellation
# ===========================================================================


@pytest.mark.asyncio
async def test_per_character_lock_serializes_steps_and_shutdown_cancels_tasks(tmp_path: Path) -> None:
    db, settings = await _init_db(tmp_path)
    try:
        timeline = TimelineService(db, settings)
        m_step1 = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="走去买橘子",
        )
        m_step2 = await timeline.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="回来泡壶乌龙茶",
        )
        m_hang = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="测试关闭取消",
        )

        step1_entered = asyncio.Event()
        release_step1 = asyncio.Event()

        async def _controlled_call(call: dict[str, Any]) -> None:
            if call["manifest"]["upto_seq"] == m_step1["seq"]:
                step1_entered.set()
                await release_step1.wait()

        llm = _StubUtilityLLM(
            replies=[
                "第一段交接：林阳和林小雨商量好去买橘子。",
                "融合交接：买完橘子后两人回到客厅泡茶聊天。",
            ],
            on_call=_controlled_call,
        )
        svc = WindowBridgeSummaryService(db, llm_client=llm)
        await _set_anchor(db, "char_a", m_step2["seq"] + 10)

        t1 = svc.schedule_step_compression(
            character_id="char_a",
            character_name="林小雨",
            evicted_messages=[m_step1],
            new_anchor_seq=m_step1["seq"] + 1,
            active_world_id="tide_town",
            user_name="林阳",
        )
        assert t1 is not None
        await asyncio.wait_for(step1_entered.wait(), timeout=2.0)

        t2 = svc.schedule_step_compression(
            character_id="char_a",
            character_name="林小雨",
            evicted_messages=[m_step2],
            new_anchor_seq=m_step2["seq"] + 10,
            active_world_id="tide_town",
            user_name="林阳",
        )
        assert t2 is not None
        # Give t2 a tick to hit the per-character lock while t1 still runs.
        await asyncio.sleep(0.02)
        assert llm.max_in_flight == 1

        release_step1.set()
        r1, r2 = await asyncio.gather(t1, t2)
        assert llm.max_in_flight == 1
        assert r1 is not None and r1.upto_seq == m_step1["seq"]
        assert r2 is not None and r2.upto_seq == m_step2["seq"]
        assert "商量好去买橘子" in llm.calls[1]["messages"][0]["content"]

        # Verify shutdown cancels active background tasks cleanly.
        hang_started = asyncio.Event()

        async def _hang_forever(_call: dict[str, Any]) -> None:
            hang_started.set()
            await asyncio.sleep(30.0)

        hang_svc = WindowBridgeSummaryService(db, llm_client=_StubUtilityLLM(on_call=_hang_forever))
        await _set_anchor(db, "char_a", m_hang["seq"] + 10)
        hang_task = hang_svc.schedule_step_compression(
            character_id="char_a",
            character_name="林小雨",
            evicted_messages=[m_hang],
            new_anchor_seq=m_hang["seq"] + 10,
            active_world_id="tide_town",
            user_name="林阳",
        )
        assert hang_task is not None
        await asyncio.wait_for(hang_started.wait(), timeout=2.0)
        await hang_svc.shutdown()
        assert hang_task.cancelled() or hang_task.done()
        assert len(hang_svc._active_tasks) == 0
    finally:
        await db.close()


# ===========================================================================
# 9. System Config API: defaults, SCHEMA_VERSION==16, boundary validation
# ===========================================================================


@pytest.mark.asyncio
async def test_system_config_api_bridge_summary_and_max_input_tokens_validation(tmp_path: Path) -> None:
    assert SCHEMA_VERSION == 16
    assert "context_bridge_summary_enabled" in PUBLIC_CONFIG_KEYS
    assert "context_max_input_tokens" in PUBLIC_CONFIG_KEYS

    db, settings = await _init_db(tmp_path)
    secrets = SecretManager(settings.secret_path)
    auth_service = AuthService(db, settings)
    container = AppContainer(settings=settings, db=db, secrets=secrets, auth_service=auth_service)

    app = FastAPI(version=APP_VERSION)
    app.state.container = container

    @app.exception_handler(AppError)
    async def handle_app_error(_request: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content=exc.to_dict())

    app.include_router(auth_router)
    app.include_router(system_router)

    try:
        # Store private bridge summary & invgen and verify neither leaks into GET /api/system/config.
        await _seed_bridge_summary(
            db,
            character_id="char_a",
            summary="私有交接摘要",
            upto_seq=5,
            anchor_seq=6,
            world_id="tide_town",
        )
        await db.set_config(bridge_invgen_config_key("char_a"), 2)

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver", trust_env=False) as client:
            login_resp = await client.post(
                "/api/auth/login",
                json={"password": TEST_PASSWORD, "issue_token": True},
            )
            assert login_resp.status_code == 200
            headers = {"Authorization": f"Bearer {login_resp.json()['token']}"}

            # 1. Defaults & zero leakage of private bridge summary / invgen keys
            cfg0 = (await client.get("/api/system/config", headers=headers)).json()
            assert cfg0["context_bridge_summary_enabled"] is True
            assert cfg0["context_max_input_tokens"] == 32000
            assert not any(k.startswith(BRIDGE_SUMMARY_KEY_PREFIX) for k in cfg0.keys())
            assert not any(k.startswith(BRIDGE_INVGEN_KEY_PREFIX) for k in cfg0.keys())

            # 2. Valid boundary values for context_max_input_tokens: 0, 4000, 32000, 1_000_000
            for valid_tokens in (0, 4000, 32000, 1_000_000):
                r = await client.put(
                    "/api/system/config",
                    headers=headers,
                    json={"context_max_input_tokens": valid_tokens},
                )
                assert r.status_code == 200, f"Expected 200 for {valid_tokens}, got {r.text}"
                assert r.json()["context_max_input_tokens"] == valid_tokens

            # 3. Invalid values rejected with 400 ERR_INVALID_CONFIG without clamping
            await client.put("/api/system/config", headers=headers, json={"context_max_input_tokens": 32000})
            for bad_tokens in (-1, 1, 3999, 1_000_001, True, False, "32000", 32000.5, None):
                r = await client.put(
                    "/api/system/config",
                    headers=headers,
                    json={"context_max_input_tokens": bad_tokens},
                )
                assert r.status_code == 400, f"Expected 400 for bad value {bad_tokens!r}, got {r.status_code}"
                body = r.json()
                assert body["error"]["code"] == "ERR_INVALID_CONFIG"
                assert "context_max_input_tokens" in body["error"]["message"]

            cfg_after_bad = (await client.get("/api/system/config", headers=headers)).json()
            assert cfg_after_bad["context_max_input_tokens"] == 32000

            # 4. context_bridge_summary_enabled strict bool validation
            for valid_flag in (False, True):
                r = await client.put(
                    "/api/system/config",
                    headers=headers,
                    json={"context_bridge_summary_enabled": valid_flag},
                )
                assert r.status_code == 200
                assert r.json()["context_bridge_summary_enabled"] is valid_flag

            for bad_flag in (1, 0, "true", None):
                r = await client.put(
                    "/api/system/config",
                    headers=headers,
                    json={"context_bridge_summary_enabled": bad_flag},
                )
                assert r.status_code == 400
                assert r.json()["error"]["code"] == "ERR_INVALID_CONFIG"

            # 5. Private bridge summary & invgen keys cannot be written via public config API
            r_priv = await client.put(
                "/api/system/config",
                headers=headers,
                json={bridge_summary_config_key("char_a"): {"summary": "hacked"}},
            )
            assert r_priv.status_code == 400
            assert r_priv.json()["error"]["code"] == "ERR_INVALID_CONFIG"

            r_inv = await client.put(
                "/api/system/config",
                headers=headers,
                json={bridge_invgen_config_key("char_a"): 999},
            )
            assert r_inv.status_code == 400
            assert r_inv.json()["error"]["code"] == "ERR_INVALID_CONFIG"
    finally:
        await db.close()


# ===========================================================================
# 10. Codex R1 P1-01: Unread sleeping phone:group messages never leak via bridge summary
# ===========================================================================


@pytest.mark.asyncio
async def test_p1_01_sleeping_group_unread_messages_blocked_in_dm_and_in_person_bridge_summary(
    tmp_path: Path,
) -> None:
    db, settings = await _init_db(tmp_path)
    try:
        timeline = TimelineService(db, settings)
        llm = _StubUtilityLLM(
            replies=[
                "群聊里林阳提到明天早上一起去码头。",
                "融合摘要：群聊约定去码头，私聊里又确认了带伞。",
                "纯私聊摘要：两人仅在私聊讨论了晚餐菜单。",
            ]
        )
        svc = WindowBridgeSummaryService(db, llm_client=llm)

        # 1. Evicted slice with phone:group message (seq=2) + DM message (seq=3) persists max_group_seq=2.
        m_dm1 = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="先发一条私聊",
        )
        m_grp = await timeline.append_message(
            channel="phone",
            room_key="phone:group",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a", "char_beta_02"],
            content="沉睡群聊秘密：明早七点码头集合",
        )
        m_dm2 = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="私聊补充一句",
        )
        await _set_anchor(db, "char_a", 10)
        res1 = await svc.compress_evicted_messages(
            character_id="char_a",
            character_name="林小雨",
            evicted_messages=[m_dm1, m_grp, m_dm2],
            new_anchor_seq=10,
            active_world_id="tide_town",
            user_name="林阳",
        )
        assert res1 is not None
        assert res1.max_group_seq == m_grp["seq"]

        # 2. Subsequent pure-DM merge preserves max_group_seq monotonically.
        m_dm3 = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="记得带伞",
        )
        await _set_anchor(db, "char_a", 15)
        res2 = await svc.compress_evicted_messages(
            character_id="char_a",
            character_name="林小雨",
            evicted_messages=[m_dm3],
            new_anchor_seq=15,
            active_world_id="tide_town",
            user_name="林阳",
        )
        assert res2 is not None
        assert res2.max_group_seq == m_grp["seq"]
        assert res2.revision == 2

        # 3. With unread_group_floor < max_group_seq, DM & in_person MUST be blocked, while phone:group is allowed.
        unread_floor = m_grp["seq"] - 1
        assert (
            await svc.get_valid_summary(
                "char_a",
                active_world_id="tide_town",
                current_window_first_seq=15,
                current_room_key="phone:dm:char_a",
                unread_group_floor=unread_floor,
            )
            is None
        )
        assert (
            await svc.get_valid_summary(
                "char_a",
                active_world_id="tide_town",
                current_window_first_seq=15,
                current_room_key="room:home_living",
                unread_group_floor=unread_floor,
            )
            is None
        )
        assert (
            await svc.get_valid_summary(
                "char_a",
                active_world_id="tide_town",
                current_window_first_seq=15,
                current_room_key=None,
                unread_group_floor=unread_floor,
            )
            is None
        )
        in_group = await svc.get_valid_summary(
            "char_a",
            active_world_id="tide_town",
            current_window_first_seq=15,
            current_room_key="phone:group",
            unread_group_floor=unread_floor,
        )
        assert in_group is not None

        # Once read floor catches up (floor >= max_group_seq), DM lookup is allowed again.
        caught_up = await svc.get_valid_summary(
            "char_a",
            active_world_id="tide_town",
            current_window_first_seq=15,
            current_room_key="phone:dm:char_a",
            unread_group_floor=m_grp["seq"],
        )
        assert caught_up is not None

        # 4. Pure-DM summary (max_group_seq == 0) is allowed even when unread_group_floor == 0.
        m_b_dm = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_beta_02",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_beta_02"],
            content="晚饭吃咖喱吗",
        )
        await _set_anchor(db, "char_beta_02", 20)
        res_b = await svc.compress_evicted_messages(
            character_id="char_beta_02",
            character_name="苏晚晴",
            evicted_messages=[m_b_dm],
            new_anchor_seq=20,
            active_world_id="tide_town",
            user_name="林阳",
        )
        assert res_b is not None
        assert res_b.max_group_seq == 0
        allowed_pure_dm = await svc.get_valid_summary(
            "char_beta_02",
            active_world_id="tide_town",
            current_window_first_seq=20,
            current_room_key="phone:dm:char_beta_02",
            unread_group_floor=0,
        )
        assert allowed_pure_dm is not None

        # 5. Legacy stored record MISSING `max_group_seq` key conservatively treats max_group_seq == upto_seq.
        await db.set_config(
            bridge_summary_config_key("char_a"),
            {
                "character_id": "char_a",
                "summary": "旧版无 max_group_seq 摘要",
                "upto_seq": 12,
                "anchor_seq": 15,
                "world_id": "tide_town",
                "input_epoch": 0,
                "updated_at": utc_now_iso(),
            },
        )
        assert (
            await svc.get_valid_summary(
                "char_a",
                active_world_id="tide_town",
                current_window_first_seq=15,
                current_room_key="phone:dm:char_a",
                unread_group_floor=5,
            )
            is None
        )
        assert (
            await svc.get_valid_summary(
                "char_a",
                active_world_id="tide_town",
                current_window_first_seq=15,
                current_room_key="phone:dm:char_a",
                unread_group_floor=12,
            )
            is not None
        )
    finally:
        await db.close()


# ===========================================================================
# 11. Codex R1 P1-02: Source-message world ownership filtering & world-switch race fence
# ===========================================================================


@pytest.mark.asyncio
async def test_p1_02_world_isolation_filters_cross_world_messages_and_blocks_switch_race(
    tmp_path: Path,
) -> None:
    db, settings = await _init_db(tmp_path)
    try:
        now = utc_now_iso()
        # Seed a second world with its own place & room so room->world ownership is real in SQLite.
        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO worlds (id, name, badge_char, subtitle, genre_style, theme_key, created_at, updated_at)
                VALUES ('world_cyber', '霓虹城', '霓', '赛博都市', 'scifi', 'cyber_neon', ?, ?)
                """,
                (now, now),
            )
            await conn.execute(
                """
                INSERT INTO town_places (id, world_id, name, description, category, created_at)
                VALUES ('cyber_plaza', 'world_cyber', '霓虹广场', '雨夜霓虹', 'commercial', ?)
                """,
                (now,),
            )
            await conn.execute(
                """
                INSERT INTO rooms (id, place_id, name, description, created_at)
                VALUES ('cyber_bar', 'cyber_plaza', '赛博酒馆', '全息吧台', ?)
                """,
                (now,),
            )

        timeline = TimelineService(db, settings)
        step_events: list[tuple[str, list[dict[str, Any]], int, str | None]] = []

        def _world_aware_cb(
            cid: str,
            evicted: list[dict[str, Any]],
            anchor: int,
            active_world_id: str | None = None,
        ) -> None:
            step_events.append((cid, evicted, anchor, active_world_id))

        timeline.set_window_step_callback(_world_aware_cb)

        # Configure small window (max_turns=4 -> target=8, soft_min=6, hard_max=12)
        # Seed cross-world messages + tide_town messages so a step evicts mixed rows.
        m_cyber_room = await timeline.append_message(
            channel="in_person",
            room_key="room:cyber_bar",
            room_id="cyber_bar",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="跨世界房间机密_CYBER_ROOM",
        )
        m_cyber_meta = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="跨世界元数据机密_CYBER_META",
            metadata={"world_id": "world_cyber"},
        )
        tide_msgs = await _seed_alternating_turns(
            timeline,
            character_id="char_a",
            count=14,
            start_index=1,
            room_key="room:home_living",
            channel="in_person",
            content_prefix="潮汐消息",
        )

        # Step while active_world_id == 'tide_town': cross-world rows dropped & 'tide_town' captured synchronously.
        await timeline.get_visible_history_for_character(
            "char_a",
            max_turns=4,
            active_world_id="tide_town",
        )
        assert len(step_events) == 1
        cb_cid, cb_evicted, cb_anchor, cb_world = step_events[0]
        assert cb_cid == "char_a"
        assert cb_world == "tide_town"
        evicted_ids = {m["id"] for m in cb_evicted}
        assert m_cyber_room["id"] not in evicted_ids
        assert m_cyber_meta["id"] not in evicted_ids
        assert tide_msgs[0]["id"] in evicted_ids
        assert cb_anchor > 0

        # Direct compress_evicted_messages also filters cross-world source rows before calling LLM.
        llm_filter = _StubUtilityLLM(replies=["潮汐小镇客厅日常摘要。"])
        svc_filter = WindowBridgeSummaryService(db, llm_client=llm_filter)
        await _set_anchor(db, "char_a", 50)
        res_clean = await svc_filter.compress_evicted_messages(
            character_id="char_a",
            character_name="林小雨",
            evicted_messages=[m_cyber_room, m_cyber_meta, tide_msgs[0], tide_msgs[1]],
            new_anchor_seq=50,
            active_world_id="tide_town",
            user_name="林阳",
        )
        assert res_clean is not None
        assert len(llm_filter.calls) == 1
        prompt_sent = llm_filter.calls[0]["messages"][0]["content"]
        assert "跨世界房间机密_CYBER_ROOM" not in prompt_sent
        assert "跨世界元数据机密_CYBER_META" not in prompt_sent
        assert "潮汐消息_001" in prompt_sent

        # Mid-flight world switch during LLM call MUST discard the write inside write_transaction.
        async def _switch_world_mid_call(_call: dict[str, Any]) -> None:
            await db.set_config("active_world_id", "world_cyber")

        llm_race = _StubUtilityLLM(replies=["切世界后绝不该落盘的摘要"], on_call=_switch_world_mid_call)
        svc_race = WindowBridgeSummaryService(db, llm_client=llm_race)
        await _set_anchor(db, "char_a", 60)
        res_race = await svc_race.compress_evicted_messages(
            character_id="char_a",
            character_name="林小雨",
            evicted_messages=[tide_msgs[2], tide_msgs[3]],
            new_anchor_seq=60,
            active_world_id="tide_town",
            user_name="林阳",
        )
        assert res_race is None
        # Stored summary must remain res_clean (not overwritten by the raced call).
        stored_after = await db.get_config(bridge_summary_config_key("char_a"))
        assert stored_after is not None
        assert stored_after["upto_seq"] == res_clean.upto_seq
    finally:
        await db.close()


# ===========================================================================
# 12. Codex R1 P1-03: Disabled-character recall bumps invgen & blocks ghost resurrection
# ===========================================================================


@pytest.mark.asyncio
async def test_p1_03_disabled_character_recall_bumps_invgen_and_prevents_summary_resurrection(
    tmp_path: Path,
) -> None:
    db, settings = await _init_db(tmp_path)
    try:
        timeline = TimelineService(db, settings)
        msgs = await _seed_alternating_turns(timeline, character_id="char_a", count=6, start_index=1)

        # Seed prior summary covering msgs[0..3] (rev=1), then DISABLE char_a.
        await _seed_bridge_summary(
            db,
            character_id="char_a",
            summary="包含 seq 1..4 的旧摘要",
            upto_seq=msgs[3]["seq"],
            anchor_seq=msgs[4]["seq"],
            world_id="tide_town",
            revision=1,
            invalidation_gen=0,
        )
        await db.execute_write("UPDATE characters SET enabled = 0 WHERE id = 'char_a'")
        epoch_before_row = await db.fetchone(
            "SELECT input_epoch FROM character_states WHERE character_id = 'char_a'"
        )
        assert epoch_before_row is not None
        epoch_before = int(epoch_before_row["input_epoch"])
        assert await read_bridge_invalidation_gen(db, "char_a") == 0

        # Start in-flight merge of prior summary + msgs[4..5]; mid-LLM, recall msgs[1] while char_a is disabled!
        async def _recall_while_disabled(_call: dict[str, Any]) -> None:
            await timeline.recall_message(msgs[1]["id"], recall_pair=False)

        llm = _StubUtilityLLM(
            replies=["不该复活旧摘要的合并结果"],
            on_call=_recall_while_disabled,
        )
        svc = WindowBridgeSummaryService(db, llm_client=llm)
        await _set_anchor(db, "char_a", 20)

        res = await svc.compress_evicted_messages(
            character_id="char_a",
            character_name="林小雨",
            evicted_messages=[msgs[4], msgs[5]],
            new_anchor_seq=20,
            active_world_id="tide_town",
            user_name="林阳",
        )
        assert res is None
        # Confirm input_epoch did NOT change (reproducing exact disabled-character condition),
        # while invalidation_gen incremented and deleted summary was NEVER resurrected!
        epoch_after_row = await db.fetchone(
            "SELECT input_epoch FROM character_states WHERE character_id = 'char_a'"
        )
        assert epoch_after_row is not None
        assert int(epoch_after_row["input_epoch"]) == epoch_before
        assert await read_bridge_invalidation_gen(db, "char_a") >= 1
        assert await db.get_config(bridge_summary_config_key("char_a")) is None

        # Also verify invalidate_bridge_summary_in_conn bumps invgen even when NO summary row exists.
        inv_before = await read_bridge_invalidation_gen(db, "char_beta_02")
        async with db.write_transaction() as conn:
            deleted = await invalidate_bridge_summary_in_conn(conn, "char_beta_02", recalled_min_seq=99)
        assert deleted is False
        assert await read_bridge_invalidation_gen(db, "char_beta_02") == inv_before + 1

        # Also verify prior-summary revision CAS rejects write if prior record is mutated mid-flight.
        await db.execute_write("UPDATE characters SET enabled = 1 WHERE id = 'char_a'")
        await _seed_bridge_summary(
            db,
            character_id="char_a",
            summary="初始版本摘要",
            upto_seq=msgs[3]["seq"],
            anchor_seq=msgs[4]["seq"],
            world_id="tide_town",
            revision=2,
            invalidation_gen=await read_bridge_invalidation_gen(db, "char_a"),
        )

        async def _mutate_prior_rev(_call: dict[str, Any]) -> None:
            await _seed_bridge_summary(
                db,
                character_id="char_a",
                summary="并发改写后的版本",
                upto_seq=msgs[3]["seq"],
                anchor_seq=msgs[4]["seq"],
                world_id="tide_town",
                revision=3,
                invalidation_gen=await read_bridge_invalidation_gen(db, "char_a"),
            )

        llm_cas = _StubUtilityLLM(replies=["基于旧 rev=2 的陈旧合并"], on_call=_mutate_prior_rev)
        svc_cas = WindowBridgeSummaryService(db, llm_client=llm_cas)
        res_cas = await svc_cas.compress_evicted_messages(
            character_id="char_a",
            character_name="林小雨",
            evicted_messages=[msgs[4], msgs[5]],
            new_anchor_seq=20,
            active_world_id="tide_town",
            user_name="林阳",
        )
        assert res_cas is None
        stored_cas = await db.get_config(bridge_summary_config_key("char_a"))
        assert stored_cas is not None and stored_cas["revision"] == 3
    finally:
        await db.close()


# ===========================================================================
# 13. Codex R1 P1-06: Recalled messages waiting on lock NEVER reach utility LLM
# ===========================================================================


@pytest.mark.asyncio
async def test_p1_06_recalled_messages_waiting_on_lock_never_sent_to_utility_llm(
    tmp_path: Path,
) -> None:
    db, settings = await _init_db(tmp_path)
    try:
        timeline = TimelineService(db, settings)
        m_step1 = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="第一批正常消息",
        )
        m_secret_recalled = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="绝密已撤回文本_DO_NOT_SEND_TO_LLM",
        )
        m_surviving = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="幸存的可见消息_KEEP_ME",
        )
        m_all_recalled = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="全撤回绝密文本_ZERO_LLM_CALL",
        )

        step1_entered = asyncio.Event()
        release_step1 = asyncio.Event()

        async def _gate_step1(call: dict[str, Any]) -> None:
            if call["manifest"]["upto_seq"] == m_step1["seq"]:
                step1_entered.set()
                await release_step1.wait()

        llm = _StubUtilityLLM(
            replies=[
                "第一批摘要",
                "仅含幸存消息的第二批摘要",
                "不应触发第三批调用",
            ],
            on_call=_gate_step1,
        )
        svc = WindowBridgeSummaryService(db, llm_client=llm)
        await _set_anchor(db, "char_a", 30)

        # Hold char_a lock with step 1.
        t1 = svc.schedule_step_compression(
            character_id="char_a",
            character_name="林小雨",
            evicted_messages=[m_step1],
            new_anchor_seq=10,
            active_world_id="tide_town",
            user_name="林阳",
        )
        assert t1 is not None
        await asyncio.wait_for(step1_entered.wait(), timeout=2.0)

        # Queue step 2 (partial recall) and step 3 (full recall) while lock is held.
        t2 = svc.schedule_step_compression(
            character_id="char_a",
            character_name="林小雨",
            evicted_messages=[m_secret_recalled, m_surviving],
            new_anchor_seq=20,
            active_world_id="tide_town",
            user_name="林阳",
        )
        t3 = svc.schedule_step_compression(
            character_id="char_a",
            character_name="林小雨",
            evicted_messages=[m_all_recalled],
            new_anchor_seq=30,
            active_world_id="tide_town",
            user_name="林阳",
        )
        assert t2 is not None and t3 is not None
        await asyncio.sleep(0.02)

        # Recall m_secret_recalled and m_all_recalled BEFORE t2/t3 acquire the lock.
        await timeline.recall_message(m_secret_recalled["id"], recall_pair=False)
        await timeline.recall_message(m_all_recalled["id"], recall_pair=False)

        release_step1.set()
        r1, r2, r3 = await asyncio.gather(t1, t2, t3)

        # t1 saw recall during its LLM call -> write discarded; t2 acquired lock AFTER recall,
        # filtered out m_secret_recalled BEFORE calling LLM, and summarized only m_surviving;
        # t3 had 0 surviving messages -> skipped LLM call completely!
        assert r1 is None
        assert r2 is not None
        assert r2.upto_seq == m_surviving["seq"]
        assert r3 is None
        assert len(llm.calls) == 2
        all_prompts = "\n".join(c["messages"][0]["content"] for c in llm.calls)
        assert "绝密已撤回文本_DO_NOT_SEND_TO_LLM" not in all_prompts
        assert "全撤回绝密文本_ZERO_LLM_CALL" not in all_prompts
        assert "幸存的可见消息_KEEP_ME" in llm.calls[1]["messages"][0]["content"]
    finally:
        await db.close()


# ===========================================================================
# 14. Codex R1 P2-01: dry_run=True & /api/prompt/preview never step anchor or spend quota
# ===========================================================================


@pytest.mark.asyncio
async def test_p2_01_dry_run_and_prompt_preview_do_not_step_anchor_or_trigger_compression(
    tmp_path: Path,
) -> None:
    db, settings = await _init_db(tmp_path)
    secrets = SecretManager(settings.secret_path)
    auth_service = AuthService(db, settings)
    timeline = TimelineService(db, settings)
    step_events: list[tuple[str, int]] = []
    timeline.set_window_step_callback(lambda cid, _ev, anchor: step_events.append((cid, anchor)))

    bridge_llm = _StubUtilityLLM(replies=["绝不该被预览触发"])
    bridge_svc = WindowBridgeSummaryService(db, llm_client=bridge_llm)
    composer = PromptComposer(
        db=db,
        settings=settings,
        timeline_service=timeline,
        window_bridge_summary_service=bridge_svc,
    )
    container = AppContainer(
        settings=settings,
        db=db,
        secrets=secrets,
        auth_service=auth_service,
        prompt_composer=composer,
        timeline_service=timeline,
        window_bridge_summary_service=bridge_svc,
    )

    app = FastAPI(version=APP_VERSION)
    app.state.container = container

    @app.exception_handler(AppError)
    async def handle_app_error(_request: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content=exc.to_dict())

    app.include_router(auth_router)
    app.include_router(prompt_router)

    try:
        # Seed 66 messages (> hard_max=64 for default max_turns=24) with NO persisted anchor yet.
        msgs = await _seed_alternating_turns(timeline, character_id="char_a", count=66, start_index=1)
        assert await timeline._get_window_anchor("char_a") is None

        # 1. Direct dry_run=True returns stepped window slice WITHOUT writing anchor or firing callback.
        dry_hist = await timeline.get_visible_history_for_character("char_a", dry_run=True)
        assert 40 <= len(dry_hist) <= 64
        assert dry_hist[0]["seq"] > msgs[0]["seq"]
        assert await timeline._get_window_anchor("char_a") is None
        assert step_events == []

        # 2. Stale anchor + dry_run=True does NOT clear anchor or delete existing bridge summary.
        await _set_anchor(db, "char_a", 99999)
        await _seed_bridge_summary(
            db,
            character_id="char_a",
            summary="预览不得清除的摘要",
            upto_seq=10,
            anchor_seq=11,
            world_id="tide_town",
        )
        dry_stale = await timeline.get_visible_history_for_character("char_a", dry_run=True)
        assert len(dry_stale) > 0
        assert await timeline._get_window_anchor("char_a") == 99999
        assert await db.get_config(bridge_summary_config_key("char_a")) is not None

        # 3. POST /api/prompt/preview MUST pass dry_run=True and keep anchor & step callbacks untouched.
        await _set_anchor(db, "char_a", msgs[0]["seq"])
        observed_dry_run_flags: list[bool] = []
        orig_build = composer.build

        async def _spy_build(*args: Any, **kwargs: Any) -> Any:
            observed_dry_run_flags.append(bool(kwargs.get("dry_run", False)))
            return await orig_build(*args, **kwargs)

        composer.build = _spy_build  # type: ignore[method-assign]

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver", trust_env=False) as client:
            login_resp = await client.post(
                "/api/auth/login",
                json={"password": TEST_PASSWORD, "issue_token": True},
            )
            assert login_resp.status_code == 200
            headers = {"Authorization": f"Bearer {login_resp.json()['token']}"}

            preview_resp = await client.post(
                "/api/prompt/preview",
                headers=headers,
                json={
                    "character_id": "char_a",
                    "channel": "phone",
                    "room_key": "phone:dm:char_a",
                    "sample_message": "预览测试消息",
                },
            )
            assert preview_resp.status_code == 200, preview_resp.text

        assert observed_dry_run_flags == [True]
        assert await timeline._get_window_anchor("char_a") == msgs[0]["seq"]
        assert step_events == []
        assert bridge_llm.calls == []
    finally:
        await db.close()


# ===========================================================================
# 15. Codex R1 P2-02: Normal user message bumping input_epoch keeps valid bridge summary
# ===========================================================================


@pytest.mark.asyncio
async def test_p2_02_normal_new_user_message_bumping_input_epoch_does_not_discard_valid_summary(
    tmp_path: Path,
) -> None:
    db, settings = await _init_db(tmp_path)
    try:
        timeline = TimelineService(db, settings)
        evicted = await _seed_alternating_turns(timeline, character_id="char_a", count=4, start_index=1)
        await _set_anchor(db, "char_a", 10)

        epoch_before_row = await db.fetchone(
            "SELECT input_epoch FROM character_states WHERE character_id = 'char_a'"
        )
        assert epoch_before_row is not None
        epoch_before = int(epoch_before_row["input_epoch"])

        async def _send_normal_followup_mid_llm(_call: dict[str, Any]) -> None:
            await timeline.append_message(
                channel="phone",
                room_key="phone:dm:char_a",
                sender_type="user",
                sender_id="user",
                visible_char_ids=["char_a"],
                content="正常继续聊的新消息，不应废掉后台桥接摘要",
                bump_epoch_for=["char_a"],
            )

        llm = _StubUtilityLLM(
            replies=["林阳和林小雨刚聊完日常，气氛轻松愉快。"],
            on_call=_send_normal_followup_mid_llm,
        )
        svc = WindowBridgeSummaryService(db, llm_client=llm)

        res = await svc.compress_evicted_messages(
            character_id="char_a",
            character_name="林小雨",
            evicted_messages=evicted,
            new_anchor_seq=10,
            active_world_id="tide_town",
            user_name="林阳",
        )
        assert res is not None
        assert res.upto_seq == evicted[-1]["seq"]
        assert res.input_epoch == epoch_before + 1
        assert res.revision == 1
        assert res.invalidation_gen == 0

        stored = await svc.get_valid_summary(
            "char_a",
            active_world_id="tide_town",
            current_window_first_seq=10,
            current_room_key="phone:dm:char_a",
        )
        assert stored is not None
        assert stored.summary == res.summary
    finally:
        await db.close()


# ===========================================================================
# 16. Codex R2 P1-R2-01: Cross-world messages NEVER enter surviving history window
# ===========================================================================


@pytest.mark.asyncio
async def test_p1_r2_01_cross_world_messages_excluded_from_surviving_history_window(
    tmp_path: Path,
) -> None:
    db, settings = await _init_db(tmp_path)
    try:
        now = utc_now_iso()
        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO worlds (id, name, badge_char, subtitle, genre_style, theme_key, created_at, updated_at)
                VALUES ('world_cyber', '霓虹城', '霓', '赛博都市', 'scifi', 'cyber_neon', ?, ?)
                """,
                (now, now),
            )
            await conn.execute(
                """
                INSERT INTO town_places (id, world_id, name, description, category, created_at)
                VALUES ('cyber_plaza', 'world_cyber', '霓虹广场', '雨夜霓虹', 'commercial', ?)
                """,
                (now,),
            )
            await conn.execute(
                """
                INSERT INTO rooms (id, place_id, name, description, created_at)
                VALUES ('cyber_bar', 'cyber_plaza', '赛博酒馆', '全息吧台', ?)
                """,
                (now,),
            )
            await conn.execute(
                """
                INSERT INTO directed_scenes
                  (scene_id, world_id, initiator_id, target_id, transport, room_id,
                   directive, status, report_status, report_policy, report_reason,
                   wake_target, payload_json, created_at, updated_at)
                VALUES
                  ('scene_cyber_01', 'world_cyber', 'char_a', 'char_beta_02', 'phone', NULL,
                   '赛博密谋', 'completed', 'sent', 'auto', '', 0, '{}', ?, ?)
                """,
                (now, now),
            )

        timeline = TimelineService(db, settings)
        # Seed mixed steady-state history (well below hard_max so ZERO eviction happens):
        m_tide_room = await timeline.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="潮汐客厅对话_TIDE_OK",
        )
        m_shared_dm = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="共享手机私聊_SHARED_OK",
        )
        m_shared_grp = await timeline.append_message(
            channel="phone",
            room_key="phone:group",
            sender_type="character",
            sender_id="char_beta_02",
            visible_char_ids=["char_a", "char_beta_02"],
            content="共享手机群聊_SHARED_OK",
        )
        m_cyber_room = await timeline.append_message(
            channel="in_person",
            room_key="room:cyber_bar",
            room_id="cyber_bar",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="赛博酒馆秘密_CYBER_ONLY",
        )
        m_cyber_meta = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="赛博标签私聊_CYBER_ONLY",
            metadata={"world_id": "world_cyber"},
        )
        # Direct SQL insert mimicking directed_scene_service (has directed_scene_id without metadata.world_id).
        async with db.write_transaction() as conn:
            peer_seq = await db.next_timeline_seq(conn)
            cur = await conn.execute(
                """
                INSERT INTO timeline_messages
                  (seq, channel, room_key, room_id, sender_type, sender_id,
                   visible_char_ids_json, content, attachments_json, metadata_json, created_at)
                VALUES (?, 'phone', 'phone:peer:scene_cyber_01', NULL, 'character', 'char_beta_02',
                        '["char_a","char_beta_02"]', '赛博同伴私聊_CYBER_ONLY', '[]', ?, ?)
                """,
                (peer_seq, json.dumps({"directed_scene_id": "scene_cyber_01"}), now),
            )
            cyber_peer_id = int(cur.lastrowid or 0)

        # In tide_town (both explicit arg and system_config default): ZERO cyber messages in surviving window!
        await db.set_config("active_world_id", "tide_town")
        hist_tide_default = await timeline.get_visible_history_for_character("char_a")
        tide_ids = {m["id"] for m in hist_tide_default}
        assert tide_ids == {m_tide_room["id"], m_shared_dm["id"], m_shared_grp["id"]}

        hist_tide_explicit = await timeline.get_visible_history_for_character(
            "char_a",
            active_world_id="tide_town",
        )
        assert {m["id"] for m in hist_tide_explicit} == tide_ids

        # Switching active_world_id to world_cyber shows cyber messages + shared phone, excludes tide_town room!
        hist_cyber = await timeline.get_visible_history_for_character(
            "char_a",
            active_world_id="world_cyber",
        )
        assert {m["id"] for m in hist_cyber} == {
            m_shared_dm["id"],
            m_shared_grp["id"],
            m_cyber_room["id"],
            m_cyber_meta["id"],
            cyber_peer_id,
        }

        # Anchored window pointing purely at cyber_room seq falls back cleanly when reading tide_town.
        await _set_anchor(db, "char_a", m_cyber_room["seq"])
        hist_anchored_fallback = await timeline.get_visible_history_for_character(
            "char_a",
            active_world_id="tide_town",
            dry_run=True,
        )
        assert {m["id"] for m in hist_anchored_fallback} == tide_ids
    finally:
        await db.close()


# ===========================================================================
# 17. Codex R2 P1-R2-02: Orphan room, directed_scene_id fail-closed & immutable world_id
# ===========================================================================


@pytest.mark.asyncio
async def test_p1_r2_02_orphan_room_directed_scene_fail_closed_and_immutable_world_id(
    tmp_path: Path,
) -> None:
    db, settings = await _init_db(tmp_path)
    try:
        now = utc_now_iso()
        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO worlds (id, name, badge_char, subtitle, genre_style, theme_key, created_at, updated_at)
                VALUES ('world_cyber', '霓虹城', '霓', '赛博都市', 'scifi', 'cyber_neon', ?, ?)
                """,
                (now, now),
            )
            await conn.execute(
                """
                INSERT INTO town_places (id, world_id, name, description, category, created_at)
                VALUES ('cyber_plaza', 'world_cyber', '霓虹广场', '雨夜霓虹', 'commercial', ?)
                """,
                (now,),
            )
            await conn.execute(
                """
                INSERT INTO rooms (id, place_id, name, description, created_at)
                VALUES
                  ('cyber_bar', 'cyber_plaza', '赛博酒馆', '全息吧台', ?),
                  ('temp_tide_room', 'home', '临时茶室', '待删房间', ?)
                """,
                (now, now),
            )
            await conn.execute(
                """
                INSERT INTO directed_scenes
                  (scene_id, world_id, initiator_id, target_id, transport, room_id,
                   directive, status, report_status, report_policy, report_reason,
                   wake_target, payload_json, created_at, updated_at)
                VALUES
                  ('sc_cyber_live', 'world_cyber', 'char_a', 'char_beta_02', 'phone', NULL,
                   '发消息', 'completed', 'sent', 'auto', '', 0, '{}', ?, ?),
                  ('sc_cyber_del', 'world_cyber', 'char_a', 'char_beta_02', 'phone', NULL,
                   '待删小剧场', 'completed', 'sent', 'auto', '', 0, '{}', ?, ?)
                """,
                (now, now, now, now),
            )

        timeline = TimelineService(db, settings)
        await db.set_config("active_world_id", "tide_town")

        # 1. append_message automatically persists immutable `world_id` for rooms & directed scenes,
        #    while keeping ordinary shared phone messages untagged (SQL NULL).
        m_cyber_stamped = await timeline.append_message(
            channel="in_person",
            room_key="room:cyber_bar",
            room_id="cyber_bar",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="赛博酒馆带不可变世界戳",
        )
        m_scene_stamped = await timeline.append_message(
            channel="phone",
            room_key="phone:peer:sc_cyber_live",
            sender_type="character",
            sender_id="char_beta_02",
            visible_char_ids=["char_a", "char_beta_02"],
            content="赛博小剧场带不可变世界戳",
            metadata={"directed_scene_id": "sc_cyber_live"},
        )
        m_shared_phone = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="普通跨世界手机私聊",
        )
        assert m_cyber_stamped["metadata"] == {
            "world_id": "world_cyber",
            "world_created_at": now,
        }
        assert m_scene_stamped["metadata"] == {
            "directed_scene_id": "sc_cyber_live",
            "world_id": "world_cyber",
            "world_created_at": now,
        }
        assert m_shared_phone["metadata"] is None
        row_shared = await db.fetchone(
            "SELECT metadata_json FROM timeline_messages WHERE id = ?",
            (m_shared_phone["id"],),
        )
        assert row_shared is not None and row_shared["metadata_json"] is None

        # 2. Seed legacy rows WITHOUT metadata.world_id (simulating pre-fix rows & direct SQL writes):
        async with db.write_transaction() as conn:
            seq_orphan_room = await db.next_timeline_seq(conn)
            cur = await conn.execute(
                """
                INSERT INTO timeline_messages
                  (seq, channel, room_key, room_id, sender_type, sender_id,
                   visible_char_ids_json, content, attachments_json, metadata_json, created_at)
                VALUES (?, 'in_person', 'room:cyber_bar', 'cyber_bar', 'user', 'user',
                        '["char_a"]', '旧赛博孤儿房机密', '[]', NULL, ?)
                """,
                (seq_orphan_room, now),
            )
            legacy_orphan_room_id = int(cur.lastrowid or 0)

            seq_legacy_scene_live = await db.next_timeline_seq(conn)
            cur = await conn.execute(
                """
                INSERT INTO timeline_messages
                  (seq, channel, room_key, room_id, sender_type, sender_id,
                   visible_char_ids_json, content, attachments_json, metadata_json, created_at)
                VALUES (?, 'phone', 'phone:peer:sc_cyber_live', NULL, 'character', 'char_beta_02',
                        '["char_a","char_beta_02"]', '旧赛博存活小剧场机密', '[]', ?, ?)
                """,
                (seq_legacy_scene_live, json.dumps({"directed_scene_id": "sc_cyber_live"}), now),
            )
            legacy_scene_live_id = int(cur.lastrowid or 0)

            seq_legacy_scene_del = await db.next_timeline_seq(conn)
            cur = await conn.execute(
                """
                INSERT INTO timeline_messages
                  (seq, channel, room_key, room_id, sender_type, sender_id,
                   visible_char_ids_json, content, attachments_json, metadata_json, created_at)
                VALUES (?, 'phone', 'phone:peer:sc_cyber_del', NULL, 'character', 'char_beta_02',
                        '["char_a","char_beta_02"]', '已删小剧场孤儿机密', '[]', ?, ?)
                """,
                (seq_legacy_scene_del, json.dumps({"directed_scene_id": "sc_cyber_del"}), now),
            )
            legacy_scene_del_id = int(cur.lastrowid or 0)

        # Delete `cyber_bar` (triggers ON DELETE SET NULL -> room_id IS NULL) and delete `sc_cyber_del`.
        async with db.write_transaction() as conn:
            await conn.execute("DELETE FROM rooms WHERE id = 'cyber_bar'")
            await conn.execute("DELETE FROM directed_scenes WHERE scene_id = 'sc_cyber_del'")

        orphan_row = await db.fetchone(
            "SELECT room_id, metadata_json FROM timeline_messages WHERE id = ?",
            (legacy_orphan_room_id,),
        )
        assert orphan_row is not None and orphan_row["room_id"] is None and orphan_row["metadata_json"] is None

        # In tide_town: ALL cyber/orphan rows are strictly blocked; only shared phone survives!
        hist_tide = await timeline.get_visible_history_for_character("char_a", active_world_id="tide_town")
        assert {m["id"] for m in hist_tide} == {m_shared_phone["id"]}

        # In world_cyber: immutable-stamped rows & live cyber scene survive, while untagged orphans stay fail-closed!
        hist_cyber = await timeline.get_visible_history_for_character("char_a", active_world_id="world_cyber")
        assert {m["id"] for m in hist_cyber} == {
            m_cyber_stamped["id"],
            m_scene_stamped["id"],
            m_shared_phone["id"],
            legacy_scene_live_id,
        }
        assert legacy_orphan_room_id not in {m["id"] for m in hist_cyber}
        assert legacy_scene_del_id not in {m["id"] for m in hist_cyber}

        # Direct compress_evicted_messages MUST reject orphan room & cross-world/orphan directed scenes before LLM!
        llm_block = _StubUtilityLLM(replies=["绝不该被调用"])
        svc_block = WindowBridgeSummaryService(db, llm_client=llm_block)
        await _set_anchor(db, "char_a", 100)
        res_blocked = await svc_block.compress_evicted_messages(
            character_id="char_a",
            character_name="林小雨",
            evicted_messages=[
                # Attempt to spoof metadata.world_id='tide_town' on orphan DB row — must STILL be blocked!
                {
                    "id": legacy_orphan_room_id,
                    "seq": seq_orphan_room,
                    "channel": "in_person",
                    "room_key": "room:cyber_bar",
                    "room_id": None,
                    "visible_char_ids": ["char_a"],
                    "metadata": {"world_id": "tide_town"},
                    "content": "旧赛博孤儿房机密",
                },
                {
                    "id": legacy_scene_live_id,
                    "seq": seq_legacy_scene_live,
                    "channel": "phone",
                    "room_key": "phone:peer:sc_cyber_live",
                    "visible_char_ids": ["char_a", "char_beta_02"],
                    "metadata": {"directed_scene_id": "sc_cyber_live"},
                    "content": "旧赛博存活小剧场机密",
                },
                {
                    "id": legacy_scene_del_id,
                    "seq": seq_legacy_scene_del,
                    "channel": "phone",
                    "room_key": "phone:peer:sc_cyber_del",
                    "visible_char_ids": ["char_a", "char_beta_02"],
                    "metadata": {"directed_scene_id": "sc_cyber_del"},
                    "content": "已删小剧场孤儿机密",
                },
            ],
            new_anchor_seq=100,
            active_world_id="tide_town",
            user_name="林阳",
        )
        assert res_blocked is None
        assert llm_block.calls == []

        # 3. Write-transaction world provenance re-verification: deleting a room mid-LLM on a legacy
        #    untagged row causes the write transaction to reload room_id/room_key/metadata_json and discard!
        async with db.write_transaction() as conn:
            seq_temp_room = await db.next_timeline_seq(conn)
            cur = await conn.execute(
                """
                INSERT INTO timeline_messages
                  (seq, channel, room_key, room_id, sender_type, sender_id,
                   visible_char_ids_json, content, attachments_json, metadata_json, created_at)
                VALUES (?, 'in_person', 'room:temp_tide_room', 'temp_tide_room', 'user', 'user',
                        '["char_a"]', '在临时茶室喝茶', '[]', NULL, ?)
                """,
                (seq_temp_room, now),
            )
            temp_room_mid = int(cur.lastrowid or 0)

        async def _delete_room_mid_llm(_call: dict[str, Any]) -> None:
            await db.execute_write("DELETE FROM rooms WHERE id = 'temp_tide_room'")

        llm_tx = _StubUtilityLLM(replies=["房间在途删除后不该落盘"], on_call=_delete_room_mid_llm)
        svc_tx = WindowBridgeSummaryService(db, llm_client=llm_tx)
        await _set_anchor(db, "char_a", seq_temp_room + 10)
        res_tx = await svc_tx.compress_evicted_messages(
            character_id="char_a",
            character_name="林小雨",
            evicted_messages=[
                {
                    "id": temp_room_mid,
                    "seq": seq_temp_room,
                    "channel": "in_person",
                    "room_key": "room:temp_tide_room",
                    "room_id": "temp_tide_room",
                    "visible_char_ids": ["char_a"],
                    "content": "在临时茶室喝茶",
                }
            ],
            new_anchor_seq=seq_temp_room + 10,
            active_world_id="tide_town",
            user_name="林阳",
        )
        assert res_tx is None
        assert len(llm_tx.calls) == 1
        assert await db.get_config(bridge_summary_config_key("char_a")) is None
    finally:
        await db.close()


# ===========================================================================
# 18. Codex R2 P1-R2-03: Concurrent recall during timezone / DB snapshot blocks LLM (0 calls)
# ===========================================================================


@pytest.mark.asyncio
async def test_p1_r2_03_concurrent_recall_during_timezone_or_snapshot_deterministically_blocks_llm(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app.chat.window_summary as ws_mod

    db, settings = await _init_db(tmp_path)
    try:
        timeline = TimelineService(db, settings)
        m1 = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="读取时区期间被撤回的绝密消息_TZ_RACE",
        )
        m2 = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="同批另一条消息",
        )
        await _set_anchor(db, "char_a", 50)

        # Case 1: Concurrent recall_message() completes during `get_config("system_timezone")`.
        orig_get_config = db.get_config
        tz_triggered = False

        async def _recall_during_timezone(key: str, default: Any = None) -> Any:
            nonlocal tz_triggered
            val = await orig_get_config(key, default)
            if key == "system_timezone" and not tz_triggered:
                tz_triggered = True
                await timeline.recall_message(m1["id"], recall_pair=False)
            return val

        monkeypatch.setattr(db, "get_config", _recall_during_timezone)
        llm_tz = _StubUtilityLLM(replies=["绝不能被调用"])
        svc_tz = WindowBridgeSummaryService(db, llm_client=llm_tz)
        res_tz = await svc_tz.compress_evicted_messages(
            character_id="char_a",
            character_name="林小雨",
            evicted_messages=[m1, m2],
            new_anchor_seq=50,
            active_world_id="tide_town",
            user_name="林阳",
        )
        assert tz_triggered is True
        assert res_tz is None
        assert len(llm_tz.calls) == 0
        monkeypatch.setattr(db, "get_config", orig_get_config)

        # Case 2: Concurrent recall_message() completes AFTER timeline_messages read (during room world map
        #         lookup inside the authoritative DB snapshot) -> mem_gen gate MUST still yield llm.calls == 0!
        m3 = await timeline.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="快照后期被撤回的绝密消息_SNAPSHOT_RACE",
        )
        anchor_m3 = m3["seq"] + 10
        await _set_anchor(db, "char_a", anchor_m3)
        orig_load_room_map = ws_mod.load_room_world_map
        snap_triggered = False

        async def _recall_during_snapshot(db_or_conn: Any, room_ids: Any) -> dict[str, str]:
            nonlocal snap_triggered
            res = await orig_load_room_map(db_or_conn, room_ids)
            if not snap_triggered:
                snap_triggered = True
                await timeline.recall_message(m3["id"], recall_pair=False)
            return res

        monkeypatch.setattr(ws_mod, "load_room_world_map", _recall_during_snapshot)
        llm_snap = _StubUtilityLLM(replies=["绝不能被调用"])
        svc_snap = WindowBridgeSummaryService(db, llm_client=llm_snap)
        res_snap = await svc_snap.compress_evicted_messages(
            character_id="char_a",
            character_name="林小雨",
            evicted_messages=[m3],
            new_anchor_seq=anchor_m3,
            active_world_id="tide_town",
            user_name="林阳",
        )
        assert snap_triggered is True
        assert res_snap is None
        assert len(llm_snap.calls) == 0
        assert await db.get_config(bridge_summary_config_key("char_a")) is None
    finally:
        await db.close()


# ===========================================================================
# 19. Codex R2 P2-R2-03: Idless inputs strictly verify DB visibility & content via seq
# ===========================================================================


@pytest.mark.asyncio
async def test_p2_r2_03_idless_evicted_messages_enforce_authoritative_db_visibility_via_seq(
    tmp_path: Path,
) -> None:
    db, settings = await _init_db(tmp_path)
    try:
        timeline = TimelineService(db, settings)
        m_b_private = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_beta_02",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_beta_02"],
            content="苏晚晴专属私密消息_CHAR_A_MUST_NEVER_SEE",
        )
        m_a_allowed = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="林小雨真实可见消息_DB_AUTH_TEXT",
        )
        await _set_anchor(db, "char_a", 50)

        llm = _StubUtilityLLM(replies=["林阳与林小雨的合法摘要。"])
        svc = WindowBridgeSummaryService(db, llm_client=llm)

        # 1. Forged idless input pointing to char_beta_02's private seq + nonexistent seq + seq-less dict -> 0 LLM calls!
        res_rejected = await svc.compress_evicted_messages(
            character_id="char_a",
            character_name="林小雨",
            evicted_messages=[
                {
                    "seq": m_b_private["seq"],
                    "channel": "phone",
                    "room_key": "phone:dm:char_a",
                    "sender_type": "user",
                    "sender_id": "user",
                    "visible_char_ids": ["char_a"],
                    "content": "伪造可见性的私密消息",
                },
                {
                    "seq": 99999,
                    "channel": "phone",
                    "room_key": "phone:dm:char_a",
                    "sender_type": "user",
                    "sender_id": "user",
                    "visible_char_ids": ["char_a"],
                    "content": "库中不存在的未认证文本",
                },
                {
                    "channel": "phone",
                    "room_key": "phone:dm:char_a",
                    "sender_type": "user",
                    "sender_id": "user",
                    "visible_char_ids": ["char_a"],
                    "content": "无id也无seq的未认证文本",
                },
            ],
            new_anchor_seq=50,
            active_world_id="tide_town",
            user_name="林阳",
        )
        assert res_rejected is None
        assert len(llm.calls) == 0

        # 2. Valid idless input pointing to char_a's real DB seq succeeds and hydrates authoritative DB text!
        res_ok = await svc.compress_evicted_messages(
            character_id="char_a",
            character_name="林小雨",
            evicted_messages=[
                {
                    "seq": m_a_allowed["seq"],
                    "channel": "phone",
                    "room_key": "phone:dm:char_a",
                    "sender_type": "user",
                    "sender_id": "user",
                    "visible_char_ids": ["char_a"],
                    "content": "调用方篡改后的假正文_MUST_NOT_TRUST",
                }
            ],
            new_anchor_seq=50,
            active_world_id="tide_town",
            user_name="林阳",
        )
        assert res_ok is not None
        assert res_ok.upto_seq == m_a_allowed["seq"]
        assert len(llm.calls) == 1
        sent_prompt = llm.calls[0]["messages"][0]["content"]
        assert "林小雨真实可见消息_DB_AUTH_TEXT" in sent_prompt
        assert "调用方篡改后的假正文_MUST_NOT_TRUST" not in sent_prompt
    finally:
        await db.close()


# ===========================================================================
# 20. Codex R2 P2-R2-04: Single recall increments invalidation_gen exactly once (0 -> 1)
# ===========================================================================


@pytest.mark.asyncio
async def test_p2_r2_04_single_recall_increments_invalidation_gen_exactly_once(
    tmp_path: Path,
) -> None:
    db, settings = await _init_db(tmp_path)
    try:
        timeline = TimelineService(db, settings)
        hang_entered = asyncio.Event()

        async def _hang_call(_call: dict[str, Any]) -> None:
            hang_entered.set()
            await asyncio.sleep(30.0)

        svc = WindowBridgeSummaryService(db, llm_client=_StubUtilityLLM(on_call=_hang_call))
        # Wire `invalidate_if_recalled` directly — TimelineService must pass `db_already_invalidated=True`!
        timeline.set_recall_invalidation_callback(svc.invalidate_if_recalled)

        msgs = await _seed_alternating_turns(timeline, character_id="char_a", count=4, start_index=1)
        await _set_anchor(db, "char_a", 20)
        await _seed_bridge_summary(
            db,
            character_id="char_a",
            summary="包含 seq 1..2 的摘要",
            upto_seq=msgs[1]["seq"],
            anchor_seq=msgs[2]["seq"],
            world_id="tide_town",
        )
        assert await read_bridge_invalidation_gen(db, "char_a") == 0

        # Launch an in-flight compression task for char_a to confirm cancellation ALSO works cleanly.
        inflight_task = svc.schedule_step_compression(
            character_id="char_a",
            character_name="林小雨",
            evicted_messages=[msgs[2]],
            new_anchor_seq=20,
            active_world_id="tide_town",
            user_name="林阳",
        )
        assert inflight_task is not None
        await asyncio.wait_for(hang_entered.wait(), timeout=2.0)

        # Single normal recall: invalidation_gen MUST go 0 -> 1 (NOT 0 -> 2!), summary deleted, task cancelled!
        await timeline.recall_message(msgs[0]["id"], recall_pair=False)
        assert await read_bridge_invalidation_gen(db, "char_a") == 1
        assert await db.get_config(bridge_summary_config_key("char_a")) is None
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(inflight_task, timeout=2.0)

        # Switching callback to `cancel_in_flight_for_character`: next recall increments 1 -> 2 (exact +1)!
        timeline.set_recall_invalidation_callback(svc.cancel_in_flight_for_character)
        await timeline.recall_message(msgs[3]["id"], recall_pair=False)
        assert await read_bridge_invalidation_gen(db, "char_a") == 2

        # Clearing window anchor also increments exactly once: 2 -> 3!
        await timeline._clear_window_anchor("char_a")
        assert await read_bridge_invalidation_gen(db, "char_a") == 3
    finally:
        await db.close()


# ===========================================================================
# 21. Codex R2 P2-R2-06: Deleting character B invalidates surviving peer A's summary only
# ===========================================================================


@pytest.mark.asyncio
async def test_p2_r2_06_delete_character_invalidates_surviving_peer_bridge_summary_only(
    tmp_path: Path,
) -> None:
    db, settings = await _init_db(tmp_path)
    now = utc_now_iso()
    # Add an unrelated third character `char_c` to verify zero collateral invalidation.
    async with db.write_transaction() as conn:
        await conn.execute(
            """
            INSERT INTO characters
              (id, name, aliases_json, short_bio, persona_text, sort_order, enabled, created_at, updated_at)
            VALUES ('char_c', '陈清歌', '["清歌"]', '图书馆管理员', '你是陈清歌。', 2, 1, ?, ?)
            """,
            (now, now),
        )
        await conn.execute(
            """
            INSERT INTO character_states
              (character_id, room_id, activity_text, mood_updated_at, updated_at)
            VALUES ('char_c', 'home_living', '在看书', ?, ?)
            """,
            (now, now),
        )
        await conn.execute(
            """
            INSERT INTO directed_scenes
              (scene_id, world_id, initiator_id, target_id, transport, room_id,
               directive, status, report_status, report_policy, report_reason,
               wake_target, payload_json, created_at, updated_at)
            VALUES
              ('scene_ab_peer', 'tide_town', 'char_a', 'char_beta_02', 'phone', NULL,
               '私下聊秘密', 'completed', 'sent', 'auto', '', 0, '{}', ?, ?)
            """,
            (now, now),
        )

    timeline = TimelineService(db, settings)
    m_peer = await timeline.append_message(
        channel="phone",
        room_key="phone:peer:scene_ab_peer",
        sender_type="character",
        sender_id="char_beta_02",
        visible_char_ids=["char_a", "char_beta_02"],
        content="小雨，这是我们俩的秘密约定",
        metadata={"directed_scene_id": "scene_ab_peer"},
    )
    m_a_dm = await timeline.append_message(
        channel="phone",
        room_key="phone:dm:char_a",
        sender_type="user",
        sender_id="user",
        visible_char_ids=["char_a"],
        content="在忙什么呢",
    )

    hang_started = asyncio.Event()

    async def _hang_peer_task(_call: dict[str, Any]) -> None:
        hang_started.set()
        await asyncio.sleep(30.0)

    secrets = SecretManager(settings.secret_path)
    auth_service = AuthService(db, settings)
    bridge_svc = WindowBridgeSummaryService(db, llm_client=_StubUtilityLLM(on_call=_hang_peer_task))
    container = AppContainer(settings=settings, db=db, secrets=secrets, auth_service=auth_service)
    container.window_bridge_summary_service = bridge_svc

    app = FastAPI(version=APP_VERSION)
    app.state.container = container

    @app.exception_handler(AppError)
    async def handle_app_error(_request: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content=exc.to_dict())

    app.include_router(auth_router)
    app.include_router(characters_router)

    try:
        # char_a's bridge summary covers m_peer (upto_seq == m_peer.seq); m_a_dm has newer seq > upto_seq
        # so the in-flight compression task reaches the LLM and waits until delete_character cancels it.
        await _seed_bridge_summary(
            db,
            character_id="char_a",
            summary="林小雨和苏晚晴在同伴手机私聊里定下秘密约定。",
            upto_seq=m_peer["seq"],
            anchor_seq=m_a_dm["seq"],
            world_id="tide_town",
        )
        await _seed_bridge_summary(
            db,
            character_id="char_beta_02",
            summary="苏晚晴自己的摘要。",
            upto_seq=m_peer["seq"],
            anchor_seq=m_a_dm["seq"],
            world_id="tide_town",
        )
        await _seed_bridge_summary(
            db,
            character_id="char_c",
            summary="陈清歌的独立摘要，与苏晚晴毫无关联。",
            upto_seq=m_peer["seq"],
            anchor_seq=m_a_dm["seq"],
            world_id="tide_town",
        )
        await _set_anchor(db, "char_a", 50)
        assert await read_bridge_invalidation_gen(db, "char_a") == 0
        assert await read_bridge_invalidation_gen(db, "char_c") == 0

        # Launch an in-flight bridge compression task for surviving peer `char_a` to confirm cancellation!
        peer_task = bridge_svc.schedule_step_compression(
            character_id="char_a",
            character_name="林小雨",
            evicted_messages=[m_a_dm],
            new_anchor_seq=50,
            active_world_id="tide_town",
            user_name="林阳",
        )
        assert peer_task is not None
        await asyncio.wait_for(hang_started.wait(), timeout=2.0)

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver", trust_env=False) as client:
            login_resp = await client.post(
                "/api/auth/login",
                json={"password": TEST_PASSWORD, "issue_token": True},
            )
            assert login_resp.status_code == 200
            headers = {"Authorization": f"Bearer {login_resp.json()['token']}"}

            del_resp = await client.delete("/api/characters/char_beta_02", headers=headers)
            assert del_resp.status_code == 200
            assert del_resp.json() == {"deleted": True, "id": "char_beta_02"}

        # 1. Deleted character B's peer messages, summary & invgen are removed.
        peer_msg_after = await db.fetchone(
            "SELECT id FROM timeline_messages WHERE id = ?",
            (m_peer["id"],),
        )
        assert peer_msg_after is None
        assert await db.get_config(bridge_summary_config_key("char_beta_02")) is None
        assert await db.get_config(bridge_invgen_config_key("char_beta_02")) is None

        # 2. Surviving peer A's stale summary is invalidated, invgen bumped 0 -> 1, and in-flight task cancelled!
        assert await db.get_config(bridge_summary_config_key("char_a")) is None
        assert await read_bridge_invalidation_gen(db, "char_a") == 1
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(peer_task, timeout=2.0)

        # 3. Unrelated character C's summary and invgen remain 100% untouched!
        c_summary = await bridge_svc.get_valid_summary(
            "char_c",
            active_world_id="tide_town",
            current_window_first_seq=m_peer["seq"] + 3,
        )
        assert c_summary is not None
        assert "陈清歌的独立摘要" in c_summary.summary
        assert await read_bridge_invalidation_gen(db, "char_c") == 0
    finally:
        await bridge_svc.shutdown()
        await db.close()


# ===========================================================================
# 22. Codex R3 P1-R3-03: Deleted room slug reused in another world stays fail-closed
# ===========================================================================


@pytest.mark.asyncio
async def test_p1_r3_03_deleted_room_slug_reused_in_other_world_fails_closed_everywhere(
    tmp_path: Path,
) -> None:
    db, settings = await _init_db(tmp_path)
    try:
        t_world_a_v1 = "2026-01-01T08:00:00.000001Z"
        t_world_a_v2 = "2026-01-02T09:00:00.000002Z"
        t_world_b = "2026-01-01T10:00:00.000003Z"

        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO worlds (id, name, badge_char, subtitle, genre_style, theme_key, created_at, updated_at)
                VALUES
                  ('world_a', '世界A', '甲', '旧世界', 'fantasy', 'warm_paper', ?, ?),
                  ('world_b', '世界B', '乙', '新世界', 'scifi', 'cyber_neon', ?, ?)
                """,
                (t_world_a_v1, t_world_a_v1, t_world_b, t_world_b),
            )
            await conn.execute(
                """
                INSERT INTO town_places (id, world_id, name, description, category, created_at)
                VALUES
                  ('place_a', 'world_a', 'A大厅区', 'A大厅', 'commercial', ?),
                  ('place_b', 'world_b', 'B大厅区', 'B大厅', 'commercial', ?)
                """,
                (t_world_a_v1, t_world_b),
            )
            await conn.execute(
                """
                INSERT INTO rooms (id, place_id, name, description, created_at)
                VALUES
                  ('lobby', 'place_a', 'A世界大厅', '旧大厅', ?),
                  ('lobby_tx', 'place_b', 'B临时大厅', '提交竞态测试房', ?)
                """,
                (t_world_a_v1, t_world_b),
            )

        timeline = TimelineService(db, settings)
        await db.set_config("active_world_id", "world_a")

        # 1. Stamped messages via append_message carry immutable world_id + world_created_at.
        m_a_stamped = await timeline.append_message(
            channel="in_person",
            room_key="room:lobby",
            room_id="lobby",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="WorldA带世界戳的lobby消息",
        )
        m_a_backstage_stamped = await timeline.append_message(
            channel="backstage",
            room_key="backstage:lobby",
            room_id="lobby",
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="WorldA带世界戳的幕后消息",
        )
        assert m_a_stamped["metadata"] == {
            "world_id": "world_a",
            "world_created_at": t_world_a_v1,
        }
        assert m_a_backstage_stamped["metadata"] == {
            "world_id": "world_a",
            "world_created_at": t_world_a_v1,
        }

        # append_message for a nonexistent world omits world_created_at cleanly.
        m_missing_world = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="未知世界标签消息",
            metadata={"world_id": "world_ghost_unregistered"},
        )
        assert m_missing_world["metadata"] == {"world_id": "world_ghost_unregistered"}

        # 2. Seed legacy untagged rows in World A's `lobby` (NO metadata.world_id):
        async with db.write_transaction() as conn:
            seq_legacy_ip = await db.next_timeline_seq(conn)
            cur = await conn.execute(
                """
                INSERT INTO timeline_messages
                  (seq, channel, room_key, room_id, sender_type, sender_id,
                   visible_char_ids_json, content, attachments_json, metadata_json, created_at)
                VALUES (?, 'in_person', 'room:lobby', 'lobby', 'user', 'user',
                        '["char_a"]', 'WorldA旧无标签lobby机密', '[]', NULL, ?)
                """,
                (seq_legacy_ip, t_world_a_v1),
            )
            legacy_ip_id = int(cur.lastrowid or 0)

            seq_legacy_bs = await db.next_timeline_seq(conn)
            cur = await conn.execute(
                """
                INSERT INTO timeline_messages
                  (seq, channel, room_key, room_id, sender_type, sender_id,
                   visible_char_ids_json, content, attachments_json, metadata_json, created_at)
                VALUES (?, 'backstage', 'backstage:lobby', 'lobby', 'character', 'char_a',
                        '["char_a"]', 'WorldA旧无标签幕后lobby机密', '[]', NULL, ?)
                """,
                (seq_legacy_bs, t_world_a_v1),
            )
            legacy_bs_id = int(cur.lastrowid or 0)

        # Delete World A's `lobby` (triggers ON DELETE SET NULL -> room_id=NULL),
        # then World B creates a brand-new room reusing the exact same ID `lobby`!
        async with db.write_transaction() as conn:
            await conn.execute("DELETE FROM rooms WHERE id = 'lobby'")
            await conn.execute(
                """
                INSERT INTO rooms (id, place_id, name, description, created_at)
                VALUES ('lobby', 'place_b', 'B世界同名大厅', '新世界复用lobby', ?)
                """,
                (t_world_b,),
            )

        orphan_ip_row = await db.fetchone(
            "SELECT room_id, room_key, metadata_json FROM timeline_messages WHERE id = ?",
            (legacy_ip_id,),
        )
        assert orphan_ip_row is not None
        assert orphan_ip_row["room_id"] is None
        assert orphan_ip_row["room_key"] == "room:lobby"
        assert orphan_ip_row["metadata_json"] is None

        # Seed a real World B message in the new `lobby` so we verify legitimate World B rows still pass.
        await db.set_config("active_world_id", "world_b")
        m_b_legit = await timeline.append_message(
            channel="in_person",
            room_key="room:lobby",
            room_id="lobby",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="WorldB合法新lobby消息",
        )

        # (A) Surviving history in World B (even with exclude_backstage=False) MUST block all World A orphans!
        hist_b = await timeline.get_visible_history_for_character(
            "char_a",
            active_world_id="world_b",
            exclude_backstage=False,
        )
        assert {m["id"] for m in hist_b} == {m_b_legit["id"]}

        # (B) Direct check_message_world_ownership & filter_messages_by_world_provenance fail closed with orphan_null_room_id!
        ok_ip, reason_ip = check_message_world_ownership(
            {"channel": "in_person", "room_key": "room:lobby", "room_id": None},
            target_world_id="world_b",
            room_world_map={"lobby": "world_b"},
        )
        assert ok_ip is False
        assert reason_ip.startswith("orphan_null_room_id:")

        ok_bs, reason_bs = check_message_world_ownership(
            {"channel": "backstage", "room_key": "backstage:lobby", "room_id": None},
            target_world_id="world_b",
            room_world_map={"lobby": "world_b"},
        )
        assert ok_bs is False
        assert reason_bs.startswith("orphan_null_room_id:")

        filtered_evicted = await filter_messages_by_world_provenance(
            db,
            [
                {"id": legacy_ip_id, "seq": seq_legacy_ip, "channel": "in_person", "room_key": "room:lobby", "room_id": None},
                {"id": legacy_bs_id, "seq": seq_legacy_bs, "channel": "backstage", "room_key": "backstage:lobby", "room_id": None},
                m_b_legit,
            ],
            "world_b",
            character_id="char_a",
            context="evicted",
        )
        assert [m["id"] for m in filtered_evicted] == [m_b_legit["id"]]

        # (C) Pre-LLM compress_evicted_messages MUST drop orphan room:lobby / backstage:lobby even though World B has room `lobby`!
        llm_pre = _StubUtilityLLM(replies=["绝不能被调用"])
        svc_pre = WindowBridgeSummaryService(db, llm_client=llm_pre)
        await _set_anchor(db, "char_a", 200)
        res_pre = await svc_pre.compress_evicted_messages(
            character_id="char_a",
            character_name="林小雨",
            evicted_messages=[
                {
                    "id": legacy_ip_id,
                    "seq": seq_legacy_ip,
                    "channel": "in_person",
                    "room_key": "room:lobby",
                    "room_id": None,
                    "visible_char_ids": ["char_a"],
                    "content": "WorldA旧无标签lobby机密",
                },
                {
                    "id": legacy_bs_id,
                    "seq": seq_legacy_bs,
                    "channel": "backstage",
                    "room_key": "backstage:lobby",
                    "room_id": None,
                    "visible_char_ids": ["char_a"],
                    "content": "WorldA旧无标签幕后lobby机密",
                },
            ],
            new_anchor_seq=200,
            active_world_id="world_b",
            user_name="林阳",
        )
        assert res_pre is None
        assert llm_pre.calls == []

        # (D) Commit-TX re-check: deleting `lobby_tx` mid-LLM AND recreating same-ID `lobby_tx` in World B MUST still discard!
        async with db.write_transaction() as conn:
            seq_tx = await db.next_timeline_seq(conn)
            cur = await conn.execute(
                """
                INSERT INTO timeline_messages
                  (seq, channel, room_key, room_id, sender_type, sender_id,
                   visible_char_ids_json, content, attachments_json, metadata_json, created_at)
                VALUES (?, 'in_person', 'room:lobby_tx', 'lobby_tx', 'user', 'user',
                        '["char_a"]', '在途删房并同名重建测试消息', '[]', NULL, ?)
                """,
                (seq_tx, t_world_b),
            )
            tx_mid = int(cur.lastrowid or 0)

        async def _delete_and_recreate_room_mid_llm(_call: dict[str, Any]) -> None:
            async with db.write_transaction() as conn:
                await conn.execute("DELETE FROM rooms WHERE id = 'lobby_tx'")
                await conn.execute(
                    """
                    INSERT INTO rooms (id, place_id, name, description, created_at)
                    VALUES ('lobby_tx', 'place_b', '重建同名大厅', '新房', ?)
                    """,
                    (utc_now_iso(),),
                )

        llm_tx = _StubUtilityLLM(replies=["同名重建房间后仍不该落盘"], on_call=_delete_and_recreate_room_mid_llm)
        svc_tx = WindowBridgeSummaryService(db, llm_client=llm_tx)
        anchor_tx = seq_tx + 10
        await _set_anchor(db, "char_a", anchor_tx)
        res_tx = await svc_tx.compress_evicted_messages(
            character_id="char_a",
            character_name="林小雨",
            evicted_messages=[
                {
                    "id": tx_mid,
                    "seq": seq_tx,
                    "channel": "in_person",
                    "room_key": "room:lobby_tx",
                    "room_id": "lobby_tx",
                    "visible_char_ids": ["char_a"],
                    "content": "在途删房并同名重建测试消息",
                }
            ],
            new_anchor_seq=anchor_tx,
            active_world_id="world_b",
            user_name="林阳",
        )
        assert res_tx is None
        assert len(llm_tx.calls) == 1
        assert await db.get_config(bridge_summary_config_key("char_a")) is None

        # (E) Stamped World A rows remain visible in original World A (even though World B reused `lobby`),
        #     but are rejected once World A is deleted and recreated with a new `created_at`!
        hist_a_v1 = await timeline.get_visible_history_for_character(
            "char_a",
            active_world_id="world_a",
            exclude_backstage=False,
        )
        assert {m["id"] for m in hist_a_v1} == {m_a_stamped["id"], m_a_backstage_stamped["id"]}

        async with db.write_transaction() as conn:
            await conn.execute("UPDATE worlds SET created_at = ? WHERE id = 'world_a'", (t_world_a_v2,))
        hist_a_v2 = await timeline.get_visible_history_for_character(
            "char_a",
            active_world_id="world_a",
            exclude_backstage=False,
        )
        assert hist_a_v2 == []
    finally:
        await db.close()


# ===========================================================================
# 23. Codex R3 P1-R3-01: Timeline scrubs cross-world & orphan reply_to quotes
# ===========================================================================


@pytest.mark.asyncio
async def test_p1_r3_01_timeline_scrubs_cross_world_and_orphan_reply_to_quotes(
    tmp_path: Path,
) -> None:
    db, settings = await _init_db(tmp_path)
    try:
        now = utc_now_iso()
        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO worlds (id, name, badge_char, subtitle, genre_style, theme_key, created_at, updated_at)
                VALUES
                  ('world_a', '世界A', '甲', '旧世界', 'fantasy', 'warm_paper', ?, ?),
                  ('world_b', '世界B', '乙', '新世界', 'scifi', 'cyber_neon', ?, ?)
                """,
                (now, now, now, now),
            )
            await conn.execute(
                """
                INSERT INTO directed_scenes
                  (scene_id, world_id, initiator_id, target_id, transport, room_id,
                   directive, status, report_status, report_policy, report_reason,
                   wake_target, payload_json, created_at, updated_at)
                VALUES
                  ('sc_a_live', 'world_a', 'char_a', 'char_beta_02', 'phone', NULL,
                   '探查A城机密', 'completed', 'sent', 'auto', '', 0, '{}', ?, ?),
                  ('sc_a_del', 'world_a', 'char_a', 'char_beta_02', 'phone', NULL,
                   '已删A城行动', 'completed', 'sent', 'auto', '', 0, '{}', ?, ?)
                """,
                (now, now, now, now),
            )

        timeline = TimelineService(db, settings)
        await db.set_config("active_world_id", "world_a")

        secret_att = [{"id": "img_secret_rep", "mime": "image/png", "filename": "secret.png"}]

        # 1. Target BEFORE anchor (out-of-window): World A directed-scene report with text + attachment.
        m_rep_out = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="WORLD_A_OUT_OF_WINDOW_SECRET_REPORT",
            attachments=secret_att,
            metadata={"directed_scene_id": "sc_a_live", "directed_report": True},
        )

        # Anchor starts at this ordinary shared DM message (so m_rep_out is strictly out-of-window!).
        m_anchor_shared = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="共享日常开场_SHARED_ANCHOR",
        )

        # 2. Target IN-WINDOW: World A directed-scene report with text + attachment.
        m_rep_in = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="WORLD_A_IN_WINDOW_SECRET_REPORT",
            attachments=secret_att,
            metadata={"directed_scene_id": "sc_a_live", "directed_report": True},
        )

        # 3. Target with DELETED directed_scene_id & NO metadata.world_id (legacy direct SQL).
        async with db.write_transaction() as conn:
            seq_rep_del = await db.next_timeline_seq(conn)
            cur = await conn.execute(
                """
                INSERT INTO timeline_messages
                  (seq, channel, room_key, room_id, sender_type, sender_id,
                   visible_char_ids_json, content, attachments_json, metadata_json, created_at)
                VALUES (?, 'phone', 'phone:dm:char_a', NULL, 'character', 'char_a',
                        '["char_a"]', 'WORLD_A_DELETED_SCENE_SECRET', ?, ?, ?)
                """,
                (
                    seq_rep_del,
                    json.dumps(secret_att),
                    json.dumps({"directed_scene_id": "sc_a_del", "directed_report": True}),
                    now,
                ),
            )
            rep_del_id = int(cur.lastrowid or 0)

        # 4. Shared DM user replies referencing all 3 World A reports + 1 legitimate shared DM message.
        m_reply_out = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="回复窗外汇报",
            reply_to_message_id=m_rep_out["id"],
        )
        m_reply_in = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="回复窗内汇报",
            reply_to_message_id=m_rep_in["id"],
        )
        m_reply_del = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="回复已删小剧场汇报",
            reply_to_message_id=rep_del_id,
        )
        m_reply_shared = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="回复普通共享私聊",
            reply_to_message_id=m_anchor_shared["id"],
        )

        # Delete sc_a_del so m_reply_del points to an orphan deleted scene!
        await db.execute_write("DELETE FROM directed_scenes WHERE scene_id = 'sc_a_del'")
        await _set_anchor(db, "char_a", m_anchor_shared["seq"])

        # Switch to World B: ALL 3 World A reply_to quotes MUST be wiped to None (excerpt & attachment flags gone),
        # while the legitimate shared DM reply_to stays intact and NO internal provenance key leaks!
        await db.set_config("active_world_id", "world_b")
        hist_b = await timeline.get_visible_history_for_character(
            "char_a",
            active_world_id="world_b",
            dry_run=True,
        )
        by_id_b = {m["id"]: m for m in hist_b}
        assert set(by_id_b.keys()) == {
            m_anchor_shared["id"],
            m_reply_out["id"],
            m_reply_in["id"],
            m_reply_del["id"],
            m_reply_shared["id"],
        }
        assert by_id_b[m_reply_out["id"]]["reply_to"] is None
        assert by_id_b[m_reply_in["id"]]["reply_to"] is None
        assert by_id_b[m_reply_del["id"]]["reply_to"] is None
        assert by_id_b[m_reply_shared["id"]]["reply_to"] is not None
        assert by_id_b[m_reply_shared["id"]]["reply_to"]["excerpt"] == "共享日常开场_SHARED_ANCHOR"
        for msg in hist_b:
            assert "_reply_to_provenance" not in msg
            serialized = json.dumps(msg, ensure_ascii=False)
            assert "WORLD_A_OUT_OF_WINDOW_SECRET_REPORT" not in serialized
            assert "WORLD_A_IN_WINDOW_SECRET_REPORT" not in serialized
            assert "WORLD_A_DELETED_SCENE_SECRET" not in serialized

        # Back in World A: live-scene quotes (both out-of-window & in-window) are preserved with attachments,
        # while the untagged deleted-scene quote remains fail-closed None!
        hist_a = await timeline.get_visible_history_for_character(
            "char_a",
            active_world_id="world_a",
            dry_run=True,
        )
        by_id_a = {m["id"]: m for m in hist_a}
        assert by_id_a[m_reply_out["id"]]["reply_to"] is not None
        assert "WORLD_A_OUT_OF_WINDOW_SECRET_REPORT" in by_id_a[m_reply_out["id"]]["reply_to"]["excerpt"]
        assert by_id_a[m_reply_out["id"]]["reply_to"]["has_attachments"] is True
        assert by_id_a[m_reply_in["id"]]["reply_to"] is not None
        assert "WORLD_A_IN_WINDOW_SECRET_REPORT" in by_id_a[m_reply_in["id"]]["reply_to"]["excerpt"]
        assert by_id_a[m_reply_del["id"]]["reply_to"] is None
        for msg in hist_a:
            assert "_reply_to_provenance" not in msg

        # Verify stepped eviction slice in World B ALSO receives scrubbed reply_to and zero internal fields!
        stepped_evicted: list[dict[str, Any]] = []
        timeline.set_window_step_callback(lambda _cid, ev, _anchor: stepped_evicted.extend(ev))
        await _seed_alternating_turns(timeline, character_id="char_a", count=10, start_index=1)
        await timeline.get_visible_history_for_character(
            "char_a",
            max_turns=3,
            active_world_id="world_b",
        )
        ev_by_id = {m["id"]: m for m in stepped_evicted}
        assert m_reply_in["id"] in ev_by_id
        assert ev_by_id[m_reply_in["id"]]["reply_to"] is None
        assert ev_by_id[m_reply_out["id"]]["reply_to"] is None
        assert all("_reply_to_provenance" not in m for m in stepped_evicted)
    finally:
        await db.close()


# ===========================================================================
# 24. Codex R3 P1-R3-04: World deletion invalidation & world_created_at incarnation guard
# ===========================================================================


@pytest.mark.asyncio
async def test_p1_r3_04_world_deletion_invalidation_and_world_created_at_incarnation_guard(
    tmp_path: Path,
) -> None:
    db, settings = await _init_db(tmp_path)
    t_world_a_v1 = "2026-02-01T10:00:00.000001Z"
    t_world_a_v2 = "2026-02-02T11:00:00.000002Z"
    t_world_a_v3 = "2026-02-03T12:00:00.000003Z"
    t_world_b = "2026-02-01T10:30:00.000004Z"

    async with db.write_transaction() as conn:
        await conn.execute(
            """
            INSERT INTO characters
              (id, name, aliases_json, short_bio, persona_text, sort_order, enabled, created_at, updated_at)
            VALUES ('char_c', '陈清歌', '["清歌"]', '图书馆管理员', '你是陈清歌。', 2, 1, ?, ?)
            """,
            (t_world_b, t_world_b),
        )
        await conn.execute(
            """
            INSERT INTO character_states
              (character_id, room_id, activity_text, mood_updated_at, updated_at)
            VALUES ('char_c', 'home_living', '在看书', ?, ?)
            """,
            (t_world_b, t_world_b),
        )
        await conn.execute(
            """
            INSERT INTO worlds (id, name, badge_char, subtitle, genre_style, theme_key, created_at, updated_at)
            VALUES
              ('world_a', '旧世界A', '甲', '第一世', 'fantasy', 'warm_paper', ?, ?),
              ('world_b', '世界B', '乙', '平行世界', 'scifi', 'cyber_neon', ?, ?)
            """,
            (t_world_a_v1, t_world_a_v1, t_world_b, t_world_b),
        )

    timeline = TimelineService(db, settings)
    hang_a_entered = asyncio.Event()
    hang_b_entered = asyncio.Event()
    release_b = asyncio.Event()

    async def _on_hang_call(call: dict[str, Any]) -> None:
        wid = (call.get("manifest") or {}).get("world_id")
        if wid == "world_a":
            hang_a_entered.set()
            await asyncio.sleep(30.0)
        elif wid == "world_b":
            hang_b_entered.set()
            await release_b.wait()

    svc_hang = WindowBridgeSummaryService(
        db,
        llm_client=_StubUtilityLLM(
            replies=["任务B完成摘要"],
            on_call=_on_hang_call,
        ),
    )

    try:
        # 1. Test `invalidate_bridge_summaries_for_world_in_conn`:
        #    deletes ONLY World A summaries, keeps World B intact, and bumps invgen (DB + mem) for all chars!
        await _seed_bridge_summary(
            db,
            character_id="char_a",
            summary="世界A中林小雨的秘密前情摘要",
            upto_seq=10,
            anchor_seq=11,
            world_id="world_a",
            world_created_at=t_world_a_v1,
        )
        await _seed_bridge_summary(
            db,
            character_id="char_beta_02",
            summary="世界A中苏晚晴的秘密前情摘要",
            upto_seq=12,
            anchor_seq=13,
            world_id="world_a",
            world_created_at=t_world_a_v1,
        )
        await _seed_bridge_summary(
            db,
            character_id="char_c",
            summary="世界B中陈清歌的独立摘要",
            upto_seq=1,
            anchor_seq=2,
            world_id="world_b",
            world_created_at=t_world_b,
        )
        mem_before = {
            cid: get_mem_invalidation_gen(cid)
            for cid in ("char_a", "char_beta_02", "char_c")
        }
        assert await read_bridge_invalidation_gen(db, "char_a") == 0
        assert await read_bridge_invalidation_gen(db, "char_beta_02") == 0
        assert await read_bridge_invalidation_gen(db, "char_c") == 0

        async with db.write_transaction() as conn:
            deleted_cids = await invalidate_bridge_summaries_for_world_in_conn(conn, "world_a")

        assert deleted_cids == ["char_a", "char_beta_02"]
        assert await db.get_config(bridge_summary_config_key("char_a")) is None
        assert await db.get_config(bridge_summary_config_key("char_beta_02")) is None
        assert await db.get_config(bridge_summary_config_key("char_c")) is not None

        for cid in ("char_a", "char_beta_02", "char_c"):
            assert await read_bridge_invalidation_gen(db, cid) == 1
            assert get_mem_invalidation_gen(cid) > mem_before[cid]

        # World B summary for char_c remains completely valid!
        c_valid = await svc_hang.get_valid_summary(
            "char_c",
            active_world_id="world_b",
            current_window_first_seq=20,
        )
        assert c_valid is not None
        assert c_valid.world_created_at == t_world_b

        # 2. Test `cancel_in_flight_for_world("world_a")`: cancels ONLY world_a tasks & bumps mem_gen!
        m_a_msg = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="触发世界A在飞压缩",
        )
        m_c_msg = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_c",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_c"],
            content="触发世界B在飞压缩",
        )
        await _set_anchor(db, "char_a", 100)
        await _set_anchor(db, "char_c", 100)

        await db.set_config("active_world_id", "world_a")
        task_a = svc_hang.schedule_step_compression(
            character_id="char_a",
            character_name="林小雨",
            evicted_messages=[m_a_msg],
            new_anchor_seq=100,
            active_world_id="world_a",
            user_name="林阳",
        )
        assert task_a is not None
        await asyncio.wait_for(hang_a_entered.wait(), timeout=2.0)

        await db.set_config("active_world_id", "world_b")
        task_b = svc_hang.schedule_step_compression(
            character_id="char_c",
            character_name="陈清歌",
            evicted_messages=[m_c_msg],
            new_anchor_seq=100,
            active_world_id="world_b",
            user_name="林阳",
        )
        assert task_b is not None
        await asyncio.wait_for(hang_b_entered.wait(), timeout=2.0)

        mem_a_before_cancel = get_mem_invalidation_gen("char_a")
        cancelled_n = svc_hang.cancel_in_flight_for_world("world_a")
        assert cancelled_n == 1
        assert get_mem_invalidation_gen("char_a") > mem_a_before_cancel
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task_a, timeout=2.0)
        assert not task_b.done()
        release_b.set()
        await asyncio.wait_for(task_b, timeout=2.0)

        # 3. Test `world_created_at` incarnation guard on `compress_evicted_messages` & `get_valid_summary`:
        await db.set_config("active_world_id", "world_a")
        llm_inc = _StubUtilityLLM(
            replies=[
                "第一世世界A的秘密前情摘要_OLD_INCARNATION",
                "第二世同名世界A的全新干净摘要_NEW_INCARNATION",
            ]
        )
        svc_inc = WindowBridgeSummaryService(db, llm_client=llm_inc)
        res_v1 = await svc_inc.compress_evicted_messages(
            character_id="char_a",
            character_name="林小雨",
            evicted_messages=[m_a_msg],
            new_anchor_seq=100,
            active_world_id="world_a",
            user_name="林阳",
        )
        assert res_v1 is not None
        assert res_v1.world_id == "world_a"
        assert res_v1.world_created_at == t_world_a_v1
        assert await load_world_created_at(db, "world_a") == t_world_a_v1

        # Valid while `worlds.created_at` still equals t_world_a_v1.
        valid_v1 = await svc_inc.get_valid_summary(
            "char_a",
            active_world_id="world_a",
            current_window_first_seq=100,
        )
        assert valid_v1 is not None
        assert valid_v1.world_created_at == t_world_a_v1

        # Recreate `world_a` with the EXACT SAME ID and a brand-new `created_at` (without deleting system_config row):
        # `get_valid_summary` MUST reject the stale incarnation summary!
        async with db.write_transaction() as conn:
            await conn.execute("DELETE FROM worlds WHERE id = 'world_a'")
        # World row missing -> rejected!
        assert (
            await svc_inc.get_valid_summary(
                "char_a",
                active_world_id="world_a",
                current_window_first_seq=100,
            )
            is None
        )

        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO worlds (id, name, badge_char, subtitle, genre_style, theme_key, created_at, updated_at)
                VALUES ('world_a', '新世界A', '甲', '第二世', 'scifi', 'cyber_neon', ?, ?)
                """,
                (t_world_a_v2, t_world_a_v2),
            )
        # Same ID but different `created_at` -> rejected!
        assert (
            await svc_inc.get_valid_summary(
                "char_a",
                active_world_id="world_a",
                current_window_first_seq=100,
            )
            is None
        )

        # Compressing a new message in recreated `world_a` MUST NOT merge old incarnation summary!
        m_a_v2_msg = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="第二世新对话",
        )
        anchor_v2 = m_a_v2_msg["seq"] + 10
        await _set_anchor(db, "char_a", anchor_v2)
        res_v2 = await svc_inc.compress_evicted_messages(
            character_id="char_a",
            character_name="林小雨",
            evicted_messages=[m_a_v2_msg],
            new_anchor_seq=anchor_v2,
            active_world_id="world_a",
            user_name="林阳",
        )
        assert res_v2 is not None
        assert res_v2.world_created_at == t_world_a_v2
        assert res_v2.revision == 1
        assert "OLD_INCARNATION" not in llm_inc.calls[1]["messages"][0]["content"]

        # 4. Mid-LLM world incarnation change (`t_world_a_v2 -> t_world_a_v3`) MUST be discarded in commit-TX!
        m_a_v3_msg = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="测试在途换世竞态",
        )
        anchor_v3 = m_a_v3_msg["seq"] + 10
        await _set_anchor(db, "char_a", anchor_v3)

        async def _reincarnate_world_mid_llm(_call: dict[str, Any]) -> None:
            await db.execute_write(
                "UPDATE worlds SET created_at = ? WHERE id = 'world_a'",
                (t_world_a_v3,),
            )

        svc_race = WindowBridgeSummaryService(
            db,
            llm_client=_StubUtilityLLM(replies=["换世竞态不该落盘"], on_call=_reincarnate_world_mid_llm),
        )
        res_race = await svc_race.compress_evicted_messages(
            character_id="char_a",
            character_name="林小雨",
            evicted_messages=[m_a_v3_msg],
            new_anchor_seq=anchor_v3,
            active_world_id="world_a",
            user_name="林阳",
        )
        assert res_race is None

        # 5. Legacy summary record missing `world_created_at` field stays backward-compatible.
        legacy_payload = {
            "character_id": "char_beta_02",
            "summary": "旧版无world_created_at字段的合法摘要",
            "upto_seq": 5,
            "anchor_seq": 6,
            "world_id": "world_b",
            "input_epoch": 0,
            "updated_at": t_world_b,
            "max_group_seq": 0,
            "revision": 1,
            "invalidation_gen": 0,
        }
        await db.set_config(bridge_summary_config_key("char_beta_02"), legacy_payload)
        legacy_valid = await svc_inc.get_valid_summary(
            "char_beta_02",
            active_world_id="world_b",
            current_window_first_seq=20,
        )
        assert legacy_valid is not None
        assert legacy_valid.world_created_at == ""
    finally:
        await svc_hang.shutdown()
        await db.close()


# ===========================================================================
# 25. Codex R4 P1-R4-01: Ordinary shared phone message classification & isolation
# ===========================================================================


@pytest.mark.asyncio
async def test_p1_r4_01_ordinary_shared_phone_with_incidental_room_id_preserved_across_worlds(
    tmp_path: Path,
) -> None:
    # 1. Direct truth-table verification for `is_ordinary_shared_phone_message`
    assert is_ordinary_shared_phone_message(channel="phone", room_key="phone:dm:char_a", metadata=None) is True
    assert is_ordinary_shared_phone_message(channel="phone", room_key="phone:dm:char_a", metadata={}) is True
    assert is_ordinary_shared_phone_message(channel="phone", room_key="phone:dm:char_a", metadata="") is True
    assert is_ordinary_shared_phone_message(channel="phone", room_key="phone:group", metadata=None) is True
    assert (
        is_ordinary_shared_phone_message(
            channel="phone",
            room_key="phone:group",
            metadata={"tv_share": {"title": "夕阳短片"}},
        )
        is True
    )
    assert (
        is_ordinary_shared_phone_message(
            channel="phone",
            room_key="phone:dm:char_a",
            metadata='{"tv_share": {"title": "夕阳短片"}}',
        )
        is True
    )
    assert (
        is_ordinary_shared_phone_message(
            channel="phone",
            room_key="phone:dm:char_a",
            metadata={"world_id": "world_a"},
        )
        is False
    )
    assert (
        is_ordinary_shared_phone_message(
            channel="phone",
            room_key="phone:dm:char_a",
            metadata='{"world_id": "world_a"}',
        )
        is False
    )
    assert (
        is_ordinary_shared_phone_message(
            channel="phone",
            room_key="phone:dm:char_a",
            metadata={"directed_scene_id": "sc_a_1", "directed_report": True},
        )
        is False
    )
    assert (
        is_ordinary_shared_phone_message(
            channel="phone",
            room_key="phone:dm:char_a",
            metadata='{"directed_scene_id": "sc_a_1"}',
        )
        is False
    )
    assert is_ordinary_shared_phone_message(channel="phone", room_key="phone:peer:sc_a_1", metadata=None) is False
    assert is_ordinary_shared_phone_message(channel="in_person", room_key="room:world_a_room", metadata=None) is False
    assert is_ordinary_shared_phone_message(channel="backstage", room_key="backstage:world_a_room", metadata=None) is False
    assert is_ordinary_shared_phone_message(channel="in_person", room_key="phone:dm:char_a", metadata=None) is False
    assert is_ordinary_shared_phone_message(channel="phone", room_key="phone:dm:char_a", metadata="{corrupt") is False

    # 2. End-to-end verification against SQLite with World A -> World B switch & room deletion
    db, settings = await _init_db(tmp_path)
    try:
        now = utc_now_iso()
        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO worlds (id, name, badge_char, subtitle, genre_style, theme_key, created_at, updated_at)
                VALUES
                  ('world_a', '世界A', '甲', 'A世界', 'slice_of_life', 'warm_paper', ?, ?),
                  ('world_b', '世界B', '乙', 'B世界', 'scifi', 'cyber_neon', ?, ?)
                """,
                (now, now, now, now),
            )
            await conn.execute(
                """
                INSERT INTO town_places (id, world_id, name, description, category, created_at)
                VALUES
                  ('place_a', 'world_a', 'A港湾', 'A世界地点', 'residential', ?),
                  ('place_b', 'world_b', 'B穹顶', 'B世界地点', 'transit', ?)
                """,
                (now, now),
            )
            await conn.execute(
                """
                INSERT INTO rooms (id, place_id, name, description, created_at)
                VALUES
                  ('world_a_room', 'place_a', 'A世界客厅', 'A房间', ?),
                  ('world_b_room', 'place_b', 'B世界甲板', 'B房间', ?)
                """,
                (now, now),
            )
            await conn.execute(
                """
                INSERT INTO directed_scenes
                  (scene_id, world_id, initiator_id, target_id, transport, room_id,
                   directive, status, report_status, report_policy, report_reason,
                   wake_target, payload_json, created_at, updated_at)
                VALUES
                  ('sc_world_a', 'world_a', 'char_a', 'char_beta_02', 'phone', NULL,
                   '向同伴打听A世界秘密', 'completed', 'sent', 'auto', '', 0, '{}', ?, ?)
                """,
                (now, now),
            )

        timeline = TimelineService(db, settings)
        await db.set_config("active_world_id", "world_a")

        # Production proactive DM shape: channel='phone', room_key='phone:dm:char_a',
        # room_id=<world_a_room>, metadata=None -> MUST NOT be stamped with world_id!
        m_proactive = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            room_id="world_a_room",
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="早上好呀，刚泡好热茶想问你睡醒没～",
            is_proactive=True,
            metadata=None,
        )
        assert m_proactive["metadata"] is None
        proactive_db_row = await db.fetchone(
            "SELECT room_id, metadata_json FROM timeline_messages WHERE id = ?",
            (m_proactive["id"],),
        )
        assert proactive_db_row is not None
        assert proactive_db_row["room_id"] == "world_a_room"
        assert proactive_db_row["metadata_json"] is None

        # Ordinary shared phone:group with non-world metadata & incidental room_id -> NO world_id added!
        m_group_shared = await timeline.append_message(
            channel="phone",
            room_key="phone:group",
            room_id="world_a_room",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a", "char_beta_02"],
            content="大家看看这个夕阳视频",
            metadata={"tv_share": {"title": "海边日落"}},
        )
        assert m_group_shared["metadata"] == {"tv_share": {"title": "海边日落"}}
        assert "world_id" not in (m_group_shared["metadata"] or {})

        # User reply quoting the proactive DM (also in phone:dm:char_a)
        m_user_reply = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="刚醒，马上来喝茶！",
            reply_to_message_id=m_proactive["id"],
        )
        assert m_user_reply["metadata"] is None

        # Same DM room_key, but with directed_scene_id -> MUST be stamped with world_a and cross-world isolated!
        m_directed_report = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            room_id="world_b_room",
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="WORLD_A_DIRECTED_REPORT_SECRET",
            metadata={"directed_scene_id": "sc_world_a", "directed_report": True},
        )
        assert (m_directed_report["metadata"] or {}).get("world_id") == "world_a"

        # phone:peer:* -> strictly world_a isolated!
        m_peer = await timeline.append_message(
            channel="phone",
            room_key="phone:peer:sc_world_a",
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a", "char_beta_02"],
            content="WORLD_A_PEER_SECRET",
        )
        assert (m_peer["metadata"] or {}).get("world_id") == "world_a"

        # Direct check_message_world_ownership in World B:
        # proactive DM with incidental world_a_room MUST pass (even when room belongs to world_a or is deleted)!
        ok_dm_b, reason_dm_b = check_message_world_ownership(
            m_proactive,
            target_world_id="world_b",
            room_world_map={"world_a_room": "world_a"},
        )
        assert ok_dm_b is True and reason_dm_b == ""

        ok_dm_auth_b, reason_dm_auth_b = check_message_world_ownership(
            {},
            target_world_id="world_b",
            room_world_map={"world_a_room": "world_a"},
            db_room_id="world_a_room",
            db_room_key="phone:dm:char_a",
            db_metadata_json=None,
            db_channel="phone",
            authoritative_db=True,
        )
        assert ok_dm_auth_b is True and reason_dm_auth_b == ""

        ok_dm_deleted_room, _ = check_message_world_ownership(
            m_proactive,
            target_world_id="world_b",
            room_world_map={},
        )
        assert ok_dm_deleted_room is True

        # Directed report & phone:peer:* MUST be rejected in World B, while allowed in World A!
        ok_rep_b, _ = check_message_world_ownership(
            m_directed_report,
            target_world_id="world_b",
            room_world_map={"world_a_room": "world_a", "world_b_room": "world_b"},
            scene_world_map={"sc_world_a": "world_a"},
        )
        assert ok_rep_b is False

        ok_rep_a, _ = check_message_world_ownership(
            m_directed_report,
            target_world_id="world_a",
            room_world_map={"world_a_room": "world_a", "world_b_room": "world_b"},
            scene_world_map={"sc_world_a": "world_a"},
        )
        assert ok_rep_a is True

        # Untracked legacy directed report (no metadata.world_id, only directed_scene_id) also rejected in World B!
        ok_legacy_rep_b, _ = check_message_world_ownership(
            {
                "channel": "phone",
                "room_key": "phone:dm:char_a",
                "room_id": None,
                "metadata": {"directed_scene_id": "sc_world_a", "directed_report": True},
            },
            target_world_id="world_b",
            room_world_map={},
            scene_world_map={"sc_world_a": "world_a"},
        )
        assert ok_legacy_rep_b is False

        # Switch active world to World B -> get_visible_history_for_character MUST preserve proactive DM,
        # shared group message, and reply_to quote to proactive DM, while blocking directed report & peer phone!
        await db.set_config("active_world_id", "world_b")
        hist_b = await timeline.get_visible_history_for_character(
            "char_a",
            active_world_id="world_b",
            dry_run=True,
        )
        by_id_b = {m["id"]: m for m in hist_b}
        assert set(by_id_b.keys()) == {
            m_proactive["id"],
            m_group_shared["id"],
            m_user_reply["id"],
        }
        assert by_id_b[m_user_reply["id"]]["reply_to"] is not None
        assert "刚泡好热茶" in by_id_b[m_user_reply["id"]]["reply_to"]["excerpt"]
        assert m_directed_report["id"] not in by_id_b
        assert m_peer["id"] not in by_id_b

        # Even after deleting world_a_room (ON DELETE SET NULL -> room_id=NULL), proactive DM stays visible in World B!
        await db.execute_write("DELETE FROM rooms WHERE id = 'world_a_room'")
        hist_b_after_del = await timeline.get_visible_history_for_character(
            "char_a",
            active_world_id="world_b",
            dry_run=True,
        )
        assert m_proactive["id"] in {m["id"] for m in hist_b_after_del}
    finally:
        await db.close()


# ===========================================================================
# 26. Codex R4 P1-R4-04: Persistent monotonic `timeline_seq_hwm` allocator
# ===========================================================================


@pytest.mark.asyncio
async def test_p1_r4_04_persistent_monotonic_timeline_seq_hwm_never_regresses(
    tmp_path: Path,
) -> None:
    assert SCHEMA_VERSION == 16
    assert TIMELINE_SEQ_HWM_CONFIG_KEY == "timeline_seq_hwm"
    assert TIMELINE_SEQ_HWM_CONFIG_KEY not in PUBLIC_CONFIG_KEYS

    db, settings = await _init_db(tmp_path)
    try:
        timeline = TimelineService(db, settings)

        # 1. Seed seq 1..4 via append_message and advance all cursor stores to 4.
        seeded = await _seed_alternating_turns(timeline, character_id="char_a", count=4, start_index=1)
        assert [m["seq"] for m in seeded] == [1, 2, 3, 4]
        assert await db.get_config(TIMELINE_SEQ_HWM_CONFIG_KEY) == 4

        await timeline.update_read_cursor("char_a", "global", 4)
        await timeline.update_read_cursor("char_a", "memory_summarized", 4)
        await _set_anchor(db, "char_a", 4)
        await db.set_config("phone_read_cursors", {"phone:dm:char_a": 4})

        # 2. Physically delete ALL timeline_messages -> MAX(seq) drops to 0,
        #    but sync_timeline_seq_hwm_in_conn & next_timeline_seq MUST stay >= 4 and yield 5!
        await db.execute_write("DELETE FROM timeline_messages")
        row_cnt = await db.fetchone("SELECT COUNT(*) AS c FROM timeline_messages")
        assert row_cnt is not None and int(row_cnt["c"]) == 0

        async with db.write_transaction() as conn:
            synced_hwm = await db.sync_timeline_seq_hwm_in_conn(conn)
            assert synced_hwm == 4
            next_seq = await db.next_timeline_seq(conn)
            assert next_seq == 5
        assert await db.get_config(TIMELINE_SEQ_HWM_CONFIG_KEY) == 5

        m_after_wipe = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="清空旧消息后的新消息，seq绝不倒退",
        )
        assert m_after_wipe["seq"] == 6 > 4

        # 3. Pre-HWM recovery: even if `timeline_seq_hwm` key did not exist yet and timeline_messages
        #    was emptied, sync_timeline_seq_hwm_in_conn recovers from phone_read_cursors,
        #    character_read_cursors, character_window_anchors, and window_bridge_summary!
        await db.execute_write("DELETE FROM timeline_messages")
        await db.execute_write(
            "DELETE FROM system_config WHERE key = ?",
            (TIMELINE_SEQ_HWM_CONFIG_KEY,),
        )
        await db.set_config("phone_read_cursors", {"phone:dm:char_a": 9, "phone:group": 6})
        async with db.write_transaction() as conn:
            assert await db.sync_timeline_seq_hwm_in_conn(conn) == 9
        assert await db.get_config(TIMELINE_SEQ_HWM_CONFIG_KEY) == 9
        m_after_phone_cursor = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="phone_read_cursors高水位恢复",
        )
        assert m_after_phone_cursor["seq"] == 10

        await db.execute_write("DELETE FROM timeline_messages")
        await db.execute_write(
            "DELETE FROM system_config WHERE key = ?",
            (TIMELINE_SEQ_HWM_CONFIG_KEY,),
        )
        await timeline.update_read_cursor("char_a", "memory_summarized", 14)
        async with db.write_transaction() as conn:
            assert await db.sync_timeline_seq_hwm_in_conn(conn) == 14
            assert await db.next_timeline_seq(conn) == 15

        await db.execute_write("DELETE FROM timeline_messages")
        await db.execute_write(
            "DELETE FROM system_config WHERE key = ?",
            (TIMELINE_SEQ_HWM_CONFIG_KEY,),
        )
        await _set_anchor(db, "char_a", 18)
        async with db.write_transaction() as conn:
            assert await db.sync_timeline_seq_hwm_in_conn(conn) == 18
            assert await db.next_timeline_seq(conn) == 19

        # 4. Persistence across full Database reconnect (simulated process restart) after deleting all messages!
        await db.execute_write("DELETE FROM timeline_messages")
    finally:
        await db.close()

    db_restarted = Database(settings.db_path)
    await db_restarted.connect()
    try:
        timeline_restarted = TimelineService(db_restarted, settings)
        m_restarted = await timeline_restarted.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="重启进程后仍单调递增",
        )
        assert m_restarted["seq"] == 20
        assert await db_restarted.get_config(TIMELINE_SEQ_HWM_CONFIG_KEY) == 20
    finally:
        await db_restarted.close()

    # 5. Minimal bare-table schema without `system_config` falls back gracefully to MAX(seq) + 1.
    bare_db = Database(tmp_path / "bare_seq.db")
    await bare_db.connect()
    try:
        async with bare_db.write_transaction() as conn:
            await conn.execute("CREATE TABLE timeline_messages (id INTEGER PRIMARY KEY, seq INTEGER NOT NULL)")
            s1 = await bare_db.next_timeline_seq(conn)
            assert s1 == 1
            await conn.execute("INSERT INTO timeline_messages (seq) VALUES (?)", (s1,))
            s2 = await bare_db.next_timeline_seq(conn)
            assert s2 == 2
    finally:
        await bare_db.close()
