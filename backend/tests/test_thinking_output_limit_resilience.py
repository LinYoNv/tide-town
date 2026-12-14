"""Targeted regression tests for thinking-model output limit resilience (Plan A, Group 1):

1. Structured memory & retrieval tasks (`summarize_character_batch`, `curate_from_correction`,
   nightly `consolidate_old_memories`, `MemoryRetriever._maybe_rewrite_strong_query`)
   omit hardcoded small `max_tokens`/`max_output_tokens` and pass `disable_thinking=True`.
2. Creative backstage & world-planning tasks (`backstage_theater`, `daily_diary`,
   `daily_diary_rewrite`, `world_ai_service._call_planner_llm`) omit hardcoded
   `max_tokens`/`max_output_tokens` without forcing `disable_thinking`, while keeping
   `_WORLD_PLAN_MAX_TOKENS` importable.
3. End-to-end real `LLMClient` (`httpx.MockTransport`) verification: when `memory_summarizer`
   route `params_json` manually sets `{"max_tokens": 1200}` (or `max_output_tokens`) and
   attempt 1 returns empty content with non-empty reasoning (simulating thinking-token
   exhaustion), both `summarize_character_batch` and `curate_from_correction` log a structured
   WARNING and strip `max_tokens`/`max_output_tokens` completely from the attempt-2 HTTP body,
   then successfully persist to SQLite.
4. Contrast check: non-empty invalid JSON on attempt 1 keeps user route `max_tokens` intact.
"""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import pytest

from app.config import Settings
from app.db.crypto import SecretManager
from app.db.database import Database, utc_now_iso
from app.db.migrations import run_migrations
from app.llm.client import LLMClient
from app.llm.wire_inspector import WireInspector
from app.memory.classifier import tokenize_zh
from app.memory.lifecycle import consolidate_old_memories
from app.memory.retriever import MemoryRetriever
from app.memory.summarizer import MemorySummarizer
from app.world.backstage_service import BackstageService
from app.world.state_service import StateService
from app.world.world_ai_service import _WORLD_PLAN_MAX_TOKENS, _call_planner_llm

TZ = ZoneInfo("Asia/Shanghai")
TEST_PASSWORD = "ThinkingLimitTestPass!1"


@dataclass
class _StubResult:
    content: str
    thought_content: str = ""
    raw_reasoning: str = ""
    trace_id: str = "trace_stub"
    provider_id: str = "prov_stub"
    model_id: str = "model_stub"


class _RecordingLLMStub:
    """[STUB: LLM] Deterministic async LLM double capturing params for every call."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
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
        cancel_event: asyncio.Event | None = None,
        allow_fallback: bool = True,
    ) -> _StubResult:
        idx = len(self.calls)
        self.calls.append(
            {
                "purpose": purpose,
                "system_prompt": system_prompt,
                "messages": [dict(m) for m in messages],
                "manifest": manifest,
                "character_id": character_id,
                "params": dict(params) if params is not None else None,
                "allow_fallback": allow_fallback,
            }
        )
        content = self._responses[idx] if idx < len(self._responses) else "{}"
        return _StubResult(content=content, trace_id=f"stub_tr_{idx + 1}")


class _RecordingWSHub:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    async def broadcast(self, event_type: str, payload: dict[str, Any]) -> None:
        self.events.append((event_type, payload))


def _sse_openai_chat(*, content: str = "", reasoning: str = "", finish_reason: str = "stop") -> bytes:
    chunks: list[str] = []
    if reasoning:
        chunks.append(
            "data: "
            + json.dumps(
                {"choices": [{"delta": {"reasoning_content": reasoning}, "finish_reason": None}]},
                ensure_ascii=False,
            )
            + "\n\n"
        )
    if content:
        chunks.append(
            "data: "
            + json.dumps(
                {"choices": [{"delta": {"content": content}, "finish_reason": None}]},
                ensure_ascii=False,
            )
            + "\n\n"
        )
    chunks.append(
        "data: "
        + json.dumps(
            {
                "choices": [{"delta": {}, "finish_reason": finish_reason}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 1200 if not content else 180, "total_tokens": 1300},
            },
            ensure_ascii=False,
        )
        + "\n\n"
    )
    chunks.append("data: [DONE]\n\n")
    return "".join(chunks).encode("utf-8")


def _sse_openai_responses(*, content: str = "", reasoning: str = "") -> bytes:
    chunks: list[str] = []
    if reasoning:
        chunks.append(
            "event: response.reasoning_text.delta\n"
            + "data: "
            + json.dumps({"type": "response.reasoning_text.delta", "delta": reasoning}, ensure_ascii=False)
            + "\n\n"
        )
    if content:
        chunks.append(
            "event: response.output_text.delta\n"
            + "data: "
            + json.dumps({"type": "response.output_text.delta", "delta": content}, ensure_ascii=False)
            + "\n\n"
        )
    chunks.append(
        "event: response.completed\n"
        + "data: "
        + json.dumps(
            {
                "type": "response.completed",
                "response": {
                    "usage": {
                        "input_tokens": 100,
                        "output_tokens": 1200 if not content else 180,
                        "total_tokens": 1300,
                    }
                },
            },
            ensure_ascii=False,
        )
        + "\n\n"
    )
    return "".join(chunks).encode("utf-8")


def _sse_gemini_native(*, content: str = "", reasoning: str = "") -> bytes:
    parts: list[dict[str, Any]] = []
    if reasoning:
        parts.append({"text": reasoning, "thought": True})
    if content:
        parts.append({"text": content})
    payload = {
        "candidates": [{"content": {"role": "model", "parts": parts}, "finishReason": "MAX_TOKENS" if not content else "STOP"}],
        "usageMetadata": {
            "promptTokenCount": 100,
            "candidatesTokenCount": 1200 if not content else 180,
            "totalTokenCount": 1300,
        },
    }
    return ("data: " + json.dumps(payload, ensure_ascii=False) + "\n\n").encode("utf-8")


async def _init_base_db(tmp_path: Path, *, name: str = "data") -> tuple[Settings, Database]:
    settings = Settings(data_dir=tmp_path / name, admin_password=TEST_PASSWORD)
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    await run_migrations(db)

    now_iso = utc_now_iso()
    async with db.write_transaction() as conn:
        for cid, cname, bio, room_id, order in (
            ("char_alpha", "测试角色甲", "喜欢喝热茶的室友", "home_living", 0),
            ("char_beta", "测试角色乙", "喜欢素描的室友", "home_living", 1),
            ("char_gamma", "测试角色丙", "喜欢种绿植的室友", "home_living", 2),
        ):
            await conn.execute(
                """
                INSERT INTO characters (
                  id, name, short_bio, persona_text, default_routine_json,
                  sort_order, enabled, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, '{"wake_hour":7,"sleep_hour":23}', ?, 1, ?, ?)
                """,
                (cid, cname, bio, f"{cname}的人设设定", order, now_iso, now_iso),
            )
            await conn.execute(
                """
                INSERT INTO character_states (
                  character_id, room_id, activity_text, sleep_state, energy,
                  mood_joy, mood_updated_at, updated_at
                )
                VALUES (?, ?, '在客厅休息', 'awake', 78, 7.2, ?, ?)
                """,
                (cid, room_id, now_iso, now_iso),
            )
    return settings, db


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
    created_at_utc: datetime | None = None,
) -> int:
    ts = (created_at_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    ts_iso = ts.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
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


async def _insert_memory(
    db: Database,
    *,
    character_id: str,
    content: str,
    tier: str = "episodic",
    durability: str = "normal",
    importance: float = 0.3,
    topics: list[str] | None = None,
    source_ids: list[int] | None = None,
    created_at: str | None = None,
) -> int:
    ts_iso = created_at or utc_now_iso()
    return await db.execute_write(
        """
        INSERT INTO memories (
          character_id, tier, atom_type, durability, imprint_level, diary_date,
          subject, polarity, content, evidence_excerpt, tokenized_content,
          topics_json, importance, salience, reinforcement_count, mention_policy,
          source_msg_ids_json, status, created_at, updated_at
        )
        VALUES (?, ?, 'preference', ?, 'normal', NULL,
                '测试用户', 'affirm', ?, NULL, ?,
                ?, ?, ?, 0, 'direct',
                ?, 'active', ?, ?)
        """,
        (
            character_id,
            tier,
            durability,
            content,
            tokenize_zh(content),
            json.dumps(topics or [], ensure_ascii=False),
            importance,
            importance,
            json.dumps(source_ids or []),
            ts_iso,
            ts_iso,
        ),
    )


async def _seed_24h_slots(db: Database, character_id: str, local_date: str) -> None:
    now_iso = utc_now_iso()
    async with db.write_transaction() as conn:
        for h in range(24):
            if h == 10:
                rid, act, status, receipt = "home_living", "一起泡桂花乌龙茶", "completed", "确认喝完了桂花乌龙茶"
            elif h == 15:
                rid, act, status, receipt = "bookstore_reading", "去书店看新画册", "planned", None
            else:
                rid, act, status, receipt = "home_living", "在客厅安静休息", "planned", None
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


# ---------------------------------------------------------------------------
# 1. Memory summarizer, curator, nightly consolidation & retriever query rewrite
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_memory_and_retrieval_tasks_omit_max_tokens_and_disable_thinking(tmp_path: Path) -> None:
    """[STUB: LLM] Verify all 4 memory/retrieval LLM calls omit max_tokens/max_output_tokens
    and pass disable_thinking=True.
    """
    settings, db = await _init_base_db(tmp_path, name="mem_params")
    try:
        # 1a. summarize_character_batch
        msg_id = await _insert_timeline_msg(
            db,
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_alpha"],
            content="我最近很喜欢喝无糖焙茶拿铁。",
        )
        sum_llm = _RecordingLLMStub(
            [
                json.dumps(
                    {
                        "key_facts": [
                            {
                                "subject": "测试用户",
                                "polarity": "affirm",
                                "content": "测试用户最近很喜欢喝无糖焙茶拿铁。",
                                "atom_type": "preference",
                                "evidence_excerpt": None,
                                "importance": 0.72,
                                "mention_policy": "direct",
                                "event_time": None,
                                "topics": ["饮品", "焙茶拿铁"],
                            }
                        ]
                    },
                    ensure_ascii=False,
                )
            ]
        )
        summarizer = MemorySummarizer(db=db, settings=settings, llm_client=sum_llm)
        sum_res = await summarizer.summarize_character_batch("char_alpha", force=True)
        assert sum_res["ok"] is True
        assert sum_res["created_count"] == 1
        assert len(sum_llm.calls) == 1
        sum_params = sum_llm.calls[0]["params"]
        assert isinstance(sum_params, dict)
        assert "max_tokens" not in sum_params
        assert "max_output_tokens" not in sum_params
        assert sum_params.get("disable_thinking") is True
        assert sum_params.get("temperature") == 0.2

        # 1b. curate_from_correction
        target_mem_id = sum_res["created_ids"][0]
        cur_llm = _RecordingLLMStub(
            [
                json.dumps(
                    {
                        "should_mutate": True,
                        "summary": "已更新饮品偏好",
                        "operations": [
                            {
                                "action": "supersede",
                                "target_memory_id": target_mem_id,
                                "new_content": "测试用户现在改喝热茉莉花茶，不再喝焙茶拿铁。",
                                "polarity": "affirm",
                                "atom_type": "preference",
                                "importance": 0.8,
                                "mention_policy": "direct",
                                "feedback_tag": "corrected",
                            }
                        ],
                    },
                    ensure_ascii=False,
                )
            ]
        )
        curator = MemorySummarizer(db=db, settings=settings, llm_client=cur_llm)
        cur_res = await curator.curate_from_correction("char_alpha", "我现在不喝焙茶拿铁了，改喝热茉莉花茶")
        assert cur_res["ok"] is True
        assert cur_res["mutated"] is True
        assert len(cur_llm.calls) == 1
        cur_params = cur_llm.calls[0]["params"]
        assert isinstance(cur_params, dict)
        assert "max_tokens" not in cur_params
        assert "max_output_tokens" not in cur_params
        assert cur_params.get("disable_thinking") is True
        assert cur_params.get("temperature") == 0.1

        # 1c. nightly lifecycle consolidate_old_memories
        old_iso = (datetime.now(timezone.utc) - timedelta(days=45)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        await _insert_memory(
            db,
            character_id="char_beta",
            content="早上烤了全麦吐司配温牛奶。",
            tier="episodic",
            durability="normal",
            importance=0.30,
            topics=["早餐"],
            source_ids=[101],
            created_at=old_iso,
        )
        await _insert_memory(
            db,
            character_id="char_beta",
            content="早起又烤了吐司喝了热牛奶。",
            tier="episodic",
            durability="short",
            importance=0.32,
            topics=["早餐"],
            source_ids=[102],
            created_at=old_iso,
        )
        life_llm = _RecordingLLMStub(
            [
                json.dumps(
                    {
                        "content": "那段时间经常早起烤全麦吐司配温牛奶，节奏很平淡舒心。",
                        "topics": ["早餐", "吐司"],
                        "importance": 0.42,
                    },
                    ensure_ascii=False,
                )
            ]
        )
        life_res = await consolidate_old_memories(db, life_llm, "char_beta")
        assert life_res["clusters_consolidated"] == 1
        assert len(life_llm.calls) == 1
        life_params = life_llm.calls[0]["params"]
        assert isinstance(life_params, dict)
        assert "max_tokens" not in life_params
        assert "max_output_tokens" not in life_params
        assert life_params.get("disable_thinking") is True
        assert life_params.get("temperature") == 0.2

        # 1d. MemoryRetriever._maybe_rewrite_strong_query
        ret_llm = _RecordingLLMStub(["焙茶 拿铁 茉莉花茶"])
        retriever = MemoryRetriever(db=db, settings=settings, llm_client=ret_llm)
        rewritten = await retriever._maybe_rewrite_strong_query("char_alpha", "你还记得我之前喜欢喝什么茶吗？")
        assert rewritten == "焙茶 拿铁 茉莉花茶"
        assert len(ret_llm.calls) == 1
        ret_params = ret_llm.calls[0]["params"]
        assert isinstance(ret_params, dict)
        assert "max_tokens" not in ret_params
        assert "max_output_tokens" not in ret_params
        assert ret_params.get("disable_thinking") is True
        assert ret_params.get("temperature") == 0.0
        assert ret_params.get("timeout_s") == 2.8
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 2. Backstage theater, diary draft + rewrite & world planner
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_backstage_theater_diary_and_world_planner_omit_max_tokens(tmp_path: Path) -> None:
    """[STUB: LLM] Verify creative backstage tasks (2-char & 3-char theater, diary draft +
    QA rewrite) and world planner omit max_tokens/max_output_tokens without forcing
    disable_thinking, while preserving temperature and backward-compatible constants.
    """
    settings, db = await _init_base_db(tmp_path, name="backstage_world_params")
    try:
        state_service = StateService(db=db, settings=settings)
        ws_hub = _RecordingWSHub()
        now_dt = datetime(2026, 12, 10, 15, 0, tzinfo=TZ)

        # Ensure user has been idle >= 60 minutes for backstage theater preconditions
        await _insert_timeline_msg(
            db,
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_alpha", "char_beta", "char_gamma"],
            content="我先出去办点事",
            created_at_utc=(now_dt - timedelta(minutes=90)).astimezone(timezone.utc),
        )

        # 2a. Backstage theater with 3 participants, then 2 participants
        bs_llm = _RecordingLLMStub(
            [
                json.dumps(
                    {
                        "turns": [
                            {"speaker_id": "char_alpha", "content": "这壶热茶刚泡好，窗外风挺凉的。"},
                            {"speaker_id": "char_beta", "content": "正好我刚收好画本，来一杯暖暖手。"},
                            {"speaker_id": "char_gamma", "content": "顺便帮阳台的绿植也添点水吧。"},
                        ]
                    },
                    ensure_ascii=False,
                ),
                json.dumps(
                    {
                        "turns": [
                            {"speaker_id": "char_alpha", "content": "午后光线不错，客厅安静下来真舒服。"},
                            {"speaker_id": "char_beta", "content": "嗯，我打算把刚才的草图再细化几笔。"},
                        ]
                    },
                    ensure_ascii=False,
                ),
            ]
        )
        svc = BackstageService(
            db=db,
            settings=settings,
            llm_client=bs_llm,
            state_service=state_service,
            ws_hub=ws_hub,
        )
        res_3 = await svc.maybe_run_backstage_theater(now=now_dt)
        assert res_3["triggered"] is True
        assert res_3["turn_count"] == 3

        # Move char_gamma out so only 2 participants share home_living (advance 2h past same-hour cooldown)
        await db.execute_write("UPDATE character_states SET room_id = 'cafe_window' WHERE character_id = 'char_gamma'")
        res_2 = await svc.maybe_run_backstage_theater(now=now_dt + timedelta(hours=2))
        assert res_2["triggered"] is True
        assert res_2["turn_count"] == 2

        assert len(bs_llm.calls) == 2
        for call in bs_llm.calls:
            params = call["params"]
            assert isinstance(params, dict)
            assert "max_tokens" not in params
            assert "max_output_tokens" not in params
            assert "disable_thinking" not in params
            assert params.get("temperature") == 0.75

        # 2b. Daily diary draft (QA fail on attempt 1 -> triggers rewrite attempt 2)
        today = "2026-12-10"
        await _seed_24h_slots(db, "char_alpha", today)
        diary_llm = _RecordingLLMStub(
            [
                # Draft 1 intentionally leaks internal metric field `mood_joy` so QA triggers rewrite!
                "今天在客厅泡了桂花乌龙茶，感觉 mood_joy=7.2 心情很放松，晚上早点休息。",
                # Draft 2 passes anti-hallucination QA cleanly
                (
                    "今天上午在客厅泡了桂花乌龙茶，暖暖的茶香让人踏实下来。"
                    "下午本来打算去书店看新画册，但没来得及去成，留到改天再去慢慢翻吧。"
                ),
            ]
        )
        diary_svc = BackstageService(
            db=db,
            settings=settings,
            llm_client=diary_llm,
            state_service=state_service,
            ws_hub=ws_hub,
        )
        diary_res = await diary_svc.generate_daily_diary(
            "char_alpha",
            local_date=today,
            now=datetime(2026, 12, 10, 22, 30, tzinfo=TZ),
        )
        assert diary_res["created"] is True
        assert diary_res["rewritten"] is True
        assert diary_res["degraded"] is False
        assert len(diary_llm.calls) == 2

        draft1_params = diary_llm.calls[0]["params"]
        draft2_params = diary_llm.calls[1]["params"]
        for p, expected_temp in ((draft1_params, 0.6), (draft2_params, 0.5)):
            assert isinstance(p, dict)
            assert "max_tokens" not in p
            assert "max_output_tokens" not in p
            assert "disable_thinking" not in p
            assert p.get("temperature") == expected_temp

        # 2c. World planner omits hardcoded max_tokens while keeping _WORLD_PLAN_MAX_TOKENS importable
        assert _WORLD_PLAN_MAX_TOKENS == 3500
        world_llm = _RecordingLLMStub(['{"world_id": "test_world"}'])
        _res, used_purpose = await _call_planner_llm(
            world_llm,
            system_prompt="plan world",
            messages=[{"role": "user", "content": "海边灯塔小镇"}],
            manifest={"source": "world_planner"},
        )
        assert used_purpose == "utility_default"
        assert len(world_llm.calls) == 1
        world_params = world_llm.calls[0]["params"]
        assert isinstance(world_params, dict)
        assert "max_tokens" not in world_params
        assert "max_output_tokens" not in world_params
        assert "disable_thinking" not in world_params
        assert world_params.get("temperature") == 0.7
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 3. End-to-end real LLMClient + MockTransport thinking-truncation fallback
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("protocol", "route_params_json", "initial_cap_getter", "sse_builder"),
    [
        (
            "openai_chat",
            {"max_tokens": 1200},
            lambda body: body.get("max_tokens"),
            lambda content, reasoning: _sse_openai_chat(
                content=content,
                reasoning=reasoning,
                finish_reason="length" if not content else "stop",
            ),
        ),
        (
            "openai_responses",
            {"max_tokens": 1200, "max_output_tokens": 1200},
            lambda body: body.get("max_output_tokens"),
            lambda content, reasoning: _sse_openai_responses(content=content, reasoning=reasoning),
        ),
        (
            "gemini_native",
            {"max_tokens": 1200},
            lambda body: (body.get("generationConfig") or {}).get("maxOutputTokens"),
            lambda content, reasoning: _sse_gemini_native(content=content, reasoning=reasoning),
        ),
    ],
)
async def test_summarizer_and_curator_e2e_real_llm_client_clears_route_max_tokens_on_thinking_truncation(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    protocol: str,
    route_params_json: dict[str, Any],
    initial_cap_getter: Any,
    sse_builder: Any,
) -> None:
    """[STUB: HTTP upstream via httpx.MockTransport] End-to-end real LLMClient test:
    When `memory_summarizer` route has `params_json={"max_tokens": 1200}` and attempt 1
    returns empty content + non-empty reasoning (thinking exhausted the cap), both
    `summarize_character_batch` and `curate_from_correction` must:
    1. Log a WARNING noting empty content / reasoning / possible route max_tokens truncation;
    2. Strip BOTH `max_tokens` and `max_output_tokens` from the attempt-2 HTTP body;
    3. Succeed on attempt 2 and persist the resulting memory state to SQLite.
    """
    settings, db = await _init_base_db(tmp_path, name=f"e2e_{protocol}")
    secrets = SecretManager(settings.secret_path)
    wire = WireInspector(db=db, settings=settings)
    now_iso = utc_now_iso()

    async with db.write_transaction() as conn:
        await conn.execute(
            """
            INSERT INTO providers (
              id, name, protocol, base_url, api_key_enc, is_aether_tunnel,
              models_json, enabled, created_at, updated_at
            )
            VALUES ('prov_think', 'Thinking Test Provider', ?, 'http://thinking-upstream.test/v1', ?, 0, '["think-reasoner"]', 1, ?, ?)
            """,
            (protocol, secrets.encrypt("sk-dummy-thinking-test"), now_iso, now_iso),
        )
        await conn.execute(
            """
            UPDATE model_routes
            SET provider_id = 'prov_think',
                model_id = 'think-reasoner',
                params_json = ?,
                updated_at = ?
            WHERE purpose = 'memory_summarizer'
            """,
            (json.dumps(route_params_json, ensure_ascii=False), now_iso),
        )

    msg_id = await _insert_timeline_msg(
        db,
        channel="in_person",
        room_key="room:home_living",
        room_id="home_living",
        sender_type="user",
        sender_id="user",
        visible_char_ids=["char_alpha"],
        content="以后请记住，我平时最爱吃海盐焦糖可颂。",
    )

    recorded_bodies: list[dict[str, Any]] = []
    queued_responses: list[bytes] = [
        # Summarizer attempt 1: thinking consumed all 1200 tokens -> content="", raw_reasoning non-empty
        sse_builder("", "让我先仔细分析对话里的长期偏好与极性……（思考耗尽输出上限）"),
        # Summarizer attempt 2: cap cleared -> valid JSON output
        sse_builder(
            json.dumps(
                {
                    "key_facts": [
                        {
                            "subject": "测试用户",
                            "polarity": "affirm",
                            "content": "测试用户平时最爱吃海盐焦糖可颂。",
                            "atom_type": "preference",
                            "evidence_excerpt": None,
                            "importance": 0.82,
                            "mention_policy": "direct",
                            "event_time": None,
                            "topics": ["甜点", "可颂"],
                        }
                    ]
                },
                ensure_ascii=False,
            ),
            "",
        ),
    ]

    def _mock_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        # Internal flag must never leak to wire body
        assert "disable_thinking" not in body
        recorded_bodies.append(body)
        payload = queued_responses.pop(0)
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=payload,
        )

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(_mock_handler))
    llm_client = LLMClient(
        db=db,
        secrets=secrets,
        wire_inspector=wire,
        settings=settings,
        http_client=http_client,
        owns_http_client=True,
    )

    try:
        summarizer = MemorySummarizer(db=db, settings=settings, llm_client=llm_client)

        # --- Part A: summarize_character_batch ---
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="app.memory.summarizer"):
            sum_res = await summarizer.summarize_character_batch("char_alpha", force=True)

        assert sum_res["ok"] is True
        assert sum_res["retries"] == 1
        assert sum_res["created_count"] == 1
        assert len(recorded_bodies) == 2

        # Attempt 1 honored manual route params_json cap
        assert initial_cap_getter(recorded_bodies[0]) == 1200
        # Attempt 2 MUST completely omit max_tokens, max_output_tokens & Gemini maxOutputTokens
        assert "max_tokens" not in recorded_bodies[1]
        assert "max_output_tokens" not in recorded_bodies[1]
        assert "maxOutputTokens" not in (recorded_bodies[1].get("generationConfig") or {})

        # Structured WARNING logged for empty content with reasoning trace
        assert any(
            rec.levelno == logging.WARNING
            and "empty content" in rec.message
            and "has_reasoning=True" in rec.message
            and "max_tokens" in rec.message
            for rec in caplog.records
        )

        # Verify SQLite persistence & cursor advancement
        created_mem_id = sum_res["created_ids"][0]
        mem_row = await db.fetchone("SELECT * FROM memories WHERE id = ?", (created_mem_id,))
        assert mem_row is not None
        assert mem_row["status"] == "active"
        assert "海盐焦糖可颂" in mem_row["content"]

        cursor_row = await db.fetchone(
            "SELECT last_seen_seq FROM character_read_cursors WHERE character_id = 'char_alpha' AND scope_key = 'memory_summarized'"
        )
        assert cursor_row is not None and int(cursor_row["last_seen_seq"]) >= 1

        # --- Part B: curate_from_correction ---
        recorded_bodies.clear()
        queued_responses.extend(
            [
                # Curator attempt 1: empty content + non-empty reasoning
                sse_builder("", "思考该用 supersede 还是 set_policy……（思考耗尽 1200 上限）"),
                # Curator attempt 2: cap cleared -> valid supersede JSON
                sse_builder(
                    json.dumps(
                        {
                            "should_mutate": True,
                            "summary": "更新甜点偏好为肉桂卷",
                            "operations": [
                                {
                                    "action": "supersede",
                                    "target_memory_id": created_mem_id,
                                    "new_content": "测试用户现在最喜欢吃现烤肉桂卷。",
                                    "polarity": "affirm",
                                    "atom_type": "preference",
                                    "importance": 0.85,
                                    "mention_policy": "direct",
                                    "feedback_tag": "corrected",
                                }
                            ],
                        },
                        ensure_ascii=False,
                    ),
                    "",
                ),
            ]
        )

        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="app.memory.summarizer"):
            cur_res = await summarizer.curate_from_correction(
                "char_alpha",
                "别再记海盐焦糖可颂了，我现在最爱吃现烤肉桂卷",
            )

        assert cur_res["ok"] is True
        assert cur_res["mutated"] is True
        assert len(recorded_bodies) == 2

        # Attempt 1 honored manual route params_json cap
        assert initial_cap_getter(recorded_bodies[0]) == 1200
        # Attempt 2 MUST completely omit max_tokens, max_output_tokens & Gemini maxOutputTokens
        assert "max_tokens" not in recorded_bodies[1]
        assert "max_output_tokens" not in recorded_bodies[1]
        assert "maxOutputTokens" not in (recorded_bodies[1].get("generationConfig") or {})

        assert any(
            rec.levelno == logging.WARNING
            and "empty content" in rec.message
            and "has_reasoning=True" in rec.message
            and "max_tokens" in rec.message
            for rec in caplog.records
        )

        # Verify SQLite persistence: old memory superseded, new memory active
        old_row = await db.fetchone("SELECT status FROM memories WHERE id = ?", (created_mem_id,))
        assert old_row is not None and old_row["status"] == "superseded"
        new_rows = await db.fetchall(
            "SELECT content, status FROM memories WHERE character_id = 'char_alpha' AND status = 'active'"
        )
        assert any("现烤肉桂卷" in str(r["content"]) for r in new_rows)
    finally:
        await llm_client.aclose()
        await db.close()


# ---------------------------------------------------------------------------
# 4. Contrast test: non-empty malformed JSON preserves manual route max_tokens
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_summarizer_non_empty_invalid_json_retry_preserves_route_max_tokens(tmp_path: Path) -> None:
    """[STUB: HTTP upstream via httpx.MockTransport] Contrast check: when attempt 1 returns
    non-empty invalid JSON (NOT empty thinking truncation), retry preserves manual route max_tokens.
    """
    settings, db = await _init_base_db(tmp_path, name="e2e_non_empty_retry")
    secrets = SecretManager(settings.secret_path)
    wire = WireInspector(db=db, settings=settings)
    now_iso = utc_now_iso()

    async with db.write_transaction() as conn:
        await conn.execute(
            """
            INSERT INTO providers (
              id, name, protocol, base_url, api_key_enc, is_aether_tunnel,
              models_json, enabled, created_at, updated_at
            )
            VALUES ('prov_chat', 'Chat Provider', 'openai_chat', 'http://chat-upstream.test/v1', ?, 0, '["fast-chat"]', 1, ?, ?)
            """,
            (secrets.encrypt("sk-dummy-chat-test"), now_iso, now_iso),
        )
        await conn.execute(
            """
            UPDATE model_routes
            SET provider_id = 'prov_chat',
                model_id = 'fast-chat',
                params_json = '{"max_tokens": 1200}',
                updated_at = ?
            WHERE purpose = 'memory_summarizer'
            """,
            (now_iso,),
        )

    msg_id = await _insert_timeline_msg(
        db,
        channel="in_person",
        room_key="room:home_living",
        room_id="home_living",
        sender_type="user",
        sender_id="user",
        visible_char_ids=["char_alpha"],
        content="我周末习惯去公园慢跑半小时。",
    )

    recorded_bodies: list[dict[str, Any]] = []
    queued = [
        _sse_openai_chat(content="{not valid json"),
        _sse_openai_chat(
            content=json.dumps(
                {
                    "key_facts": [
                        {
                            "subject": "测试用户",
                            "polarity": "affirm",
                            "content": "测试用户周末习惯去公园慢跑半小时。",
                            "atom_type": "factual",
                            "evidence_excerpt": None,
                            "importance": 0.7,
                            "mention_policy": "direct",
                            "event_time": None,
                            "topics": ["运动", "慢跑"],
                        }
                    ]
                },
                ensure_ascii=False,
            )
        ),
    ]

    def _handler(request: httpx.Request) -> httpx.Response:
        recorded_bodies.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=queued.pop(0))

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
    llm_client = LLMClient(
        db=db,
        secrets=secrets,
        wire_inspector=wire,
        settings=settings,
        http_client=http_client,
        owns_http_client=True,
    )
    try:
        summarizer = MemorySummarizer(db=db, settings=settings, llm_client=llm_client)
        res = await summarizer.summarize_character_batch("char_alpha", force=True)
        assert res["ok"] is True
        assert res["retries"] == 1
        assert res["created_count"] == 1
        assert len(recorded_bodies) == 2
        assert recorded_bodies[0].get("max_tokens") == 1200
        assert recorded_bodies[1].get("max_tokens") == 1200
    finally:
        await llm_client.aclose()
        await db.close()
