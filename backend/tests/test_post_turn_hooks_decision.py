"""Unit tests for Wave 2 Post-Turn Five-Hook Decision Model Integration.

Covers:
1. ScheduleService Gate 1.5:
   - `pre_decision` dataclass & dict rejection -> skips Gate 2 & generative LLM (`decision_no_revision`).
   - `pre_decision` pass with `revision_timing="future"` -> injects prior hint & allows Gate 2 revision.
   - `pre_decision` outfit-only pass (`should_revise_schedule=False, should_revise_outfit=True`) -> passes to Gate 2.
   - Standalone `decision_client` Gate 1.5 reject / pass / unconfigured route / timeout fail-open.
2. Wardrobe AI (`process_chat_outfit_turn`):
   - Text branch passes `params={"disable_thinking": True}` even without decision model.
   - `pre_decision` (dataclass & dict) rejects non-change text turn (`decision_no_outfit_change`, 0 LLM calls).
   - Standalone `decision_client` Gate 1.5 reject & fail-open on error.
   - Single-character high-confidence (`>= 0.80`) direct switch via `wear_outfit` + WS `outfit.updated` (0 LLM calls).
   - Direct-switch guards: rejects accessory item, foreign item, archived item, confidence `< 0.80`,
     `is_plain_switch=False`, `has_text_gift=True`, and multi-character rooms (falls back to text LLM).
   - Image turns (direct attachment) ALWAYS bypass Gate 1.5 and route to VLM `_complete_with_vision_fallback`.
3. Chat Image (`chat_image.py`):
   - 0ms local negation guard blocks explicit refusal phrases -> `(None, "negated")`.
   - Clause-scoped negation preserves positive image requests in neighboring clauses & non-image phrases.
   - `apply_post_turn_image_decision` pass-through (None), reject (`decision_rejected`), confirm (`decision_confirmed`),
     invalid `image_mode` fallback, and dict compatibility.
   - `resolve_chat_image_target(..., preferred_target_char_id=...)` honors valid replier & `"group_scene"`
     when unaddressed/unquoted, while explicit mention, quote (`reply_to`), and invalid IDs follow strict priority.
4. StateService (`state_service.py`):
   - `StateService(..., decision_client=...)` backward compatibility.
   - 0ms `code_or_error` zero-harm invariant NEVER overridden by `pre_emotion` (even strong negative).
   - New `playful_teasing` category gives gentle positive joy (+0.35 * intensity) with zero anger/sorrow harm.
   - Intensity scaling (`mild=0.6`, `moderate=1.0`, `strong=1.35`) with strict `MAX_MOOD_DELTA=1.5` and `[1.0, 10.0]` clamps.
   - Invalid `pre_emotion` category & `pre_emotion=None` seamlessly fall back to local `classify_emotion_target`.
5. MemorySummarizer (`summarizer.py`):
   - `curate_from_correction(..., pre_decision=...)` short-circuits when `needs_curation=False` (dataclass & dict)
     with exact `should_mutate=False` return shape and 0 LLM calls.
   - Passes through to `memory_summarizer` LLM when `needs_curation=True` or `pre_decision=None`.
"""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from app.config import Settings
from app.db.database import Database, utc_now_iso
from app.db.migrations import run_migrations
from app.image_gen.chat_image import (
    apply_post_turn_image_decision,
    detect_chat_image_intent,
    resolve_chat_image_target,
)
from app.llm.client import LLMResult
from app.llm.decision_client import DecisionAnswer, DecisionResult
from app.memory.summarizer import MemorySummarizer
from app.world.schedule_service import ScheduleService
from app.world.state_service import MAX_MOOD_DELTA, MOOD_BASELINE, StateService
from app.world.wardrobe_ai import process_chat_outfit_turn
from app.world.wardrobe_store import create_wardrobe_item, get_current_outfit


# ---------------------------------------------------------------------------
# Local contract-aligned verdict dataclasses (duck-typed parity with §3.1)
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class _ScheduleVerdict:
    should_revise_schedule: bool
    revision_timing: str
    should_revise_outfit: bool
    noul_schedule: float | None = None
    noul_outfit: float | None = None
    trace_id: str | None = None


@dataclass(slots=True)
class _WardrobeVerdict:
    has_outfit_change: bool
    has_text_gift: bool
    matched_item_id: str | None = None
    matched_confidence: float | None = None
    is_plain_switch: bool = False
    noul_change: float | None = None
    noul_gift: float | None = None
    trace_id: str | None = None


@dataclass(slots=True)
class _ImageVerdict:
    should_generate: bool
    image_mode: str | None = None
    target_char_id: str | None = None
    noul_generate: float | None = None
    trace_id: str | None = None


@dataclass(slots=True)
class _CurationVerdict:
    needs_curation: bool
    curation_kind: str
    noul_curate: float | None = None
    trace_id: str | None = None


@dataclass(slots=True)
class _EmotionVerdict:
    category: str
    intensity: str = "moderate"
    trace_id: str | None = None


# ---------------------------------------------------------------------------
# Minimal deterministic stubs (strictly for external LLM / Decision / WS I/O)
# ---------------------------------------------------------------------------


class _RecordingWSHub:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    async def broadcast(self, event_type: str, payload: dict[str, Any]) -> None:
        self.events.append((event_type, payload))


class _RecordingLLM:
    """[STUB] Records every generative complete() call and returns queued JSON/text."""

    def __init__(self, responses: list[Any] | None = None) -> None:
        self._responses = list(responses or [])
        self.calls: list[dict[str, Any]] = []

    async def complete(
        self,
        *,
        purpose: str,
        system_prompt: str,
        messages: list[dict[str, Any]],
        manifest: dict[str, Any] | Any = None,
        character_id: str | None = None,
        params: dict[str, Any] | None = None,
        disable_thinking: bool | None = None,
        allow_fallback: bool = True,
    ) -> LLMResult:
        self.calls.append(
            {
                "purpose": purpose,
                "system_prompt": system_prompt,
                "messages": messages,
                "manifest": manifest,
                "character_id": character_id,
                "params": params,
                "disable_thinking": disable_thinking,
                "allow_fallback": allow_fallback,
            }
        )
        if not self._responses:
            raise AssertionError(f"Unexpected LLM call for purpose={purpose!r}")
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        content = nxt if isinstance(nxt, str) else json.dumps(nxt, ensure_ascii=False)
        return LLMResult(
            content=content,
            thought_content="",
            raw_reasoning="",
            trace_id=f"tr_llm_{len(self.calls)}",
            provider_id="stub_prov",
            model_id=f"stub-{purpose}",
            latency_ms=10,
        )


class _StubDecisionClient:
    """[STUB] Deterministic DecisionClient supporting route activation check & queued answers."""

    def __init__(
        self,
        *,
        active: bool = True,
        answers_queue: list[dict[str, DecisionAnswer] | Exception] | None = None,
    ) -> None:
        self.active = active
        self._queue = list(answers_queue or [])
        self.calls: list[dict[str, Any]] = []

    async def has_active_decision_route(self, purpose: str = "decision_default") -> bool:
        return self.active

    async def decide(
        self,
        *,
        purpose: str,
        state: str,
        questions: dict[str, Any],
        timeout_s: float | None = None,
        cancel_event: Any = None,
        manifest: dict[str, Any] | None = None,
        allow_fallback: bool = True,
        character_id: str | None = None,
        task: str | None = None,
    ) -> DecisionResult:
        self.calls.append(
            {
                "purpose": purpose,
                "state": state,
                "questions": questions,
                "timeout_s": timeout_s,
                "character_id": character_id,
                "task": task,
            }
        )
        if not self._queue:
            raise AssertionError("Unexpected DecisionClient.decide() call")
        nxt = self._queue.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return DecisionResult(
            answers=nxt,
            model_id="gemini-decision-stub",
            provider_id="stub_dec_prov",
            protocol="decision_gemini",
            trace_id=f"tr_dec_{len(self.calls)}",
            usage={"input_tokens": 60, "output_tokens": 0, "total_tokens": 60},
            latency_ms=42,
        )


_TINY_PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+X2dIAAAAASUVORK5CYII="
)


async def _init_db_with_chars(
    tmp_path: Path,
    chars: list[tuple[str, str]] | None = None,
) -> tuple[Database, Settings]:
    settings = Settings(data_dir=tmp_path / "data")
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    await run_migrations(db)
    now_iso = utc_now_iso()
    char_list = chars or [("char_a", "林晚"), ("char_b", "苏晴")]
    async with db.write_transaction() as conn:
        for cid, cname in char_list:
            await conn.execute(
                """
                INSERT INTO characters (id, name, persona_text, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (cid, cname, f"{cname}是一位温柔细致的住民。", now_iso, now_iso),
            )
            await conn.execute(
                """
                INSERT INTO character_states (
                  character_id, room_id, activity_text, activity_basis,
                  energy, mood_joy, mood_anger, mood_sorrow, mood_fear,
                  mood_updated_at, sleep_state, conditions_json, input_epoch, updated_at
                )
                VALUES (?, 'home_living', '看书', 'planned', 80, 6.0, 6.0, 6.0, 6.0, ?, 'awake', '[]', 0, ?)
                """,
                (cid, now_iso, now_iso),
            )
    await db.set_config("user_room_id", "home_living")
    return db, settings


# =====================================================================
# 1. ScheduleService Gate 1.5
# =====================================================================


@pytest.mark.asyncio
async def test_schedule_gate15_pre_decision_skips_and_passes_with_timing_hint(tmp_path: Path) -> None:
    db, settings = await _init_db_with_chars(tmp_path)
    try:
        llm = _RecordingLLM()
        svc = ScheduleService(db, settings, llm_client=llm)
        now = datetime(2026, 12, 20, 6, 10, tzinfo=timezone.utc)  # 14:10 Asia/Shanghai

        # (a) pre_decision dataclass rejects -> 0 generative LLM calls
        res_skip = await svc.revise_from_interaction(
            "char_a",
            "晚上再去厨房吧，我现在不想动",
            reply_content="好呀，晚点再说。",
            now=now,
            channel="in_person",
            pre_decision=_ScheduleVerdict(
                should_revise_schedule=False,
                revision_timing="none",
                should_revise_outfit=False,
                noul_schedule=0.12,
                trace_id="tr_sched_skip_dc",
            ),
        )
        assert res_skip == {
            "revised": False,
            "skipped_reason": "decision_no_revision",
            "applied": [],
            "skipped": [],
            "moved": None,
            "daily_outfit": None,
            "trace_id": "tr_sched_skip_dc",
        }
        assert len(llm.calls) == 0

        # (b) pre_decision dict with revision_timing="none" also rejects even if flag inconsistent
        res_skip_dict = await svc.revise_from_interaction(
            "char_a",
            "一会儿再看情况去公园",
            now=now,
            pre_decision={
                "should_revise_schedule": True,
                "revision_timing": "none",
                "should_revise_outfit": False,
                "trace_id": "tr_sched_skip_dict",
            },
        )
        assert res_skip_dict["skipped_reason"] == "decision_no_revision"
        assert res_skip_dict["trace_id"] == "tr_sched_skip_dict"
        assert len(llm.calls) == 0

        # (c) pre_decision confirms future schedule -> passes to Gate 2 and injects prior hint
        llm_future = _RecordingLLM(
            responses=[
                {
                    "should_revise": True,
                    "revisions": [
                        {
                            "local_date": "2026-12-20",
                            "hour": 16,
                            "timing": "scheduled",
                            "start_minute": 0,
                            "duration_minutes": 60,
                            "room_id": "cafe_window",
                            "activity": "和用户去咖啡馆喝下午茶",
                            "detail_note": "约好四点出发",
                            "companion_with": ["user"],
                            "reason": "用户约定下午四点去咖啡馆",
                        }
                    ],
                }
            ]
        )
        svc_future = ScheduleService(db, settings, llm_client=llm_future)
        res_pass = await svc_future.revise_from_interaction(
            "char_a",
            "下午4点咱们去咖啡馆吧",
            reply_content="好呀，那四点再一起去。",
            now=now,
            channel="in_person",
            pre_decision=_ScheduleVerdict(
                should_revise_schedule=True,
                revision_timing="future",
                should_revise_outfit=False,
                noul_schedule=0.91,
                trace_id="tr_sched_future",
            ),
        )
        assert res_pass["revised"] is True
        assert len(llm_future.calls) == 1
        prompt_sent = llm_future.calls[0]["messages"][0]["content"]
        assert "前置语义预判提示" in prompt_sent
        assert "未来行程" in prompt_sent
        assert llm_future.calls[0]["manifest"]["gate15_decision"]["revision_timing"] == "future"

        # (d) Outfit-only pre_decision passes Gate 1.5 even when should_revise_schedule=False
        llm_outfit = _RecordingLLM(
            responses=[{"should_revise": False, "revisions": []}]
        )
        svc_outfit = ScheduleService(db, settings, llm_client=llm_outfit)
        res_outfit = await svc_outfit.revise_from_interaction(
            "char_a",
            "我去换件衣服再过来",
            now=now,
            pre_decision=_ScheduleVerdict(
                should_revise_schedule=False,
                revision_timing="none",
                should_revise_outfit=True,
                noul_outfit=0.88,
                trace_id="tr_sched_outfit",
            ),
        )
        assert len(llm_outfit.calls) == 1
        assert res_outfit["skipped_reason"] == "no_revision_needed"
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_schedule_gate15_standalone_decision_reject_and_fail_open(tmp_path: Path) -> None:
    db, settings = await _init_db_with_chars(tmp_path)
    try:
        now = datetime(2026, 12, 20, 6, 10, tzinfo=timezone.utc)

        # (a) Standalone decision client rejects (noul=0.18 < 0.42) -> 0 LLM calls
        dec_reject = _StubDecisionClient(
            active=True,
            answers_queue=[
                {
                    "should_revise_schedule": DecisionAnswer(type="noul", noul=0.18),
                    "revision_timing": DecisionAnswer(type="choice", choice="none"),
                    "should_revise_outfit": DecisionAnswer(type="noul", noul=0.05),
                }
            ],
        )
        llm_unused = _RecordingLLM()
        svc_reject = ScheduleService(db, settings, llm_client=llm_unused, decision_client=dec_reject)
        res_reject = await svc_reject.revise_from_interaction(
            "char_a",
            "等下再聊吧，哈哈",
            now=now,
        )
        assert res_reject["skipped_reason"] == "decision_no_revision"
        assert res_reject["trace_id"] == "tr_dec_1"
        assert len(dec_reject.calls) == 1
        assert dec_reject.calls[0]["timeout_s"] == 3.5
        assert len(llm_unused.calls) == 0

        # (b) Standalone decision client error -> fails open to Gate 2 (high recall)
        dec_err = _StubDecisionClient(active=True, answers_queue=[RuntimeError("decision timeout")])
        llm_open = _RecordingLLM(responses=[{"should_revise": False, "revisions": []}])
        svc_open = ScheduleService(db, settings, llm_client=llm_open, decision_client=dec_err)
        res_open = await svc_open.revise_from_interaction(
            "char_a",
            "下午3点去书店看看",
            now=now,
        )
        assert len(dec_err.calls) == 1
        assert len(llm_open.calls) == 1
        assert res_open["skipped_reason"] == "no_revision_needed"

        # (c) Unconfigured decision route (active=False) -> skips decision call, falls back to Gate 2
        dec_inactive = _StubDecisionClient(active=False)
        llm_fallback = _RecordingLLM(responses=[{"should_revise": False, "revisions": []}])
        svc_inactive = ScheduleService(db, settings, llm_client=llm_fallback, decision_client=dec_inactive)
        await svc_inactive.revise_from_interaction("char_a", "下午3点去公园", now=now)
        assert len(dec_inactive.calls) == 0
        assert len(llm_fallback.calls) == 1

        # (d) allow_standalone_decision=False -> suppresses standalone Gate 1.5 even when active (no retry storm!)
        dec_active_suppressed = _StubDecisionClient(active=True)
        llm_suppressed = _RecordingLLM(responses=[{"should_revise": False, "revisions": []}])
        svc_suppressed = ScheduleService(
            db, settings, llm_client=llm_suppressed, decision_client=dec_active_suppressed
        )
        res_suppressed = await svc_suppressed.revise_from_interaction(
            "char_a",
            "下午3点去公园",
            now=now,
            pre_decision=None,
            allow_standalone_decision=False,
        )
        assert len(dec_active_suppressed.calls) == 0
        assert len(llm_suppressed.calls) == 1
        assert res_suppressed["skipped_reason"] == "no_revision_needed"
    finally:
        await db.close()


# =====================================================================
# 2. Wardrobe AI Gate 1.5, Direct Switch, VLM Protection & disable_thinking
# =====================================================================


@pytest.mark.asyncio
async def test_wardrobe_text_disable_thinking_and_gate15_reject(tmp_path: Path) -> None:
    db, settings = await _init_db_with_chars(tmp_path, [("char_a", "林晚")])
    try:
        hub = _RecordingWSHub()

        # (a) Without decision model: text branch MUST pass params={"disable_thinking": True}
        llm = _RecordingLLM(responses=[{"changes": [], "gift": {"is_clothing_gift": False}}])
        res = await process_chat_outfit_turn(
            db,
            llm,
            settings,
            hub,
            room_key="in_person:home_living",
            room_char_ids=["char_a"],
            trigger_message_id=10,
            user_text="你今天这件裙子真好看呀",
            reply_items=[{"character_id": "char_a", "character_name": "林晚", "content": "谢谢夸奖！"}],
        )
        assert res["processed"] is True
        assert len(llm.calls) == 1
        assert llm.calls[0]["purpose"] == "schedule_revisor"
        assert llm.calls[0]["params"] == {"disable_thinking": True}

        # (b) With pre_decision rejecting change & gift -> 0 LLM calls
        llm_unused = _RecordingLLM()
        res_skip = await process_chat_outfit_turn(
            db,
            llm_unused,
            settings,
            hub,
            room_key="in_person:home_living",
            room_char_ids=["char_a"],
            trigger_message_id=11,
            user_text="你今天这件连衣裙很好看",
            reply_items=[{"character_id": "char_a", "character_name": "林晚", "content": "嘿嘿"}],
            pre_decision=_WardrobeVerdict(
                has_outfit_change=False,
                has_text_gift=False,
                noul_change=0.08,
                noul_gift=0.02,
                trace_id="tr_ward_skip",
            ),
        )
        assert res_skip == {
            "processed": False,
            "skipped_reason": "decision_no_outfit_change",
            "gate_reason": res_skip["gate_reason"],
            "photo_lookback_used": False,
            "ambiguous": False,
            "changes": [],
            "gifts": [],
            "pending_gift": None,
            "trace_id": "tr_ward_skip",
        }
        assert len(llm_unused.calls) == 0

        # (c) Standalone decision_client rejects non-change turn -> 0 LLM calls
        dec_skip = _StubDecisionClient(
            active=True,
            answers_queue=[
                {
                    "has_outfit_change": DecisionAnswer(type="noul", noul=0.10),
                    "has_text_gift": DecisionAnswer(type="noul", noul=0.05),
                }
            ],
        )
        res_standalone_skip = await process_chat_outfit_turn(
            db,
            llm_unused,
            settings,
            hub,
            room_key="in_person:home_living",
            room_char_ids=["char_a"],
            trigger_message_id=12,
            user_text="裙子真漂亮",
            decision_client=dec_skip,
        )
        assert res_standalone_skip["processed"] is False
        assert res_standalone_skip["skipped_reason"] == "decision_no_outfit_change"
        assert res_standalone_skip["trace_id"] == "tr_dec_1"
        assert len(llm_unused.calls) == 0

        # (d) Standalone decision_client error -> fails open to text LLM with disable_thinking=True
        dec_err = _StubDecisionClient(active=True, answers_queue=[RuntimeError("decision network error")])
        llm_failopen = _RecordingLLM(responses=[{"changes": [], "gift": {"is_clothing_gift": False}}])
        res_failopen = await process_chat_outfit_turn(
            db,
            llm_failopen,
            settings,
            hub,
            room_key="in_person:home_living",
            room_char_ids=["char_a"],
            trigger_message_id=13,
            user_text="去换件衣服吧",
            decision_client=dec_err,
        )
        assert res_failopen["processed"] is True
        assert len(dec_err.calls) == 1
        assert len(llm_failopen.calls) == 1
        assert llm_failopen.calls[0]["params"] == {"disable_thinking": True}

        # (e) allow_standalone_decision=False -> 0 standalone decision calls even when active
        dec_suppressed = _StubDecisionClient(active=True)
        llm_suppressed = _RecordingLLM(responses=[{"changes": [], "gift": {"is_clothing_gift": False}}])
        res_suppressed = await process_chat_outfit_turn(
            db,
            llm_suppressed,
            settings,
            hub,
            room_key="in_person:home_living",
            room_char_ids=["char_a"],
            trigger_message_id=14,
            user_text="去换件衣服吧",
            pre_decision=None,
            decision_client=dec_suppressed,
            allow_standalone_decision=False,
        )
        assert res_suppressed["processed"] is True
        assert len(dec_suppressed.calls) == 0
        assert len(llm_suppressed.calls) == 1
        assert llm_suppressed.calls[0]["params"] == {"disable_thinking": True}
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_wardrobe_single_char_direct_switch_and_guards(tmp_path: Path) -> None:
    db, settings = await _init_db_with_chars(tmp_path, [("char_a", "林晚"), ("char_b", "苏晴")])
    try:
        hub = _RecordingWSHub()
        dress_a = await create_wardrobe_item(
            db,
            "char_a",
            name="米白针织裙",
            description="米白色长袖针织连衣裙",
            category="outdoor",
            visual_tags="cream knit dress",
        )
        acc_a = await create_wardrobe_item(
            db,
            "char_a",
            name="银色细项链",
            description="细巧银色吊坠项链",
            category="accessory",
            visual_tags="silver necklace",
        )
        dress_b = await create_wardrobe_item(
            db,
            "char_b",
            name="浅蓝风衣",
            description="浅蓝色春季风衣",
            category="outdoor",
            visual_tags="light blue trench coat",
        )
        archived_a = await create_wardrobe_item(
            db,
            "char_a",
            name="旧冬大衣",
            description="已收起的冬日厚大衣",
            category="outdoor",
            visual_tags="winter wool coat",
        )
        await db.execute_write(
            "UPDATE wardrobe_items SET archived = 1 WHERE id = ?",
            (archived_a["id"],),
        )

        # (a) Single-char high-confidence plain switch -> 0 generative LLM calls, wear_outfit + WS!
        llm_unused = _RecordingLLM()
        res_direct = await process_chat_outfit_turn(
            db,
            llm_unused,
            settings,
            hub,
            room_key="in_person:home_living",
            room_char_ids=["char_a"],
            trigger_message_id=20,
            user_text="你去换上那条米白针织裙吧",
            reply_items=[{"character_id": "char_a", "character_name": "林晚", "content": "好呀，我这就换上米白针织裙！"}],
            pre_decision=_WardrobeVerdict(
                has_outfit_change=True,
                has_text_gift=False,
                matched_item_id=dress_a["id"],
                matched_confidence=0.92,
                is_plain_switch=True,
                trace_id="tr_direct_ok",
            ),
        )
        assert res_direct["processed"] is True
        assert res_direct["route_used"] == "decision_direct_switch"
        assert res_direct["trace_id"] == "tr_direct_ok"
        assert len(res_direct["changes"]) == 1
        assert res_direct["changes"][0]["character_id"] == "char_a"
        assert res_direct["changes"][0]["current_outfit"]["wardrobe_item_id"] == dress_a["id"]
        assert len(llm_unused.calls) == 0
        cur_after = await get_current_outfit(db, "char_a")
        assert cur_after is not None and cur_after["wardrobe_item_id"] == dress_a["id"]
        assert any(evt == "outfit.updated" for evt, _ in hub.events)

        # (b) Guards that MUST fall back to text LLM (never direct-switch):
        #  1. Accessory item
        #  2. Foreign item (belongs to char_b)
        #  3. Low confidence (< 0.80)
        #  4. Multi-character room
        for label, room_chars, verdict in [
            (
                "accessory",
                ["char_a"],
                _WardrobeVerdict(
                    has_outfit_change=True,
                    has_text_gift=False,
                    matched_item_id=acc_a["id"],
                    matched_confidence=0.95,
                    is_plain_switch=True,
                ),
            ),
            (
                "foreign_item",
                ["char_a"],
                _WardrobeVerdict(
                    has_outfit_change=True,
                    has_text_gift=False,
                    matched_item_id=dress_b["id"],
                    matched_confidence=0.95,
                    is_plain_switch=True,
                ),
            ),
            (
                "low_conf",
                ["char_a"],
                _WardrobeVerdict(
                    has_outfit_change=True,
                    has_text_gift=False,
                    matched_item_id=dress_a["id"],
                    matched_confidence=0.79,
                    is_plain_switch=True,
                ),
            ),
            (
                "archived_item",
                ["char_a"],
                _WardrobeVerdict(
                    has_outfit_change=True,
                    has_text_gift=False,
                    matched_item_id=archived_a["id"],
                    matched_confidence=0.95,
                    is_plain_switch=True,
                ),
            ),
            (
                "not_plain_switch",
                ["char_a"],
                _WardrobeVerdict(
                    has_outfit_change=True,
                    has_text_gift=False,
                    matched_item_id=dress_a["id"],
                    matched_confidence=0.95,
                    is_plain_switch=False,
                ),
            ),
            (
                "has_text_gift",
                ["char_a"],
                _WardrobeVerdict(
                    has_outfit_change=True,
                    has_text_gift=True,
                    matched_item_id=dress_a["id"],
                    matched_confidence=0.95,
                    is_plain_switch=True,
                ),
            ),
            (
                "multi_char",
                ["char_a", "char_b"],
                _WardrobeVerdict(
                    has_outfit_change=True,
                    has_text_gift=False,
                    matched_item_id=dress_a["id"],
                    matched_confidence=0.95,
                    is_plain_switch=True,
                ),
            ),
        ]:
            llm_fb = _RecordingLLM(responses=[{"changes": [], "gift": {"is_clothing_gift": False}}])
            res_fb = await process_chat_outfit_turn(
                db,
                llm_fb,
                settings,
                hub,
                room_key="in_person:home_living",
                room_char_ids=room_chars,
                trigger_message_id=30,
                user_text="换件衣服吧",
                pre_decision=verdict,
            )
            assert len(llm_fb.calls) == 1, f"guard={label} should have fallen back to text LLM"
            assert llm_fb.calls[0]["params"] == {"disable_thinking": True}
            assert res_fb["route_used"] == "schedule_revisor"
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_wardrobe_image_turn_never_skipped_by_pre_decision(tmp_path: Path) -> None:
    db, settings = await _init_db_with_chars(tmp_path, [("char_a", "林晚")])
    try:
        hub = _RecordingWSHub()
        upload_id = "upl_testimg01"
        upload_path = settings.uploads_dir / f"{upload_id}.png"
        upload_path.write_bytes(_TINY_PNG_BYTES)

        llm_vlm = _RecordingLLM(responses=[{"changes": [], "gift": {"is_clothing_gift": False}}])
        res = await process_chat_outfit_turn(
            db,
            llm_vlm,
            settings,
            hub,
            room_key="in_person:home_living",
            room_char_ids=["char_a"],
            trigger_message_id=40,
            user_text="给你买的裙子到了，看看",
            user_attachments=[{"upload_id": upload_id, "mime_type": "image/png"}],
            # Even if pre_decision says False, image turns MUST NEVER skip VLM!
            pre_decision=_WardrobeVerdict(
                has_outfit_change=False,
                has_text_gift=False,
                trace_id="tr_should_ignore_on_image",
            ),
        )
        assert res["processed"] is True
        assert res["image_count"] == 1
        assert len(llm_vlm.calls) == 1
        msg_content = llm_vlm.calls[0]["messages"][0]["content"]
        assert isinstance(msg_content, list)
        assert any(part.get("type") == "image_url" for part in msg_content)
    finally:
        await db.close()


# =====================================================================
# 3. Chat Image 0ms Negation Guard, apply_post_turn_image_decision & Target Hint
# =====================================================================


@pytest.mark.parametrize(
    "text",
    [
        "别发自拍",
        "别发自拍了",
        "不要发照片",
        "不用画出来",
        "别拍照",
        "不用生成图",
        "不用生成图片了",
        "不要生图",
        "别出图",
        "别再给我发自拍照了",
        "不想看你的自拍",
        "不准发自拍",
        "不许拍照",
        "不准再发照片了",
        "不要把这一幕画出来",
        "先别拍了",
        "don't send a selfie",
        "stop taking selfies please",
        "stop generating images",
        "stop making pictures",
        "no photo please",
    ],
)
def test_chat_image_0ms_negation_guard(text: str) -> None:
    mode, reason = detect_chat_image_intent(text)
    assert mode is None, f"expected negated None for {text!r}, got {(mode, reason)!r}"
    assert reason == "negated"


def test_chat_image_module_all_exports_apply_post_turn_image_decision() -> None:
    import app.image_gen.chat_image as chat_image_mod

    assert "apply_post_turn_image_decision" in chat_image_mod.__all__


def test_chat_image_negation_preserves_positive_clauses_and_non_image_phrases() -> None:
    # Negation in another clause must NOT block positive request in second clause
    assert detect_chat_image_intent("别害羞，发张自拍给我看看")[0] == "selfie"
    assert detect_chat_image_intent("不要动，拍一张照片")[0] == "selfie"
    assert detect_chat_image_intent("别发自拍，帮我画一张现在客厅里的画面")[0] == "scene"
    assert detect_chat_image_intent("别害羞嘛发张自拍")[0] == "selfie"
    # Non-image "生成日程" / "拍拍头" stay no_match (not negated)
    assert detect_chat_image_intent("别生成日程") == (None, "no_match")
    assert detect_chat_image_intent("别拍拍我的头") == (None, "no_match")


def test_apply_post_turn_image_decision_and_target_hint() -> None:
    # 1. None -> exact passthrough
    assert apply_post_turn_image_decision(None, "selfie", "selfie:自拍") == (
        "selfie",
        "selfie:自拍",
        None,
    )

    # 2. Rejected -> None + "decision_rejected"
    assert apply_post_turn_image_decision(
        _ImageVerdict(should_generate=False, noul_generate=0.12, trace_id="tr_img_no"),
        "selfie",
        "selfie:自拍",
    ) == (None, "decision_rejected", None)

    # 3. Confirmed with valid mode & target (dataclass)
    assert apply_post_turn_image_decision(
        _ImageVerdict(
            should_generate=True,
            image_mode="scene",
            target_char_id="char_a",
            noul_generate=0.93,
            trace_id="tr_img_yes",
        ),
        "selfie",
        "selfie:拍一张",
    ) == ("scene", "decision_confirmed", "char_a")

    # 4. Confirmed with invalid mode -> fallback_mode or "scene" (dict compatibility)
    assert apply_post_turn_image_decision(
        {"should_generate": True, "image_mode": "invalid_mode", "target_char_id": "group_scene"},
        "selfie",
        "selfie:自拍",
    ) == ("selfie", "decision_confirmed", "group_scene")
    assert apply_post_turn_image_decision(
        {"should_generate": True, "image_mode": None},
        None,
        "no_match",
    ) == ("scene", "decision_confirmed", None)

    # 5. resolve_chat_image_target with preferred_target_char_id
    room_chars = [
        {"id": "char_a", "name": "林晚", "aliases": ["晚晚"]},
        {"id": "char_b", "name": "苏晴", "aliases": ["晴晴"]},
    ]
    reply_items = [
        {"message_id": 101, "character_id": "char_a", "character_name": "林晚", "content": "我在泡茶。"},
        {"message_id": 102, "character_id": "char_b", "character_name": "苏晴", "content": "我在画画！"},
    ]

    # Unaddressed selfie + preferred_target_char_id="char_a" overrides default latest responder (char_b)
    t_pref = resolve_chat_image_target(
        "selfie",
        "发张自拍看看",
        reply_items,
        room_chars,
        preferred_target_char_id="char_a",
    )
    assert t_pref == {
        "message_id": 101,
        "character_id": "char_a",
        "companion_char_ids": [],
        "mode": "selfie",
    }

    # Explicit user mention takes strict precedence over preferred_target_char_id
    t_named = resolve_chat_image_target(
        "selfie",
        "苏晴发张自拍",
        reply_items,
        room_chars,
        preferred_target_char_id="char_a",
    )
    assert t_named["character_id"] == "char_b"

    # Non-recalled quote (reply_to) takes strict precedence over preferred_target_char_id
    t_quoted = resolve_chat_image_target(
        "selfie",
        "发张自拍",
        reply_items,
        room_chars,
        reply_to={"sender_type": "character", "sender_id": "char_b", "recalled": False},
        preferred_target_char_id="char_a",
    )
    assert t_quoted["character_id"] == "char_b"

    # group_scene hint produces multi-character scene anchored on latest responder
    t_group = resolve_chat_image_target(
        "scene",
        "画一张客厅的画面",
        reply_items,
        room_chars,
        preferred_target_char_id="group_scene",
    )
    assert t_group == {
        "message_id": 102,
        "character_id": "char_b",
        "companion_char_ids": ["char_a"],
        "mode": "scene",
    }

    # Unknown / non-replying preferred_target_char_id is ignored safely
    t_invalid = resolve_chat_image_target(
        "selfie",
        "发张自拍",
        reply_items,
        room_chars,
        preferred_target_char_id="char_nonexistent",
    )
    assert t_invalid["character_id"] == "char_b"


# =====================================================================
# 4. StateService Emotion Decision & Code/Error Zero-Harm Invariant
# =====================================================================


@pytest.mark.asyncio
async def test_state_service_pre_emotion_playful_teasing_code_guard_and_clamps(tmp_path: Path) -> None:
    db, settings = await _init_db_with_chars(tmp_path, [("char_a", "林晚")])
    try:
        dec = _StubDecisionClient(active=False)
        svc = StateService(db, settings, decision_client=dec)
        t0 = datetime(2026, 12, 20, 10, 0, tzinfo=timezone.utc)

        # (a) 0ms code_or_error invariant MUST NEVER be overridden by pre_emotion!
        res_code = await svc.settle_interaction(
            "char_a",
            "```python\nraise ValueError('你真烦')\n```",
            now=t0,
            pre_emotion=_EmotionVerdict(
                category="direct_to_char_negative",
                intensity="strong",
                trace_id="tr_emo_bad",
            ),
        )
        assert res_code["category"] == "code_or_error"
        assert res_code["deltas"]["mood_joy"] == 0.0
        assert res_code["deltas"]["mood_anger"] == 0.0
        assert res_code["deltas"]["mood_sorrow"] == 0.0
        assert res_code["deltas"]["mood_fear"] == 0.0

        # (b) playful_teasing prevents false negative harm on teasing/sarcasm (e.g. "你真笨哈哈")
        res_tease = await svc.settle_interaction(
            "char_a",
            "你真笨哈哈，连咖啡都差点忘拿",
            now=t0 + timedelta(minutes=1),
            pre_emotion=_EmotionVerdict(
                category="playful_teasing",
                intensity="moderate",
                trace_id="tr_emo_tease",
            ),
        )
        assert res_tease["category"] == "playful_teasing"
        assert res_tease["deltas"]["mood_joy"] == pytest.approx(0.35, abs=1e-4)
        assert res_tease["deltas"]["mood_anger"] == 0.0
        assert res_tease["deltas"]["mood_sorrow"] == 0.0
        assert res_tease["deltas"]["mood_fear"] == 0.0

        # (c) Strong & mild intensity scaling via dict, strictly clamped to MAX_MOOD_DELTA=1.5
        res_neg_strong = await svc.settle_interaction(
            "char_a",
            "今天不想理你了",
            now=t0 + timedelta(minutes=2),
            pre_emotion={"category": "direct_to_char_negative", "intensity": "strong"},
        )
        assert res_neg_strong["category"] == "direct_to_char_negative"
        assert res_neg_strong["deltas"]["mood_anger"] == pytest.approx(1.35, abs=1e-4)
        assert res_neg_strong["deltas"]["mood_sorrow"] == pytest.approx(0.81, abs=1e-4)
        for axis in ("mood_joy", "mood_anger", "mood_sorrow", "mood_fear"):
            assert abs(res_neg_strong["deltas"][axis]) <= MAX_MOOD_DELTA
            assert 1.0 <= res_neg_strong["after"][axis] <= 10.0

        # (d) Invalid pre_emotion category seamlessly falls back to local classify_emotion_target
        res_fallback = await svc.settle_interaction(
            "char_a",
            "喜欢你，有你真好",
            now=t0 + timedelta(minutes=3),
            pre_emotion={"category": "not_a_real_category", "intensity": "strong"},
        )
        assert res_fallback["category"] == "direct_to_char_positive"
        assert res_fallback["deltas"]["mood_joy"] == pytest.approx(0.8, abs=1e-4)

        # (e) Clamp upper boundary [1.0, 10.0] even under strong positive
        await db.execute_write(
            "UPDATE character_states SET mood_joy = 9.7 WHERE character_id = ?",
            ("char_a",),
        )
        res_cap = await svc.settle_interaction(
            "char_a",
            "超喜欢你",
            now=t0 + timedelta(minutes=4),
            pre_emotion=_EmotionVerdict(category="direct_to_char_positive", intensity="strong"),
        )
        assert res_cap["after"]["mood_joy"] == 10.0
        assert res_cap["deltas"]["mood_joy"] <= MAX_MOOD_DELTA
    finally:
        await db.close()


# =====================================================================
# 5. MemorySummarizer curate_from_correction Pre-Decision Gate
# =====================================================================


@pytest.mark.asyncio
async def test_memory_summarizer_curate_pre_decision_skip_and_pass(tmp_path: Path) -> None:
    db, settings = await _init_db_with_chars(tmp_path, [("char_a", "林晚")])
    try:
        # (a) pre_decision dataclass with needs_curation=False -> 0 LLM calls, clean no-op dict
        llm_unused = _RecordingLLM()
        summarizer_skip = MemorySummarizer(db, settings, llm_client=llm_unused)
        res_skip = await summarizer_skip.curate_from_correction(
            "char_a",
            "以后别忘了带伞哦",
            pre_decision=_CurationVerdict(
                needs_curation=False,
                curation_kind="none",
                noul_curate=0.07,
                trace_id="tr_cur_skip_dc",
            ),
        )
        assert res_skip == {
            "ok": True,
            "mutated": False,
            "character_id": "char_a",
            "summary": "",
            "trace_id": "tr_cur_skip_dc",
        }
        assert len(llm_unused.calls) == 0

        # (b) pre_decision dict with needs_curation=False also works even if llm_client is None
        summarizer_no_llm = MemorySummarizer(db, settings, llm_client=None)
        res_skip_dict = await summarizer_no_llm.curate_from_correction(
            "char_a",
            "哈哈记住别迟到",
            pre_decision={"needs_curation": False, "curation_kind": "none", "trace_id": "tr_cur_dict"},
        )
        assert res_skip_dict == {
            "ok": True,
            "mutated": False,
            "character_id": "char_a",
            "summary": "",
            "trace_id": "tr_cur_dict",
        }

        # (c) pre_decision needs_curation=True -> invokes memory_summarizer LLM normally
        llm_pass = _RecordingLLM(
            responses=[
                {
                    "should_mutate": True,
                    "summary": "记录用户早起喝温水习惯",
                    "operations": [
                        {
                            "action": "add_pinned",
                            "new_content": "用户每天早上习惯喝温水",
                            "polarity": "affirm",
                            "importance": 0.9,
                            "mention_policy": "direct",
                        }
                    ],
                }
            ]
        )
        summarizer_pass = MemorySummarizer(db, settings, llm_client=llm_pass)
        res_pass = await summarizer_pass.curate_from_correction(
            "char_a",
            "记住我每天早上喝温水",
            pre_decision=_CurationVerdict(
                needs_curation=True,
                curation_kind="explicit_pin",
                noul_curate=0.95,
                trace_id="tr_cur_yes",
            ),
        )
        assert res_pass["ok"] is True
        assert res_pass["mutated"] is True
        assert len(llm_pass.calls) == 1
        assert llm_pass.calls[0]["purpose"] == "memory_summarizer"
        assert llm_pass.calls[0]["manifest"]["pre_decision_kind"] == "explicit_pin"
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_real_post_turn_decision_dataclasses_interop(tmp_path: Path) -> None:
    """Verify live compatibility with the real PostTurn*Verdict dataclasses from post_turn_decision.py."""
    from app.chat.post_turn_decision import (
        PostTurnCurationVerdict,
        PostTurnEmotionVerdict,
        PostTurnImageVerdict,
        PostTurnScheduleVerdict,
        PostTurnWardrobeVerdict,
    )

    db, settings = await _init_db_with_chars(tmp_path, [("char_a", "林晚")])
    try:
        hub = _RecordingWSHub()
        llm_unused = _RecordingLLM()
        now = datetime(2026, 12, 20, 6, 10, tzinfo=timezone.utc)

        # Schedule real verdict
        sched = ScheduleService(db, settings, llm_client=llm_unused)
        s_res = await sched.revise_from_interaction(
            "char_a",
            "晚点再聊吧",
            now=now,
            pre_decision=PostTurnScheduleVerdict(
                should_revise_schedule=False,
                revision_timing="none",
                should_revise_outfit=False,
                trace_id="tr_real_sched",
            ),
        )
        assert s_res["skipped_reason"] == "decision_no_revision"
        assert s_res["trace_id"] == "tr_real_sched"

        # Wardrobe real verdict
        w_res = await process_chat_outfit_turn(
            db,
            llm_unused,
            settings,
            hub,
            room_key="in_person:home_living",
            room_char_ids=["char_a"],
            trigger_message_id=99,
            user_text="今天这件衣服很好看",
            pre_decision=PostTurnWardrobeVerdict(
                has_outfit_change=False,
                has_text_gift=False,
                trace_id="tr_real_ward",
            ),
        )
        assert w_res["skipped_reason"] == "decision_no_outfit_change"
        assert w_res["trace_id"] == "tr_real_ward"

        # Image real verdict
        assert apply_post_turn_image_decision(
            PostTurnImageVerdict(
                should_generate=True,
                image_mode="selfie",
                target_char_id="char_a",
                trace_id="tr_real_img",
            ),
            "scene",
            "scene:拍一张",
        ) == ("selfie", "decision_confirmed", "char_a")

        # State real verdict
        st = StateService(db, settings)
        e_res = await st.settle_interaction(
            "char_a",
            "你个小笨蛋",
            now=now,
            pre_emotion=PostTurnEmotionVerdict(
                category="playful_teasing",
                intensity="mild",
                trace_id="tr_real_emo",
            ),
        )
        assert e_res["category"] == "playful_teasing"
        assert e_res["deltas"]["mood_joy"] == pytest.approx(0.21, abs=1e-4)
        assert e_res["deltas"]["mood_anger"] == 0.0

        # Memory curation real verdict
        mem = MemorySummarizer(db, settings, llm_client=llm_unused)
        c_res = await mem.curate_from_correction(
            "char_a",
            "记住待会儿别忘带伞",
            pre_decision=PostTurnCurationVerdict(
                needs_curation=False,
                curation_kind="none",
                trace_id="tr_real_cur",
            ),
        )
        assert c_res == {
            "ok": True,
            "mutated": False,
            "character_id": "char_a",
            "summary": "",
            "trace_id": "tr_real_cur",
        }
        assert len(llm_unused.calls) == 0
    finally:
        await db.close()
