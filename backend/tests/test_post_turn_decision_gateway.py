"""Unit & integration tests for the Wave 2 Post-Turn bundled decision gateway and TurnOrchestrator wiring.

External LLM/Decision HTTP boundaries use deterministic `[STUB]`; SQLite v15,
TimelineService, PromptComposer, StateService, RestGate, WardrobeService,
ImageGenService, DecisionClient, TurnOrchestrator, and FastAPI create_app()
execute real production code.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import re
import time
from pathlib import Path
from typing import Any, AsyncIterator

import pytest

from app.chat import post_turn_decision as ptd_mod
from app.chat import turn_orchestrator as to_mod
from app.chat.post_turn_decision import (
    POST_TURN_DECISION_MAX_CONCURRENCY,
    POST_TURN_STATUS_OK,
    POST_TURN_STATUS_STALE_OR_RECALLED,
    PostTurnCurationVerdict,
    PostTurnDecisionBundle,
    PostTurnEmotionVerdict,
    PostTurnImageVerdict,
    PostTurnScheduleVerdict,
    PostTurnWardrobeVerdict,
    evaluate_post_turn_decisions,
)
from app.chat.timeline_service import TimelineService
from app.chat.turn_orchestrator import TurnOrchestrator
from app.config import AppError, Settings
from app.db.database import Database, utc_now_iso
from app.db.migrations import run_migrations
from app.image_gen.service import ImageGenService
from app.llm.client import LLMResult, LLMStreamChunk
from app.llm.decision_client import DecisionAnswer, DecisionResult
from app.memory.summarizer import MemorySummarizer
from app.prompt.composer import PromptComposer
from app.world.schedule_service import ScheduleService
from app.world.state_service import StateService
from app.world.wardrobe_service import WardrobeService
from app.world.wardrobe_store import create_wardrobe_item, get_current_outfit

try:
    from fastapi.testclient import TestClient

    from app.main import create_app

    _HAS_FASTAPI = True
except ImportError:  # pragma: no cover
    _HAS_FASTAPI = False

_ASCII_KEY_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class _StubDecisionClient:
    """[STUB: DecisionClient] Deterministic async decision mock with latency & concurrency tracking."""

    def __init__(
        self,
        *,
        active: bool = True,
        answers_factory: Any = None,
        delay_s: float = 0.0,
        raise_exc: Exception | None = None,
        on_decide_hook: Any = None,
    ) -> None:
        self.active = active
        self.answers_factory = answers_factory
        self.delay_s = delay_s
        self.raise_exc = raise_exc
        self.on_decide_hook = on_decide_hook
        self.route_checks: list[str] = []
        self.calls: list[dict[str, Any]] = []
        self.in_flight = 0
        self.peak_in_flight = 0

    async def has_active_decision_route(self, purpose: str = "decision_default") -> bool:
        self.route_checks.append(purpose)
        return self.active

    async def decide(
        self,
        *,
        purpose: str,
        state: str,
        questions: dict[str, Any],
        timeout_s: float | None = None,
        manifest: dict[str, Any] | None = None,
        character_id: str | None = None,
        task: str | None = None,
        **_kwargs: Any,
    ) -> DecisionResult:
        self.in_flight += 1
        self.peak_in_flight = max(self.peak_in_flight, self.in_flight)
        try:
            call_record = {
                "purpose": purpose,
                "state": state,
                "questions": dict(questions),
                "timeout_s": timeout_s,
                "manifest": dict(manifest or {}),
                "character_id": character_id,
                "task": task,
            }
            self.calls.append(call_record)
            if self.delay_s > 0:
                await asyncio.sleep(self.delay_s)
            if callable(self.on_decide_hook):
                res = self.on_decide_hook(call_record)
                if asyncio.iscoroutine(res):
                    await res
            if self.raise_exc is not None:
                raise self.raise_exc
            if callable(self.answers_factory):
                answers = self.answers_factory(questions, call_record)
            else:
                answers = {}
            return DecisionResult(
                answers=answers,
                model_id="stub-decision-v1",
                provider_id="stub_dec",
                protocol="decision_gemini",
                trace_id=f"tr_dec_{len(self.calls)}",
            )
        finally:
            self.in_flight -= 1


class _StubChatLLM:
    """[STUB: LLM] Instant deterministic streaming chat stub."""

    def __init__(self, reply_by_char: dict[str, str] | None = None, default_reply: str = "好呀，我马上换上白色连衣裙，明天下午去咖啡馆见你！") -> None:
        self.reply_by_char = dict(reply_by_char or {})
        self.default_reply = default_reply
        self.stream_calls: list[dict[str, Any]] = []

    async def stream_chat(
        self,
        *,
        purpose: str = "chat_main",
        character_id: str | None = None,
        **_kwargs: Any,
    ) -> AsyncIterator[LLMStreamChunk]:
        idx = len(self.stream_calls) + 1
        self.stream_calls.append({"idx": idx, "purpose": purpose, "character_id": character_id})
        content = self.reply_by_char.get(character_id or "", self.default_reply)
        yield LLMStreamChunk(kind="content", delta=content)
        yield LLMStreamChunk(
            kind="done",
            result=LLMResult(
                content=content,
                thought_content="",
                raw_reasoning="",
                trace_id=f"tr_chat_{idx}",
                provider_id="stub_chat",
                model_id="stub-chat",
            ),
        )


async def _setup_db(tmp_path: Path) -> tuple[Database, Settings]:
    cfg = Settings(data_dir=tmp_path / "data")
    cfg.ensure_data_dirs()
    db = Database(cfg.db_path)
    await db.connect()
    await run_migrations(db)
    now = utc_now_iso()
    for idx, (cid, name) in enumerate([("char_alpha", "林浅"), ("char_beta", "夏梨")]):
        await db.execute_write(
            """
            INSERT INTO characters (id, name, persona_text, enabled, sort_order, created_at, updated_at)
            VALUES (?, ?, ?, 1, ?, ?, ?)
            """,
            (cid, name, f"你是{name}，温柔活泼的小镇居民。", idx, now, now),
        )
        await db.execute_write(
            """
            INSERT INTO character_states (
              character_id, room_id, activity_text, activity_basis,
              energy, mood_joy, mood_anger, mood_sorrow, mood_fear,
              mood_updated_at, sleep_state, busy_until, conditions_json,
              input_epoch, updated_at
            )
            VALUES (?, 'home_living', '闲聊', 'planned', 80, 6.0, 6.0, 6.0, 6.0, ?, 'awake', NULL, '[]', 1, ?)
            """,
            (cid, now, now),
        )
    await db.set_config("user_room_id", "home_living")
    return db, cfg


def test_wave2_dataclasses_match_contract() -> None:
    """Verify exact field names, defaults, and slots=True for all 6 Wave 2 dataclasses."""
    expected_fields = {
        PostTurnScheduleVerdict: [
            "should_revise_schedule",
            "revision_timing",
            "should_revise_outfit",
            "noul_schedule",
            "noul_outfit",
            "trace_id",
        ],
        PostTurnWardrobeVerdict: [
            "has_outfit_change",
            "has_text_gift",
            "matched_item_id",
            "matched_confidence",
            "is_plain_switch",
            "noul_change",
            "noul_gift",
            "trace_id",
        ],
        PostTurnImageVerdict: [
            "should_generate",
            "image_mode",
            "target_char_id",
            "noul_generate",
            "trace_id",
        ],
        PostTurnCurationVerdict: [
            "needs_curation",
            "curation_kind",
            "noul_curate",
            "trace_id",
        ],
        PostTurnEmotionVerdict: [
            "category",
            "intensity",
            "trace_id",
        ],
        PostTurnDecisionBundle: [
            "trace_id",
            "schedule_by_char",
            "wardrobe",
            "image",
            "curation",
            "emotion_by_char",
            "status",
            "aborted_stale",
        ],
    }
    for cls, names in expected_fields.items():
        assert dataclasses.is_dataclass(cls)
        assert "__slots__" in cls.__dict__
        assert [f.name for f in dataclasses.fields(cls)] == names

    bundle = PostTurnDecisionBundle()
    assert bundle.trace_id is None
    assert bundle.schedule_by_char == {}
    assert bundle.wardrobe is None
    assert bundle.image is None
    assert bundle.curation is None
    assert bundle.emotion_by_char == {}
    assert bundle.status == POST_TURN_STATUS_OK
    assert bundle.aborted_stale is False


@pytest.mark.asyncio
async def test_gateway_zero_cost_early_returns() -> None:
    """None client, inactive route, zero active subdomains, image_enabled=False, and code_or_error skip calls."""
    # 1. decision_client is None
    assert await evaluate_post_turn_decisions(None, check_curation=True, user_text="记住我不吃香菜") is None

    # 2. Inactive route -> 0 decide() calls
    inactive_dc = _StubDecisionClient(active=False)
    res = await evaluate_post_turn_decisions(
        inactive_dc,
        user_text="明天去咖啡馆",
        schedule_candidate_char_ids=["char_alpha"],
        check_curation=True,
    )
    assert res is None
    assert inactive_dc.route_checks == ["decision_default"]
    assert len(inactive_dc.calls) == 0

    # 3. Active route, NO active subdomains -> 0 decide() calls
    active_dc = _StubDecisionClient(active=True)
    res2 = await evaluate_post_turn_decisions(
        active_dc,
        user_text="普通消息",
        schedule_candidate_char_ids=[],
        check_wardrobe_text=False,
        check_image=False,
        image_enabled=False,
        check_curation=False,
        emotion_candidate_char_ids=[],
    )
    assert res2 is None
    assert len(active_dc.calls) == 0

    # 4. check_image=True but image_enabled=False -> NO image questions & 0 calls
    res3 = await evaluate_post_turn_decisions(
        active_dc,
        user_text="拍张自拍看看",
        check_image=True,
        image_enabled=False,
    )
    assert res3 is None
    assert len(active_dc.calls) == 0

    # 5. code_or_error user_text suppresses emotion questions completely (0 calls when only emotion active)
    res4 = await evaluate_post_turn_decisions(
        active_dc,
        user_text="Traceback (most recent call last):\nValueError: bad input",
        emotion_candidate_char_ids=["char_alpha"],
    )
    assert res4 is None
    assert len(active_dc.calls) == 0


@pytest.mark.asyncio
async def test_gateway_single_forward_pass_all_subdomains_and_ascii_keys() -> None:
    """Single forward pass bundles all active subdomains with strict ASCII keys and accurate verdict parsing."""
    def _answers(questions: dict[str, Any], _call: dict[str, Any]) -> dict[str, DecisionAnswer]:
        # Verify every question key and choice option key is strictly ASCII [A-Za-z0-9_-]{1,64}
        for qid, q in questions.items():
            assert _ASCII_KEY_RE.fullmatch(qid), f"Non-ASCII question key: {qid!r}"
            if isinstance(q.criteria, dict):
                for opt_k in q.criteria.keys():
                    assert _ASCII_KEY_RE.fullmatch(opt_k), f"Non-ASCII choice key: {opt_k!r}"

        return {
            "sched_rev_0": DecisionAnswer(type="noul", noul=0.86),
            "sched_timing_0": DecisionAnswer(type="choice", choice="future"),
            "sched_outfit_0": DecisionAnswer(type="noul", noul=0.12),
            "outfit_change": DecisionAnswer(type="noul", noul=0.91),
            "text_gift": DecisionAnswer(type="noul", noul=0.04),
            "matched_item": DecisionAnswer(
                type="choice",
                choice="w0",
                probabilities={"w0": 0.93, "none": 0.07},
                confidence=0.93,
            ),
            "is_plain_switch": DecisionAnswer(type="noul", noul=0.88),
            "img_gen": DecisionAnswer(type="noul", noul=0.82),
            "img_mode": DecisionAnswer(type="choice", choice="selfie"),
            "mem_curate": DecisionAnswer(type="noul", noul=0.79),
            "curate_kind": DecisionAnswer(type="choice", choice="correct_or_flip"),
            "emo_0": DecisionAnswer(type="choice", choice="playful_teasing"),
            "emo_int_0": DecisionAnswer(type="choice", choice="mild"),
        }

    dc = _StubDecisionClient(active=True, answers_factory=_answers)
    wardrobe_items = [
        {"id": "wi_white_dress", "name": "奶白针织连衣裙", "category": "outdoor", "description": "温柔米白针织长裙", "archived": False},
        {"id": "wi_hairpin_acc", "name": "珍珠发卡", "category": "accessory", "description": "配饰不应入选", "archived": False},
        {"id": "wi_old_archived", "name": "旧外套", "category": "outdoor", "description": "已归档不应入选", "archived": True},
    ]

    bundle = await evaluate_post_turn_decisions(
        dc,
        room_key="room:home_living",
        channel="in_person",
        user_text="小坏蛋，换上奶白针织裙拍张自拍看看，对了明天下午去咖啡馆，还有我早就戒咖啡改喝茶啦",
        reply_items=[
            {"character_id": "char_alpha", "character_name": "林浅", "content": "好呀我换好了，明天见！"},
        ],
        target_char_ids=["char_alpha"],
        char_names={"char_alpha": "林浅"},
        schedule_candidate_char_ids=["char_alpha"],
        check_wardrobe_text=True,
        single_char_wardrobe_items=wardrobe_items,
        check_image=True,
        image_enabled=True,
        check_curation=True,
        emotion_candidate_char_ids=["char_alpha"],
    )

    assert bundle is not None
    assert len(dc.calls) == 1
    assert dc.calls[0]["purpose"] == "decision_default"
    assert dc.calls[0]["task"] == "post_turn_bundle"

    # Accessory & archived wardrobe items must be excluded from matched_item criteria
    matched_q = dc.calls[0]["questions"]["matched_item"]
    assert set(matched_q.criteria.keys()) == {"w0", "none"}

    # Verify all 5 subdomains parsed accurately
    sv = bundle.schedule_by_char["char_alpha"]
    assert sv.should_revise_schedule is True
    assert sv.revision_timing == "future"
    assert sv.should_revise_outfit is False
    assert sv.noul_schedule == pytest.approx(0.86)
    assert sv.trace_id == "tr_dec_1"

    wv = bundle.wardrobe
    assert wv is not None
    assert wv.has_outfit_change is True
    assert wv.has_text_gift is False
    assert wv.matched_item_id == "wi_white_dress"
    assert wv.matched_confidence == pytest.approx(0.93)
    assert wv.is_plain_switch is True

    iv = bundle.image
    assert iv is not None
    assert iv.should_generate is True
    assert iv.image_mode == "selfie"
    assert iv.noul_generate == pytest.approx(0.82)

    cv = bundle.curation
    assert cv is not None
    assert cv.needs_curation is True
    assert cv.curation_kind == "correct_or_flip"

    ev = bundle.emotion_by_char["char_alpha"]
    assert ev.category == "playful_teasing"
    assert ev.intensity == "mild"


@pytest.mark.asyncio
async def test_gateway_multi_char_image_target_and_privacy_isolation(tmp_path: Path) -> None:
    """Multi-char state includes ONLY <=4 common-visible non-recalled messages (zero private leak)."""
    db, cfg = await _setup_db(tmp_path)
    try:
        timeline = TimelineService(db=db, settings=cfg)
        # Seed 5 shared messages, 1 private char_alpha-only message, and 1 recalled shared message
        for i in range(1, 6):
            await timeline.append_message(
                channel="in_person",
                room_key="room:home_living",
                room_id="home_living",
                sender_type="user",
                sender_id="user",
                visible_char_ids=["char_alpha", "char_beta"],
                content=f"SHARED_MSG_{i}",
            )
        await timeline.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_alpha"],
            content="PRIVATE_ALPHA_SECRET_TOKEN",
        )
        recalled_msg = await timeline.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_alpha", "char_beta"],
            content="RECALLED_SECRET_TOKEN",
        )
        await db.execute_write(
            "UPDATE timeline_messages SET recalled_at = ? WHERE id = ?",
            (utc_now_iso(), recalled_msg["id"]),
        )

        def _answers(questions: dict[str, Any], _call: dict[str, Any]) -> dict[str, DecisionAnswer]:
            assert "img_target" in questions
            assert set(questions["img_target"].criteria.keys()) == {"c0", "c1", "group_scene"}
            assert "matched_item" not in questions
            return {
                "img_gen": DecisionAnswer(type="noul", noul=0.88),
                "img_mode": DecisionAnswer(type="choice", choice="scene"),
                "img_target": DecisionAnswer(type="choice", choice="c1"),
                "emo_0": DecisionAnswer(type="choice", choice="direct_to_char_positive"),
                "emo_int_0": DecisionAnswer(type="choice", choice="moderate"),
                "emo_1": DecisionAnswer(type="choice", choice="neutral"),
                "emo_int_1": DecisionAnswer(type="choice", choice="mild"),
            }

        dc = _StubDecisionClient(active=True, answers_factory=_answers)
        bundle = await evaluate_post_turn_decisions(
            dc,
            db=db,
            room_key="room:home_living",
            channel="in_person",
            user_text="画一张夏梨在窗边看书的画面",
            reply_items=[
                {"character_id": "char_alpha", "character_name": "林浅", "content": "好主意！"},
                {"character_id": "char_beta", "character_name": "夏梨", "content": "我坐窗边啦～"},
            ],
            target_char_ids=["char_alpha", "char_beta"],
            char_names={"char_alpha": "林浅", "char_beta": "夏梨"},
            check_image=True,
            image_enabled=True,
            emotion_candidate_char_ids=["char_alpha", "char_beta"],
        )

        assert bundle is not None
        assert len(dc.calls) == 1
        sent_state = dc.calls[0]["state"]
        # Privacy & recall isolation: private & recalled tokens MUST NOT appear
        assert "PRIVATE_ALPHA_SECRET_TOKEN" not in sent_state
        assert "RECALLED_SECRET_TOKEN" not in sent_state
        # Max 4 recent shared messages: SHARED_MSG_1 trimmed, SHARED_MSG_2..5 present
        assert "SHARED_MSG_1" not in sent_state
        for idx in (2, 3, 4, 5):
            assert f"SHARED_MSG_{idx}" in sent_state

        assert bundle.image is not None
        assert bundle.image.should_generate is True
        assert bundle.image.image_mode == "scene"
        assert bundle.image.target_char_id == "char_beta"

        # Also verify explicit recent_messages list filters out private, recalled, AND missing-visibility items (fail-closed!)
        dc_explicit = _StubDecisionClient(
            active=True,
            answers_factory=lambda _q, _c: {
                "mem_curate": DecisionAnswer(type="noul", noul=0.1),
                "curate_kind": DecisionAnswer(type="choice", choice="none"),
            },
        )
        await evaluate_post_turn_decisions(
            dc_explicit,
            room_key="room:home_living",
            channel="in_person",
            user_text="普通闲聊测试过滤",
            target_char_ids=["char_alpha", "char_beta"],
            recent_messages=[
                {"id": 1, "sender_type": "user", "content": "VISIBLE_TO_BOTH", "visible_char_ids": ["char_alpha", "char_beta"]},
                {"id": 2, "sender_type": "user", "content": "PRIVATE_LIST_LEAK", "visible_char_ids": ["char_alpha"]},
                {"id": 3, "sender_type": "user", "content": "RECALLED_LIST_LEAK", "visible_char_ids": ["char_alpha", "char_beta"], "recalled_at": utc_now_iso()},
                {"id": 4, "sender_type": "user", "content": "MISSING_VIS_FAIL_CLOSED"},
            ],
            check_curation=True,
        )
        assert len(dc_explicit.calls) == 1
        assert "VISIBLE_TO_BOTH" in dc_explicit.calls[0]["state"]
        assert "PRIVATE_LIST_LEAK" not in dc_explicit.calls[0]["state"]
        assert "RECALLED_LIST_LEAK" not in dc_explicit.calls[0]["state"]
        assert "MISSING_VIS_FAIL_CLOSED" not in dc_explicit.calls[0]["state"]

        # Verify _load_recent_room_messages_for_image_intent preserves visible_char_ids on rows & quoted items
        composer = PromptComposer(db=db, settings=cfg, timeline_service=timeline)
        orch_vis = TurnOrchestrator(
            db=db,
            settings=cfg,
            llm_client=_StubChatLLM(),
            prompt_composer=composer,
            timeline_service=timeline,
        )
        first_shared = await db.fetchone(
            "SELECT id, seq, sender_type, sender_id, content, created_at FROM timeline_messages WHERE content = 'SHARED_MSG_1'"
        )
        assert first_shared is not None
        loaded_recent = await orch_vis._load_recent_room_messages_for_image_intent(
            room_key="room:home_living",
            visible_char_ids=["char_alpha", "char_beta"],
            reply_to={
                "id": int(first_shared["id"]),
                "seq": int(first_shared["seq"]),
                "sender_type": "user",
                "sender_id": "user",
                "excerpt": "SHARED_MSG_1",
                "created_at": first_shared["created_at"],
                "recalled": False,
            },
            limit=4,
        )
        assert len(loaded_recent) == 4
        for item in loaded_recent:
            assert "visible_char_ids" in item
            assert set(item["visible_char_ids"]) >= {"char_alpha", "char_beta"}
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_gateway_recall_and_input_epoch_fences_pre_and_post(tmp_path: Path) -> None:
    """Both pre-call and post-call recall / input_epoch fences abort stale verdicts cleanly."""
    db, cfg = await _setup_db(tmp_path)
    try:
        timeline = TimelineService(db=db, settings=cfg)
        msg1 = await timeline.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_alpha"],
            content="明天去公园",
        )
        # 1. Pre-call recall fence -> 0 decide() calls
        await db.execute_write(
            "UPDATE timeline_messages SET recalled_at = ? WHERE id = ?",
            (utc_now_iso(), msg1["id"]),
        )
        dc = _StubDecisionClient(active=True)
        res_pre_recall = await evaluate_post_turn_decisions(
            dc,
            db=db,
            room_key="room:home_living",
            user_text="明天去公园",
            schedule_candidate_char_ids=["char_alpha"],
            trigger_message_id=msg1["id"],
            expected_epochs={"char_alpha": 1},
        )
        assert res_pre_recall is not None
        assert res_pre_recall.aborted_stale is True
        assert res_pre_recall.status == POST_TURN_STATUS_STALE_OR_RECALLED
        assert len(dc.calls) == 0

        # 2. Pre-call stale input_epoch fence -> 0 decide() calls, returns aborted_stale bundle
        msg2 = await timeline.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_alpha"],
            content="明天去海边",
            bump_epoch_for=["char_alpha"],
        )
        res_pre_epoch = await evaluate_post_turn_decisions(
            dc,
            db=db,
            room_key="room:home_living",
            user_text="明天去海边",
            schedule_candidate_char_ids=["char_alpha"],
            trigger_message_id=msg2["id"],
            expected_epochs={"char_alpha": 1},  # stale (current is 2)
        )
        assert res_pre_epoch is not None
        assert res_pre_epoch.aborted_stale is True
        assert res_pre_epoch.status == POST_TURN_STATUS_STALE_OR_RECALLED
        assert len(dc.calls) == 0

        # 3. Post-call recall fence (recalled WHILE decide() is in flight) -> returns aborted_stale bundle
        async def _recall_midflight(_call: dict[str, Any]) -> None:
            await db.execute_write(
                "UPDATE timeline_messages SET recalled_at = ? WHERE id = ?",
                (utc_now_iso(), msg2["id"]),
            )

        dc_mid_recall = _StubDecisionClient(
            active=True,
            on_decide_hook=_recall_midflight,
            answers_factory=lambda _q, _c: {
                "sched_rev_0": DecisionAnswer(type="noul", noul=0.95),
                "sched_timing_0": DecisionAnswer(type="choice", choice="future"),
                "sched_outfit_0": DecisionAnswer(type="noul", noul=0.1),
            },
        )
        res_post_recall = await evaluate_post_turn_decisions(
            dc_mid_recall,
            db=db,
            room_key="room:home_living",
            user_text="明天去海边",
            schedule_candidate_char_ids=["char_alpha"],
            trigger_message_id=msg2["id"],
            expected_epochs={"char_alpha": 2},
        )
        assert len(dc_mid_recall.calls) == 1
        assert res_post_recall is not None
        assert res_post_recall.aborted_stale is True
        assert res_post_recall.status == POST_TURN_STATUS_STALE_OR_RECALLED

        # 4. Post-call epoch bump fence (new message arrives WHILE decide() is in flight) -> returns aborted_stale bundle
        msg3 = await timeline.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_alpha"],
            content="晚上一起散步",
            bump_epoch_for=["char_alpha"],  # epoch is now 3
        )

        async def _bump_epoch_midflight(_call: dict[str, Any]) -> None:
            await timeline.bump_input_epoch(["char_alpha"])  # advances to 4

        dc_mid_epoch = _StubDecisionClient(
            active=True,
            on_decide_hook=_bump_epoch_midflight,
            answers_factory=lambda _q, _c: {
                "sched_rev_0": DecisionAnswer(type="noul", noul=0.95),
                "sched_timing_0": DecisionAnswer(type="choice", choice="future"),
                "sched_outfit_0": DecisionAnswer(type="noul", noul=0.1),
            },
        )
        res_post_epoch = await evaluate_post_turn_decisions(
            dc_mid_epoch,
            db=db,
            room_key="room:home_living",
            user_text="晚上一起散步",
            schedule_candidate_char_ids=["char_alpha"],
            trigger_message_id=msg3["id"],
            expected_epochs={"char_alpha": 3},
        )
        assert len(dc_mid_epoch.calls) == 1
        assert res_post_epoch is not None
        assert res_post_epoch.aborted_stale is True
        assert res_post_epoch.status == POST_TURN_STATUS_STALE_OR_RECALLED
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_gateway_semaphore_concurrency_cap_and_timeout_fallback(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Dedicated background semaphore caps concurrency to 4; timeout/error logs WARNING and returns None."""
    dc_slow = _StubDecisionClient(
        active=True,
        delay_s=0.08,
        answers_factory=lambda _q, _c: {
            "mem_curate": DecisionAnswer(type="noul", noul=0.1),
            "curate_kind": DecisionAnswer(type="choice", choice="none"),
        },
    )
    results = await asyncio.gather(
        *[
            evaluate_post_turn_decisions(
                dc_slow,
                room_key=f"room:r{i}",
                user_text="其实我改喝茶了",
                check_curation=True,
                timeout_s=2.0,
            )
            for i in range(6)
        ]
    )
    assert all(r is not None for r in results)
    assert dc_slow.peak_in_flight <= POST_TURN_DECISION_MAX_CONCURRENCY

    # Timeout never raises -> returns None with WARNING
    dc_timeout = _StubDecisionClient(active=True, delay_s=0.6)
    with caplog.at_level(logging.WARNING, logger=ptd_mod.logger.name):
        timed_out = await evaluate_post_turn_decisions(
            dc_timeout,
            room_key="room:home_living",
            user_text="明天去公园",
            schedule_candidate_char_ids=["char_alpha"],
            timeout_s=0.2,
        )
    assert timed_out is None
    assert any("timed out" in r.getMessage() for r in caplog.records)

    # Upstream AppError never raises -> returns None with WARNING
    caplog.clear()
    dc_err = _StubDecisionClient(
        active=True,
        raise_exc=AppError("ERR_DECISION_NETWORK", "network boom", status_code=502),
    )
    with caplog.at_level(logging.WARNING, logger=ptd_mod.logger.name):
        errored = await evaluate_post_turn_decisions(
            dc_err,
            room_key="room:home_living",
            user_text="明天去公园",
            schedule_candidate_char_ids=["char_alpha"],
        )
    assert errored is None
    assert any("ERR_DECISION_NETWORK" in r.getMessage() for r in caplog.records)


@pytest.mark.asyncio
async def test_turn_orchestrator_zero_ttft_bundled_fanout_and_curation_recall(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TurnOrchestrator preserves 0ms TTFT, runs 1 room-level decision, fans out verdicts, and recalls missed curation."""
    db, cfg = await _setup_db(tmp_path)
    try:
        timeline = TimelineService(db=db, settings=cfg)
        prompt_composer = PromptComposer(db=db, settings=cfg, timeline_service=timeline)
        image_gen_service = ImageGenService(db=db, settings=cfg)
        await image_gen_service.update_config({"enabled": True})

        # Recording hook spies accepting exact Wave 2 contract kwargs
        schedule_calls: list[dict[str, Any]] = []
        mood_calls: list[dict[str, Any]] = []
        curate_calls: list[dict[str, Any]] = []
        wardrobe_calls: list[dict[str, Any]] = []
        image_gen_calls: list[dict[str, Any]] = []

        class _SpySchedule:
            async def revise_from_interaction(self, char_id: str, user_text: str, **kwargs: Any) -> dict[str, Any]:
                schedule_calls.append({"char_id": char_id, "user_text": user_text, **kwargs})
                return {"revised": False, "skipped_reason": "spy"}

        class _SpyState:
            async def settle_interaction(self, char_id: str, user_text: str, *, pre_emotion: Any = None) -> dict[str, Any]:
                mood_calls.append({"char_id": char_id, "user_text": user_text, "pre_emotion": pre_emotion})
                return {"category": getattr(pre_emotion, "category", "neutral")}

        class _SpySummarizer:
            ws_hub = None

            async def curate_from_correction(
                self,
                char_id: str,
                user_text: str,
                *,
                recent_injected_ids: list[int] | None = None,
                message_id: int | None = None,
                pre_decision: Any = None,
            ) -> dict[str, Any]:
                curate_calls.append(
                    {
                        "char_id": char_id,
                        "user_text": user_text,
                        "message_id": message_id,
                        "pre_decision": pre_decision,
                    }
                )
                return {"ok": True, "mutated": False}

            async def summarize_character_batch(self, char_id: str, *, force: bool = False) -> dict[str, Any]:
                return {"summarized": False}

        class _SpyWardrobe:
            async def process_chat_turn(self, **kwargs: Any) -> dict[str, Any]:
                wardrobe_calls.append(dict(kwargs))
                return {"processed": False}

        async def _spy_gen_image(**kwargs: Any) -> dict[str, Any]:
            image_gen_calls.append(dict(kwargs))
            return {"ok": True}

        monkeypatch.setattr(to_mod, "generate_image_for_message", _spy_gen_image)

        # Intentionally add 0.35s delay inside post-turn decision to prove 0ms impact on TTFT/stream done!
        def _answers(questions: dict[str, Any], _call: dict[str, Any]) -> dict[str, DecisionAnswer]:
            ans: dict[str, DecisionAnswer] = {}
            for qid in questions:
                if qid.startswith("sched_rev_"):
                    ans[qid] = DecisionAnswer(type="noul", noul=0.80)
                elif qid.startswith("sched_timing_"):
                    ans[qid] = DecisionAnswer(type="choice", choice="future")
                elif qid.startswith("sched_outfit_"):
                    ans[qid] = DecisionAnswer(type="noul", noul=0.10)
                elif qid == "outfit_change":
                    ans[qid] = DecisionAnswer(type="noul", noul=0.85)
                elif qid == "text_gift":
                    ans[qid] = DecisionAnswer(type="noul", noul=0.05)
                elif qid == "img_gen":
                    ans[qid] = DecisionAnswer(type="noul", noul=0.10)  # reject image!
                elif qid == "img_mode":
                    ans[qid] = DecisionAnswer(type="choice", choice="selfie")
                elif qid == "img_target":
                    ans[qid] = DecisionAnswer(type="choice", choice="c0")
                elif qid == "mem_curate":
                    ans[qid] = DecisionAnswer(type="noul", noul=0.90)  # recall missed curation!
                elif qid == "curate_kind":
                    ans[qid] = DecisionAnswer(type="choice", choice="correct_or_flip")
                elif qid.startswith("emo_int_"):
                    ans[qid] = DecisionAnswer(type="choice", choice="mild")
                elif qid.startswith("emo_"):
                    ans[qid] = DecisionAnswer(type="choice", choice="playful_teasing")
            return ans

        dc = _StubDecisionClient(active=True, delay_s=0.35, answers_factory=_answers)
        orchestrator = TurnOrchestrator(
            db=db,
            settings=cfg,
            llm_client=_StubChatLLM(),
            prompt_composer=prompt_composer,
            timeline_service=timeline,
            state_service=_SpyState(),
            schedule_service=_SpySchedule(),
            memory_summarizer=_SpySummarizer(),
            wardrobe_service=_SpyWardrobe(),
            image_gen_service=image_gen_service,
            decision_client=dc,
        )

        # User text intentionally does NOT trigger 0ms turn_router should_curate, yet triggers schedule/wardrobe/image
        t0 = time.monotonic()
        first_token_elapsed: float | None = None
        events: list[dict[str, Any]] = []
        async for evt in orchestrator.send_turn(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            visible_char_ids=["char_alpha", "char_beta"],
            content="明天去咖啡馆前先换套衣服吧，顺便发张自拍看看，对了小坏蛋我早戒咖啡喝茶了",
        ):
            events.append(evt)
            if evt.get("type") == "content_delta" and first_token_elapsed is None:
                first_token_elapsed = time.monotonic() - t0
        stream_done_elapsed = time.monotonic() - t0

        # 0ms TTFT proof: streaming completed well before the 0.35s post-turn decision delay!
        assert first_token_elapsed is not None
        assert first_token_elapsed < 0.25, f"TTFT blocked by post-turn decision: {first_token_elapsed:.3f}s"
        assert stream_done_elapsed < 0.28, f"Stream completion blocked by post-turn decision: {stream_done_elapsed:.3f}s"

        await orchestrator.flush_post_turn_tasks(timeout=5.0)

        # Exactly ONE bundled post-turn decision call for the entire 2-character room turn!
        assert len(dc.calls) == 1

        # All 2 characters received pre_decision for schedule, pre_emotion for mood, and recalled curation!
        assert len(schedule_calls) == 2
        for call in schedule_calls:
            assert isinstance(call["pre_decision"], PostTurnScheduleVerdict)
            assert call["pre_decision"].should_revise_schedule is True
            assert call["pre_decision"].revision_timing == "future"

        assert len(mood_calls) == 2
        for call in mood_calls:
            assert isinstance(call["pre_emotion"], PostTurnEmotionVerdict)
            assert call["pre_emotion"].category == "playful_teasing"
            assert call["pre_emotion"].intensity == "mild"

        # Curation was triggered for both characters even though 0ms router had should_curate=False!
        assert len(curate_calls) == 2
        for call in curate_calls:
            assert isinstance(call["pre_decision"], PostTurnCurationVerdict)
            assert call["pre_decision"].needs_curation is True
            assert call["pre_decision"].curation_kind == "correct_or_flip"

        # Wardrobe received pre_decision
        assert len(wardrobe_calls) == 1
        assert isinstance(wardrobe_calls[0]["pre_decision"], PostTurnWardrobeVerdict)
        assert wardrobe_calls[0]["pre_decision"].has_outfit_change is True

        # Image generation was rejected by bundle.image.should_generate=False -> 0 image gen calls!
        assert len(image_gen_calls) == 0
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_image_disabled_checked_before_intent_and_decision(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When image_gen_service is disabled, detect_chat_image_intent is NOT called and img_* is omitted."""
    db, cfg = await _setup_db(tmp_path)
    try:
        timeline = TimelineService(db=db, settings=cfg)
        prompt_composer = PromptComposer(db=db, settings=cfg, timeline_service=timeline)
        image_gen_service = ImageGenService(db=db, settings=cfg)
        await image_gen_service.update_config({"enabled": False})

        detect_calls: list[str] = []

        def _spy_detect(user_text: str, **_kwargs: Any) -> tuple[str | None, str]:
            detect_calls.append(user_text)
            return "selfie", "selfie:spy"

        monkeypatch.setattr(to_mod, "detect_chat_image_intent", _spy_detect)

        dc = _StubDecisionClient(
            active=True,
            answers_factory=lambda _q, _c: {
                "emo_0": DecisionAnswer(type="choice", choice="neutral"),
                "emo_int_0": DecisionAnswer(type="choice", choice="mild"),
            },
        )
        orchestrator = TurnOrchestrator(
            db=db,
            settings=cfg,
            llm_client=_StubChatLLM(default_reply="好的没问题～"),
            prompt_composer=prompt_composer,
            timeline_service=timeline,
            state_service=StateService(db=db, settings=cfg),
            image_gen_service=image_gen_service,
            decision_client=dc,
        )

        await db.execute_write(
            "UPDATE character_states SET room_id = 'home_kitchen' WHERE character_id = 'char_alpha'"
        )
        async for _ in orchestrator.send_turn(
            channel="phone",
            room_key="phone:dm:char_alpha",
            visible_char_ids=["char_alpha"],
            content="发张自拍给我看看吧",
        ):
            pass
        await orchestrator.flush_post_turn_tasks(timeout=5.0)

        # Image disabled -> ZERO calls to detect_chat_image_intent and ZERO img_* questions!
        assert detect_calls == []
        assert len(dc.calls) == 1
        qkeys = set(dc.calls[0]["questions"].keys())
        assert "img_gen" not in qkeys
        assert "img_mode" not in qkeys
        assert "img_target" not in qkeys
    finally:
        await db.close()


@pytest.mark.skipif(not _HAS_FASTAPI, reason="fastapi not installed in local environment")
def test_main_create_app_injects_decision_client_into_all_wave2_services(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """create_app() lifespan wires the shared DecisionClient into all 9 Wave 2 services."""
    monkeypatch.setenv("RP_TOWN_DISABLE_SCHEDULER", "1")
    cfg = Settings(data_dir=tmp_path / "app_data")
    app = create_app(cfg)
    with TestClient(app):
        container = app.state.container
        dc = container.decision_client
        assert dc is not None
        assert getattr(container.schedule_service, "decision_client", None) is dc
        assert getattr(container.state_service, "decision_client", None) is dc
        assert getattr(container.rest_gate, "decision_client", None) is dc
        assert getattr(container.tv_service, "decision_client", None) is dc
        assert getattr(container.tv_service.discover_service, "decision_client", None) is dc
        assert getattr(container.encounter_service, "decision_client", None) is dc
        assert getattr(container.background_life, "decision_client", None) is dc
        assert getattr(container.turn_orchestrator, "decision_client", None) is dc
        assert getattr(container.proactive_engine, "decision_client", None) is dc
        assert getattr(container.proactive_engine.persona_judge, "decision_client", None) is dc


@pytest.mark.asyncio
async def test_turn_orchestrator_real_services_zero_llm_schedule_skip_and_wardrobe_direct_switch(
    tmp_path: Path,
) -> None:
    """Real ScheduleService + StateService + WardrobeService + MemorySummarizer consume bundle with 0 utility LLM calls."""
    db, cfg = await _setup_db(tmp_path)
    try:
        timeline = TimelineService(db=db, settings=cfg)
        prompt_composer = PromptComposer(db=db, settings=cfg, timeline_service=timeline)
        state_service = StateService(db=db, settings=cfg)

        # Seed a non-accessory wardrobe item for char_alpha
        dress_item = await create_wardrobe_item(
            db,
            "char_alpha",
            name="奶白针织连衣裙",
            category="outdoor",
            description="柔软米白色针织连衣裙",
            visual_tags="cream knit dress",
        )

        class _StrictZeroCompleteLLM(_StubChatLLM):
            def __init__(self) -> None:
                super().__init__(default_reply="好呀，我这就换上奶白针织连衣裙！")
                self.complete_calls: list[dict[str, Any]] = []

            async def complete(self, **kwargs: Any) -> LLMResult:
                self.complete_calls.append(dict(kwargs))
                raise AssertionError(f"Utility LLM complete() should NOT be called: {kwargs.get('purpose')}")

        llm = _StrictZeroCompleteLLM()

        def _answers(questions: dict[str, Any], _call: dict[str, Any]) -> dict[str, DecisionAnswer]:
            ans: dict[str, DecisionAnswer] = {}
            for qid in questions:
                if qid.startswith("sched_rev_"):
                    ans[qid] = DecisionAnswer(type="noul", noul=0.08)  # Gate 1.5 skips schedule LLM!
                elif qid.startswith("sched_timing_"):
                    ans[qid] = DecisionAnswer(type="choice", choice="none")
                elif qid.startswith("sched_outfit_"):
                    ans[qid] = DecisionAnswer(type="noul", noul=0.05)
                elif qid == "outfit_change":
                    ans[qid] = DecisionAnswer(type="noul", noul=0.92)
                elif qid == "text_gift":
                    ans[qid] = DecisionAnswer(type="noul", noul=0.02)
                elif qid == "matched_item":
                    ans[qid] = DecisionAnswer(
                        type="choice",
                        choice="w0",
                        probabilities={"w0": 0.94, "none": 0.06},
                        confidence=0.94,
                    )
                elif qid == "is_plain_switch":
                    ans[qid] = DecisionAnswer(type="noul", noul=0.91)
                elif qid == "mem_curate":
                    ans[qid] = DecisionAnswer(type="noul", noul=0.04)  # Skips curation LLM!
                elif qid == "curate_kind":
                    ans[qid] = DecisionAnswer(type="choice", choice="none")
                elif qid.startswith("emo_int_"):
                    ans[qid] = DecisionAnswer(type="choice", choice="moderate")
                elif qid.startswith("emo_"):
                    ans[qid] = DecisionAnswer(type="choice", choice="playful_teasing")
            return ans

        dc = _StubDecisionClient(active=True, answers_factory=_answers)
        schedule_service = ScheduleService(db=db, settings=cfg, llm_client=llm, decision_client=dc)
        wardrobe_service = WardrobeService(db=db, settings=cfg, llm_client=llm)
        summarizer = MemorySummarizer(db=db, settings=cfg, llm_client=llm)

        orchestrator = TurnOrchestrator(
            db=db,
            settings=cfg,
            llm_client=llm,
            prompt_composer=prompt_composer,
            timeline_service=timeline,
            state_service=state_service,
            schedule_service=schedule_service,
            memory_summarizer=summarizer,
            wardrobe_service=wardrobe_service,
            decision_client=dc,
        )

        # User text hits schedule Gate 1 ("明天" / "咖啡馆") AND wardrobe Gate 1 ("换上") AND playful teasing!
        async for _ in orchestrator.send_turn(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            visible_char_ids=["char_alpha"],
            content="大笨蛋，我昨天路过咖啡馆啦，对了快换上那件奶白针织连衣裙给我看看",
        ):
            pass
        await orchestrator.flush_post_turn_tasks(timeout=5.0)

        # Exactly 1 bundled post-turn decision call and ZERO utility LLM complete() calls!
        assert len(dc.calls) == 1
        assert llm.complete_calls == []

        # Single-char high-confidence direct switch updated char_alpha's current outfit!
        cur_outfit = await get_current_outfit(db, "char_alpha")
        assert cur_outfit is not None
        assert cur_outfit.get("wardrobe_item_id") == dress_item["id"]

        # StateService settled playful_teasing -> joy increased gently above 6.0, anger/sorrow stayed 6.0!
        st = await state_service.get_state("char_alpha")
        assert st["mood_joy"] > 6.0
        assert st["mood_anger"] == pytest.approx(6.0)
        assert st["mood_sorrow"] == pytest.approx(6.0)
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_bundle_pre_eval_exception_still_fans_out_native_hooks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """An unexpected exception in _bundle_runner pre-eval MUST NOT swallow normal post-turn hooks."""
    db, cfg = await _setup_db(tmp_path)
    try:
        timeline = TimelineService(db=db, settings=cfg)
        prompt_composer = PromptComposer(db=db, settings=cfg, timeline_service=timeline)

        mood_calls: list[str] = []
        schedule_calls: list[str] = []
        wardrobe_calls: list[str] = []

        class _SpyState:
            async def settle_interaction(self, char_id: str, user_text: str, **_kwargs: Any) -> dict[str, Any]:
                mood_calls.append(char_id)
                return {"category": "neutral"}

        class _SpySchedule:
            async def revise_from_interaction(self, char_id: str, user_text: str, **_kwargs: Any) -> dict[str, Any]:
                schedule_calls.append(char_id)
                return {"revised": False}

        class _SpyWardrobe:
            async def process_chat_turn(self, **kwargs: Any) -> dict[str, Any]:
                wardrobe_calls.append(str(kwargs.get("room_key") or ""))
                return {"processed": False}

        dc = _StubDecisionClient(active=True)
        orchestrator = TurnOrchestrator(
            db=db,
            settings=cfg,
            llm_client=_StubChatLLM(default_reply="好的～"),
            prompt_composer=prompt_composer,
            timeline_service=timeline,
            state_service=_SpyState(),
            schedule_service=_SpySchedule(),
            wardrobe_service=_SpyWardrobe(),
            decision_client=dc,
        )

        async def _boom(*_args: Any, **_kwargs: Any) -> list[str]:
            raise RuntimeError("synthetic pre-eval failure")

        monkeypatch.setattr(orchestrator, "_detect_schedule_gate1_candidates", _boom)

        with caplog.at_level(logging.WARNING, logger=to_mod.logger.name):
            async for _ in orchestrator.send_turn(
                channel="in_person",
                room_key="room:home_living",
                room_id="home_living",
                visible_char_ids=["char_alpha"],
                content="明天下午见呀",
            ):
                pass
            await orchestrator.flush_post_turn_tasks(timeout=5.0)

        assert mood_calls == ["char_alpha"]
        assert schedule_calls == ["char_alpha"]
        assert wardrobe_calls == ["room:home_living"]
        assert any("pre-evaluation failed" in r.getMessage() for r in caplog.records)
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_multi_char_stream_error_and_disconnect_flush_first_char_deferred_hooks(
    tmp_path: Path,
) -> None:
    """When speaker #2 fails or generator closes after speaker #1 persisted, speaker #1 hooks still run."""
    db, cfg = await _setup_db(tmp_path)
    try:
        timeline = TimelineService(db=db, settings=cfg)
        prompt_composer = PromptComposer(db=db, settings=cfg, timeline_service=timeline)

        mood_calls: list[str] = []

        class _SpyState:
            async def settle_interaction(self, char_id: str, user_text: str, **_kwargs: Any) -> dict[str, Any]:
                mood_calls.append(char_id)
                return {"category": "neutral"}

        class _SecondCharExplodesLLM:
            async def stream_chat(self, *, character_id: str | None = None, **_kwargs: Any) -> AsyncIterator[LLMStreamChunk]:
                if character_id == "char_beta":
                    raise RuntimeError("speaker 2 exploded")
                yield LLMStreamChunk(kind="content", delta="我先回复啦！")
                yield LLMStreamChunk(
                    kind="done",
                    result=LLMResult(
                        content="我先回复啦！",
                        thought_content="",
                        raw_reasoning="",
                        trace_id="tr_first_ok",
                        provider_id="stub",
                        model_id="stub",
                    ),
                )

        orchestrator = TurnOrchestrator(
            db=db,
            settings=cfg,
            llm_client=_SecondCharExplodesLLM(),
            prompt_composer=prompt_composer,
            timeline_service=timeline,
            state_service=_SpyState(),
        )

        # Case A: speaker #2 LLM stream errors (caught as SSE error event -> aborted=True)
        # -> speaker #1 deferred mood hook still flushed!
        msg_a = await timeline.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_alpha", "char_beta"],
            content="今天辛苦啦",
        )
        events_a = [
            evt
            async for evt in orchestrator._run_character_responses(
                channel="in_person",
                room_key="room:home_living",
                room_id="home_living",
                visible_char_ids=["char_alpha", "char_beta"],
                target_char_ids=["char_alpha", "char_beta"],
                extra_dynamic=None,
                cancel_event=None,
                use_air_coordinator=False,
                user_content="今天辛苦啦",
                trigger_message_id=msg_a["id"],
            )
        ]
        assert any(e.get("type") == "error" and e.get("character_id") == "char_beta" for e in events_a)
        await orchestrator.flush_post_turn_tasks(timeout=5.0)
        assert mood_calls == ["char_alpha"]

        # Case B: unhandled RuntimeError propagates out of speaker #2 prompt composition
        # -> `_run_character_responses` finally wrapper still flushes speaker #1 deferred hooks!
        mood_calls.clear()
        msg_b = await timeline.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_alpha", "char_beta"],
            content="今天也辛苦啦",
        )

        class _ExplodingSecondPromptComposer:
            async def build(self, *, character_id: str, **kwargs: Any) -> Any:
                if character_id == "char_beta":
                    raise RuntimeError("speaker 2 prompt exploded")
                return await prompt_composer.build(character_id=character_id, **kwargs)

        orch_unhandled = TurnOrchestrator(
            db=db,
            settings=cfg,
            llm_client=_StubChatLLM(default_reply="我先说完！"),
            prompt_composer=_ExplodingSecondPromptComposer(),
            timeline_service=timeline,
            state_service=_SpyState(),
        )
        with pytest.raises(RuntimeError, match="speaker 2 prompt exploded"):
            async for _ in orch_unhandled._run_character_responses(
                channel="in_person",
                room_key="room:home_living",
                room_id="home_living",
                visible_char_ids=["char_alpha", "char_beta"],
                target_char_ids=["char_alpha", "char_beta"],
                extra_dynamic=None,
                cancel_event=None,
                use_air_coordinator=False,
                user_content="今天也辛苦啦",
                trigger_message_id=msg_b["id"],
            ):
                pass
        await orch_unhandled.flush_post_turn_tasks(timeout=5.0)
        assert mood_calls == ["char_alpha"]

        # Case C: consumer closes generator right after speaker #1 character_done (GeneratorExit)
        mood_calls.clear()
        msg_c = await timeline.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_alpha", "char_beta"],
            content="抱抱你",
        )
        orch_close = TurnOrchestrator(
            db=db,
            settings=cfg,
            llm_client=_StubChatLLM(default_reply="好呀～"),
            prompt_composer=prompt_composer,
            timeline_service=timeline,
            state_service=_SpyState(),
        )
        gen = orch_close._run_character_responses(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            visible_char_ids=["char_alpha", "char_beta"],
            target_char_ids=["char_alpha", "char_beta"],
            extra_dynamic=None,
            cancel_event=None,
            use_air_coordinator=False,
            user_content="抱抱你",
            trigger_message_id=msg_c["id"],
        )
        async for evt in gen:
            if evt.get("type") == "character_done" and evt.get("character_id") == "char_alpha":
                await gen.aclose()
                break
        await orch_close.flush_post_turn_tasks(timeout=5.0)
        assert mood_calls == ["char_alpha"]
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_bundle_timeout_prevents_standalone_decision_storm_and_recall_aborts_fanout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bundle timeout passes allow_standalone_decision=False (max 1 decide call); recalled trigger aborts all hooks."""
    db, cfg = await _setup_db(tmp_path)
    try:
        timeline = TimelineService(db=db, settings=cfg)
        prompt_composer = PromptComposer(db=db, settings=cfg, timeline_service=timeline)

        # Part A: Bundle timeout MUST NOT trigger secondary standalone decisions in ScheduleService / wardrobe_ai
        monkeypatch.setattr(ptd_mod, "DEFAULT_POST_TURN_DECISION_TIMEOUT_S", 0.2)
        dc_timeout = _StubDecisionClient(active=True, delay_s=0.6)

        sched_standalone_flags: list[bool] = []
        wardrobe_standalone_flags: list[tuple[bool, bool]] = []

        class _SpyScheduleStormGuard:
            async def revise_from_interaction(
                self,
                char_id: str,
                user_text: str,
                *,
                pre_decision: Any = None,
                allow_standalone_decision: bool = True,
                **_kwargs: Any,
            ) -> dict[str, Any]:
                sched_standalone_flags.append(allow_standalone_decision)
                return {"revised": False, "skipped_reason": "spy"}

        class _SpyWardrobeStormGuard:
            async def process_chat_turn(
                self,
                *,
                pre_decision: Any = None,
                decision_client: Any = None,
                allow_standalone_decision: bool = True,
                **_kwargs: Any,
            ) -> dict[str, Any]:
                wardrobe_standalone_flags.append((allow_standalone_decision, decision_client is not None))
                return {"processed": False}

        orch_timeout = TurnOrchestrator(
            db=db,
            settings=cfg,
            llm_client=_StubChatLLM(default_reply="好呀，明天去咖啡馆顺便换件衣服！"),
            prompt_composer=prompt_composer,
            timeline_service=timeline,
            state_service=StateService(db=db, settings=cfg),
            schedule_service=_SpyScheduleStormGuard(),
            wardrobe_service=_SpyWardrobeStormGuard(),
            decision_client=dc_timeout,
        )

        async for _ in orch_timeout.send_turn(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            visible_char_ids=["char_alpha", "char_beta"],
            content="明天下午去咖啡馆，顺便换件衣服",
        ):
            pass
        await orch_timeout.flush_post_turn_tasks(timeout=5.0)

        assert len(dc_timeout.calls) == 1
        assert dc_timeout.calls[0]["task"] == "post_turn_bundle"
        assert sched_standalone_flags == [False, False]
        assert wardrobe_standalone_flags == [(False, False)]

        # Also verify with REAL ScheduleService + REAL WardrobeService (zero secondary decide calls!)
        dc_timeout_real = _StubDecisionClient(active=True, delay_s=0.6)

        class _ZeroCompleteChatLLM(_StubChatLLM):
            async def complete(self, **_kwargs: Any) -> LLMResult:
                return LLMResult(
                    content='{"changes": [], "gift": {"is_clothing_gift": false}, "revisions": []}',
                    thought_content="",
                    raw_reasoning="",
                    trace_id="tr_fallback_util",
                    provider_id="stub",
                    model_id="stub-util",
                )

        real_llm = _ZeroCompleteChatLLM(default_reply="好呀，明天去咖啡馆顺便换件衣服！")
        real_sched = ScheduleService(db=db, settings=cfg, llm_client=real_llm, decision_client=dc_timeout_real)
        real_wardrobe = WardrobeService(db=db, settings=cfg, llm_client=real_llm)
        orch_real_timeout = TurnOrchestrator(
            db=db,
            settings=cfg,
            llm_client=real_llm,
            prompt_composer=prompt_composer,
            timeline_service=timeline,
            state_service=StateService(db=db, settings=cfg),
            schedule_service=real_sched,
            wardrobe_service=real_wardrobe,
            decision_client=dc_timeout_real,
        )
        async for _ in orch_real_timeout.send_turn(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            visible_char_ids=["char_alpha", "char_beta"],
            content="明天下午去咖啡馆，顺便换件衣服",
        ):
            pass
        await orch_real_timeout.flush_post_turn_tasks(timeout=5.0)
        assert [c["task"] for c in dc_timeout_real.calls] == ["post_turn_bundle"]

        # Part B: Recalling trigger_message_id mid-decision aborts ALL fan-out hooks (including mood & curate)
        monkeypatch.setattr(ptd_mod, "DEFAULT_POST_TURN_DECISION_TIMEOUT_S", 3.5)
        mood_after_recall: list[str] = []
        curate_after_recall: list[str] = []
        sched_after_recall: list[str] = []
        wardrobe_after_recall: list[str] = []

        class _SpyMoodRecall:
            async def settle_interaction(self, char_id: str, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
                mood_after_recall.append(char_id)
                return {"category": "neutral"}

        class _SpyCurateRecall:
            ws_hub = None

            async def curate_from_correction(self, char_id: str, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
                curate_after_recall.append(char_id)
                return {"ok": True, "mutated": False}

            async def summarize_character_batch(self, char_id: str, **_kwargs: Any) -> dict[str, Any]:
                return {"summarized": False}

        class _SpySchedRecall:
            async def revise_from_interaction(self, char_id: str, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
                sched_after_recall.append(char_id)
                return {"revised": False}

        class _SpyWardrobeRecall:
            async def process_chat_turn(self, **kwargs: Any) -> dict[str, Any]:
                wardrobe_after_recall.append(str(kwargs.get("room_key") or ""))
                return {"processed": False}

        captured_user_msg_id: dict[str, int | None] = {"id": None}

        async def _recall_trigger_mid_decision(_call: dict[str, Any]) -> None:
            if captured_user_msg_id["id"] is not None:
                await db.execute_write(
                    "UPDATE timeline_messages SET recalled_at = ? WHERE id = ?",
                    (utc_now_iso(), captured_user_msg_id["id"]),
                )

        dc_recall = _StubDecisionClient(
            active=True,
            on_decide_hook=_recall_trigger_mid_decision,
            answers_factory=lambda _q, _c: {
                "mem_curate": DecisionAnswer(type="noul", noul=0.95),
                "curate_kind": DecisionAnswer(type="choice", choice="explicit_pin"),
                "emo_0": DecisionAnswer(type="choice", choice="direct_to_char_positive"),
                "emo_int_0": DecisionAnswer(type="choice", choice="strong"),
            },
        )
        orch_recall = TurnOrchestrator(
            db=db,
            settings=cfg,
            llm_client=_StubChatLLM(default_reply="记住啦～"),
            prompt_composer=prompt_composer,
            timeline_service=timeline,
            state_service=_SpyMoodRecall(),
            schedule_service=_SpySchedRecall(),
            memory_summarizer=_SpyCurateRecall(),
            wardrobe_service=_SpyWardrobeRecall(),
            decision_client=dc_recall,
        )
        async for evt in orch_recall.send_turn(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            visible_char_ids=["char_alpha"],
            content="记住我不吃香菜，好喜欢你呀",
        ):
            if evt.get("type") == "user_saved":
                captured_user_msg_id["id"] = int(evt["message_id"])
        await orch_recall.flush_post_turn_tasks(timeout=5.0)

        assert captured_user_msg_id["id"] is not None
        assert mood_after_recall == []
        assert curate_after_recall == []
        assert sched_after_recall == []
        assert wardrobe_after_recall == []
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_p1_1_stale_input_epoch_aborts_entire_fanout_with_and_without_decision(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[P1-1] Bumping input_epoch (without recalling trigger msg) aborts ALL fan-out hooks including mood & curate."""
    db, cfg = await _setup_db(tmp_path)
    try:
        timeline = TimelineService(db=db, settings=cfg)
        prompt_composer = PromptComposer(db=db, settings=cfg, timeline_service=timeline)
        image_gen_service = ImageGenService(db=db, settings=cfg)
        await image_gen_service.update_config({"enabled": True})

        mood_calls: list[str] = []
        curate_calls: list[str] = []
        sched_calls: list[str] = []
        wardrobe_calls: list[str] = []
        image_calls: list[dict[str, Any]] = []

        class _SpyMood:
            async def settle_interaction(self, char_id: str, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
                mood_calls.append(char_id)
                return {"category": "neutral"}

        class _SpyCurate:
            ws_hub = None

            async def curate_from_correction(self, char_id: str, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
                curate_calls.append(char_id)
                return {"ok": True, "mutated": False}

            async def summarize_character_batch(self, char_id: str, **_kwargs: Any) -> dict[str, Any]:
                return {"summarized": False}

        class _SpySched:
            async def revise_from_interaction(self, char_id: str, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
                sched_calls.append(char_id)
                return {"revised": False}

        class _SpyWardrobe:
            async def process_chat_turn(self, **kwargs: Any) -> dict[str, Any]:
                wardrobe_calls.append(str(kwargs.get("room_key") or ""))
                return {"processed": False}

        async def _spy_gen_image(**kwargs: Any) -> dict[str, Any]:
            image_calls.append(dict(kwargs))
            return {"ok": True}

        monkeypatch.setattr(to_mod, "generate_image_for_message", _spy_gen_image)

        # Case A: With active decision_client — bump input_epoch mid-decision while recalled_at remains NULL
        async def _bump_epoch_mid_decision(_call: dict[str, Any]) -> None:
            await timeline.bump_input_epoch(["char_alpha"])

        dc_bump = _StubDecisionClient(
            active=True,
            on_decide_hook=_bump_epoch_mid_decision,
            answers_factory=lambda _q, _c: {
                "sched_rev_0": DecisionAnswer(type="noul", noul=0.92),
                "sched_timing_0": DecisionAnswer(type="choice", choice="future"),
                "sched_outfit_0": DecisionAnswer(type="noul", noul=0.10),
                "outfit_change": DecisionAnswer(type="noul", noul=0.90),
                "text_gift": DecisionAnswer(type="noul", noul=0.05),
                "img_gen": DecisionAnswer(type="noul", noul=0.95),
                "img_mode": DecisionAnswer(type="choice", choice="selfie"),
                "mem_curate": DecisionAnswer(type="noul", noul=0.95),
                "curate_kind": DecisionAnswer(type="choice", choice="explicit_pin"),
                "emo_0": DecisionAnswer(type="choice", choice="direct_to_char_positive"),
                "emo_int_0": DecisionAnswer(type="choice", choice="strong"),
            },
        )
        orch_a = TurnOrchestrator(
            db=db,
            settings=cfg,
            llm_client=_StubChatLLM(default_reply="好呀，我换上白裙子明天见！"),
            prompt_composer=prompt_composer,
            timeline_service=timeline,
            state_service=_SpyMood(),
            schedule_service=_SpySched(),
            memory_summarizer=_SpyCurate(),
            wardrobe_service=_SpyWardrobe(),
            image_gen_service=image_gen_service,
            decision_client=dc_bump,
        )
        async for _ in orch_a.send_turn(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            visible_char_ids=["char_alpha"],
            content="记住我不吃香菜，明天去咖啡馆，换上白裙子发张自拍给我看看",
        ):
            pass
        await orch_a.flush_post_turn_tasks(timeout=5.0)

        assert len(dc_bump.calls) == 1
        assert mood_calls == []
        assert curate_calls == []
        assert sched_calls == []
        assert wardrobe_calls == []
        assert image_calls == []

        # Case B: Without decision_client (unconfigured) — stale expected_epoch in _bundle_runner ALSO aborts all hooks
        user_msg = await timeline.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_alpha"],
            content="记住我不吃香菜，明天去咖啡馆",
            bump_epoch_for=["char_alpha"],
        )
        reply_msg = await timeline.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="character",
            sender_id="char_alpha",
            visible_char_ids=["char_alpha"],
            content="记住啦，明天见！",
        )
        ep_row = await db.fetchone(
            "SELECT input_epoch FROM character_states WHERE character_id = 'char_alpha'"
        )
        assert ep_row is not None
        stale_epoch = int(ep_row["input_epoch"])
        # Advance epoch (e.g. newer message / regenerate) without recalling user_msg
        await timeline.bump_input_epoch(["char_alpha"])

        orch_no_dc = TurnOrchestrator(
            db=db,
            settings=cfg,
            llm_client=_StubChatLLM(),
            prompt_composer=prompt_composer,
            timeline_service=timeline,
            state_service=_SpyMood(),
            schedule_service=_SpySched(),
            memory_summarizer=_SpyCurate(),
            wardrobe_service=_SpyWardrobe(),
            image_gen_service=image_gen_service,
            decision_client=None,
        )
        orch_no_dc._schedule_room_post_turn_bundle(
            room_key="room:home_living",
            room_char_ids=["char_alpha"],
            outcomes=[
                {
                    "character_id": "char_alpha",
                    "character_name": "林浅",
                    "is_followup": False,
                    "aborted": False,
                    "silent": False,
                    "content": "记住啦，明天见！",
                    "saved_msg": reply_msg,
                    "expected_epoch": stale_epoch,
                    "trigger_message_id": int(user_msg["id"]),
                    "user_text": "记住我不吃香菜，明天去咖啡馆",
                    "user_attachments": [],
                    "post_turn_spec": {
                        "char_id": "char_alpha",
                        "room_key": "room:home_living",
                        "user_text": "记住我不吃香菜，明天去咖啡馆",
                        "trigger_message_id": int(user_msg["id"]),
                        "reply_message_id": int(reply_msg["id"]),
                        "expected_epoch": stale_epoch,
                        "manifest": {"should_curate": True},
                        "is_followup": False,
                        "channel": "in_person",
                        "reply_content": "记住啦，明天见！",
                        "voice_plan": None,
                        "skip_schedule_revisor": False,
                    },
                }
            ],
            channel="in_person",
            allow_auto_image=True,
        )
        await orch_no_dc.flush_post_turn_tasks(timeout=5.0)
        assert mood_calls == []
        assert curate_calls == []
        assert sched_calls == []
        assert wardrobe_calls == []
        assert image_calls == []
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_p2_4_wardrobe_direct_bridge_runtime_error_never_double_executes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """[P2-4] Runtime error inside direct wardrobe_ai bridge logs WARNING and NEVER falls back to run wardrobe_fn twice."""
    from app.world import wardrobe_ai as wardrobe_ai_mod

    db, cfg = await _setup_db(tmp_path)
    try:
        timeline = TimelineService(db=db, settings=cfg)
        prompt_composer = PromptComposer(db=db, settings=cfg, timeline_service=timeline)
        real_wardrobe = WardrobeService(db=db, settings=cfg, llm_client=_StubChatLLM())

        ai_invocations: list[dict[str, Any]] = []

        async def _exploding_outfit_turn(
            _db: Any,
            _llm: Any,
            _settings: Any,
            _ws_hub: Any,
            *,
            pre_decision: Any = None,
            decision_client: Any = None,
            allow_standalone_decision: bool = True,
            **kwargs: Any,
        ) -> dict[str, Any]:
            ai_invocations.append(
                {
                    "pre_decision": pre_decision,
                    "decision_client": decision_client,
                    "allow_standalone_decision": allow_standalone_decision,
                    **kwargs,
                }
            )
            raise RuntimeError("synthetic wardrobe runtime boom")

        monkeypatch.setattr(wardrobe_ai_mod, "process_chat_outfit_turn", _exploding_outfit_turn)

        user_msg = await timeline.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_alpha"],
            content="换上白色连衣裙吧",
            bump_epoch_for=["char_alpha"],
        )
        reply_msg = await timeline.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="character",
            sender_id="char_alpha",
            visible_char_ids=["char_alpha"],
            content="好呀，我换好了！",
        )
        ep_row = await db.fetchone(
            "SELECT input_epoch FROM character_states WHERE character_id = 'char_alpha'"
        )
        cur_epoch = int(ep_row["input_epoch"]) if ep_row else 1

        orchestrator = TurnOrchestrator(
            db=db,
            settings=cfg,
            llm_client=_StubChatLLM(),
            prompt_composer=prompt_composer,
            timeline_service=timeline,
            wardrobe_service=real_wardrobe,
            decision_client=_StubDecisionClient(active=True),
        )
        verdict = PostTurnWardrobeVerdict(has_outfit_change=True, has_text_gift=False)
        with caplog.at_level(logging.WARNING, logger=to_mod.logger.name):
            orchestrator._schedule_room_wardrobe_turn(
                room_key="room:home_living",
                room_char_ids=["char_alpha"],
                outcomes=[
                    {
                        "character_id": "char_alpha",
                        "character_name": "林浅",
                        "is_followup": False,
                        "aborted": False,
                        "silent": False,
                        "content": "好呀，我换好了！",
                        "saved_msg": reply_msg,
                        "expected_epoch": cur_epoch,
                        "trigger_message_id": int(user_msg["id"]),
                        "user_text": "换上白色连衣裙吧",
                        "user_attachments": [],
                    }
                ],
                pre_decision=verdict,
                allow_standalone_decision=False,
            )
            await orchestrator.flush_post_turn_tasks(timeout=5.0)

        # Executed strictly ONCE via direct bridge; runtime error logged as WARNING without double execution!
        assert len(ai_invocations) == 1
        assert ai_invocations[0]["pre_decision"] is verdict
        assert ai_invocations[0]["allow_standalone_decision"] is False
        assert any("synthetic wardrobe runtime boom" in r.getMessage() for r in caplog.records)
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_p2_5_unified_image_candidates_honor_followup_target_char(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[P2-5] Primary + follow-up outcomes share ONE candidate set across image decision, reply_items, and expected_epochs."""
    db, cfg = await _setup_db(tmp_path)
    try:
        timeline = TimelineService(db=db, settings=cfg)
        prompt_composer = PromptComposer(db=db, settings=cfg, timeline_service=timeline)
        image_gen_service = ImageGenService(db=db, settings=cfg)
        await image_gen_service.update_config({"enabled": True})

        user_msg = await timeline.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_alpha", "char_beta"],
            content="发一张现在的自拍给我看看吧",
            bump_epoch_for=["char_alpha", "char_beta"],
        )
        msg_alpha = await timeline.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="character",
            sender_id="char_alpha",
            visible_char_ids=["char_alpha", "char_beta"],
            content="我刚收拾好桌子呢，让夏梨来拍一张吧～",
        )
        msg_beta = await timeline.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="character",
            sender_id="char_beta",
            visible_char_ids=["char_alpha", "char_beta"],
            content="好呀好呀，我对着窗户比个耶拍一张！",
        )
        ep_rows = await db.fetchall(
            "SELECT character_id, input_epoch FROM character_states WHERE character_id IN ('char_alpha', 'char_beta')"
        )
        ep_map = {str(r["character_id"]): int(r["input_epoch"]) for r in ep_rows}

        gen_calls: list[dict[str, Any]] = []

        async def _spy_gen_image(**kwargs: Any) -> dict[str, Any]:
            gen_calls.append(dict(kwargs))
            return {"ok": True}

        monkeypatch.setattr(to_mod, "generate_image_for_message", _spy_gen_image)

        def _answers(questions: dict[str, Any], _call: dict[str, Any]) -> dict[str, DecisionAnswer]:
            assert "img_target" in questions
            assert set(questions["img_target"].criteria.keys()) == {"c0", "c1", "group_scene"}
            return {
                "img_gen": DecisionAnswer(type="noul", noul=0.92),
                "img_mode": DecisionAnswer(type="choice", choice="selfie"),
                "img_target": DecisionAnswer(type="choice", choice="c1"),  # selects follow-up char_beta!
            }

        dc = _StubDecisionClient(active=True, answers_factory=_answers)
        orchestrator = TurnOrchestrator(
            db=db,
            settings=cfg,
            llm_client=_StubChatLLM(),
            prompt_composer=prompt_composer,
            timeline_service=timeline,
            image_gen_service=image_gen_service,
            decision_client=dc,
        )

        primary_alpha = {
            "character_id": "char_alpha",
            "character_name": "林浅",
            "is_followup": False,
            "aborted": False,
            "silent": False,
            "content": str(msg_alpha["content"]),
            "saved_msg": msg_alpha,
            "expected_epoch": ep_map["char_alpha"],
            "trigger_message_id": int(user_msg["id"]),
            "user_text": str(user_msg["content"]),
            "user_attachments": [],
        }
        followup_beta = {
            "character_id": "char_beta",
            "character_name": "夏梨",
            "is_followup": True,
            "aborted": False,
            "silent": False,
            "content": str(msg_beta["content"]),
            "saved_msg": msg_beta,
            "expected_epoch": ep_map["char_beta"],
            "trigger_message_id": int(user_msg["id"]),
            "user_text": str(user_msg["content"]),
            "user_attachments": [],
        }

        orchestrator._schedule_room_post_turn_bundle(
            room_key="room:home_living",
            room_char_ids=["char_alpha", "char_beta"],
            outcomes=[primary_alpha],
            followup_outcomes=[followup_beta],
            user_text_override=str(user_msg["content"]),
            channel="in_person",
            allow_auto_image=True,
        )
        await orchestrator.flush_post_turn_tasks(timeout=5.0)

        # Must generate image anchored on follow-up char_beta (NOT dropped back to primary char_alpha)!
        assert len(dc.calls) == 1
        assert len(gen_calls) == 1
        assert gen_calls[0]["message_id"] == int(msg_beta["id"])
        assert gen_calls[0]["mode"] == "selfie"
        assert gen_calls[0]["expected_epoch"] == ep_map["char_beta"]

        # Also verify follow-up char_beta's expected_epoch fence is enforced inside _schedule_room_image_turn
        await timeline.bump_input_epoch(["char_beta"])
        orchestrator._schedule_room_image_turn(
            room_key="room:home_living",
            room_char_ids=["char_alpha", "char_beta"],
            outcomes=[primary_alpha],
            followup_outcomes=[followup_beta],
            user_text_override=str(user_msg["content"]),
            channel="in_person",
            pre_decision=PostTurnImageVerdict(
                should_generate=True,
                image_mode="selfie",
                target_char_id="char_beta",
                noul_generate=0.92,
            ),
        )
        await orchestrator.flush_post_turn_tasks(timeout=5.0)
        assert len(gen_calls) == 1  # skipped due to char_beta's stale input_epoch!
    finally:
        await db.close()


