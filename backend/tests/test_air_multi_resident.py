"""Permanent automated test suite for 3+ resident natural AIR relay, fairness, and anti-spam.

Architecture & Testing Guarantees:
- Exercises REAL production service classes against REAL SQLite (`Database` + `run_migrations`):
  `TimelineService`, `PromptComposer`, `RestGate`, `DecisionClient`, `AirCoordinator`, and `TurnOrchestrator`.
- External HTTP decision endpoints (`decision_systemone` & `decision_gemini`) are intercepted via
  `httpx.MockTransport` (`trust_env=False`), and character dialogue streaming uses an explicit
  deterministic `[STUB: LLM]` double (`_StubMultiResidentLLM`) that forbids any `llm.complete()`
  fallback by `AirCoordinator`.
- Uses canonical 3-resident IDs (`char_alpha_01` 林汐, `char_beta_02` 白桃,
  `char_gamma_03` 星野) where `char_gamma_03` sorts last both by `sort_order` and alphabetically,
  preventing regressions back to ID-order fallback.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Callable

import httpx
import pytest

import app.chat.air_coordinator as air_mod
from app.chat.air_coordinator import (
    DECISION_PROTOCOLS,
    DEFAULT_INITIAL_MAX_TARGETS,
    DEFAULT_JUDGE_TIMEOUT_S,
    DEFAULT_MAX_BOT_CHAIN,
    MAX_BOT_CHAIN_HARD_LIMIT,
    AirCoordinator,
    CharacterProfile,
    SharedBlackboard,
    _pick_least_recently_spoken,
    build_initial_air_decision_request,
    candidate_option_key,
    candidate_speak_question_key,
    extract_mentioned_unspoken_peers,
    interpret_initial_air_decision,
)
from app.chat.timeline_service import TimelineService
from app.chat.turn_orchestrator import _FOLLOWUP_SILENT_HINT, TurnOrchestrator
from app.config import Settings
from app.db.crypto import SecretManager
from app.db.database import Database, utc_now_iso
from app.db.migrations import run_migrations
from app.llm.client import LLMResult, LLMStreamChunk
from app.llm.decision_client import DecisionAnswer, DecisionClient
from app.llm.wire_inspector import WireInspector
from app.prompt.composer import PromptComposer
from app.world.rest_gate import RestGate

_ASCII_KEY_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

TEST_PASSWORD = "AirMultiResidentTest!2026"

# Canonical 3-resident IDs: alphabetically char_alpha_01 < char_beta_02 < char_gamma_03
CHAR_LINXI = "char_alpha_01"
CHAR_BAITAO = "char_beta_02"
CHAR_XINGYE = "char_gamma_03"

THREE_RESIDENTS: list[str] = [CHAR_LINXI, CHAR_BAITAO, CHAR_XINGYE]


# ---------------------------------------------------------------------------
# Shared Helpers & Explicit [STUB: LLM] Boundary
# ---------------------------------------------------------------------------


async def _collect_events(stream: AsyncIterator[dict[str, Any]]) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    async for evt in stream:
        events.append(evt)
    return events


def _flatten_prompt_text(call_record: dict[str, Any]) -> str:
    parts: list[str] = [str(call_record.get("system_prompt") or "")]
    for msg in call_record.get("messages") or ():
        content = msg.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            for chunk in content:
                if isinstance(chunk, dict) and chunk.get("type") == "text":
                    parts.append(str(chunk.get("text") or ""))
    return "\n".join(parts)


class _StubMultiResidentLLM:
    """[STUB: LLM] Deterministic external LLM double for stream_chat() and complete()."""

    def __init__(
        self,
        *,
        stream_handler: Callable[[dict[str, Any], int], Any] | None = None,
        complete_handler: Callable[[dict[str, Any], int], Any] | None = None,
        default_reply: str = "嗯，我听着呢。",
    ) -> None:
        self._stream_handler = stream_handler
        self._complete_handler = complete_handler
        self.default_reply = default_reply
        self.stream_calls: list[dict[str, Any]] = []
        self.complete_calls: list[dict[str, Any]] = []
        self.stream_lifecycle: list[str] = []

    def reset_records(self) -> None:
        self.stream_calls.clear()
        self.complete_calls.clear()
        self.stream_lifecycle.clear()

    async def stream_chat(
        self,
        *,
        purpose: str = "chat_main",
        system_prompt: str = "",
        messages: list[dict[str, Any]] | None = None,
        manifest: dict[str, Any] | None = None,
        character_id: str | None = None,
        cancel_event: asyncio.Event | None = None,
        **_kwargs: Any,
    ) -> AsyncIterator[LLMStreamChunk]:
        call_idx = len(self.stream_calls) + 1
        start_mono = time.monotonic()
        call_record: dict[str, Any] = {
            "idx": call_idx,
            "purpose": purpose,
            "system_prompt": system_prompt,
            "messages": list(messages or []),
            "manifest": manifest,
            "character_id": character_id,
            "start_mono": start_mono,
            "end_mono": start_mono,
        }
        self.stream_calls.append(call_record)
        self.stream_lifecycle.append(f"start:{character_id}")

        if self._stream_handler is not None:
            spec = self._stream_handler(call_record, call_idx)
            if asyncio.iscoroutine(spec):
                spec = await spec
        else:
            spec = {"content": self.default_reply}

        if isinstance(spec, str):
            spec = {"content": spec}

        delay_s = float(spec.get("delay_s", 0.0))
        if delay_s > 0:
            await asyncio.sleep(delay_s)

        content = str(spec.get("content", self.default_reply))
        if content:
            yield LLMStreamChunk(kind="content", delta=content)
        call_record["end_mono"] = time.monotonic()
        self.stream_lifecycle.append(f"end:{character_id}")
        yield LLMStreamChunk(
            kind="done",
            result=LLMResult(
                content=content,
                thought_content="",
                raw_reasoning="",
                trace_id=f"tr_stub_stream_{call_idx}",
                provider_id="stub_provider",
                model_id="stub_chat_main",
            ),
        )

    async def complete(
        self,
        *,
        purpose: str,
        system_prompt: str,
        messages: list[dict[str, Any]],
        manifest: Any = None,
        character_id: str | None = None,
        params: dict[str, Any] | None = None,
        cancel_event: asyncio.Event | None = None,
        **_kwargs: Any,
    ) -> LLMResult:
        call_idx = len(self.complete_calls) + 1
        call_record: dict[str, Any] = {
            "idx": call_idx,
            "purpose": purpose,
            "system_prompt": system_prompt,
            "messages": list(messages),
            "manifest": manifest,
            "character_id": character_id,
            "params": dict(params or {}),
            "cancel_event": cancel_event,
        }
        self.complete_calls.append(call_record)

        if self._complete_handler is not None:
            outcome = self._complete_handler(call_record, call_idx)
            if asyncio.iscoroutine(outcome):
                outcome = await outcome
        else:
            raise AssertionError(
                f"AirCoordinator must NEVER call ordinary chat llm.complete(purpose={purpose!r})"
            )

        if isinstance(outcome, Exception):
            raise outcome
        if isinstance(outcome, LLMResult):
            return outcome
        text = outcome if isinstance(outcome, str) else json.dumps(outcome, ensure_ascii=False)
        return LLMResult(
            content=text,
            thought_content="",
            raw_reasoning="",
            trace_id=f"tr_stub_{purpose}_{call_idx}",
            provider_id="stub_provider",
            model_id=f"stub_{purpose}",
        )


async def _init_env(
    tmp_path: Path,
    *,
    stream_handler: Callable[[dict[str, Any], int], Any] | None = None,
    decision_handler: Callable[[dict[str, Any], int], Any] | None = None,
    residents: list[dict[str, Any]] | None = None,
    user_room_id: str = "home_living",
    sleep_gate_enabled: bool = True,
    multi_char_reply_mode: str = "serial",
    air_followup_mode: str = "rule",
    air_allow_banter: bool = False,
    enable_decision_routes: bool = True,
    subdir: str = "data",
) -> dict[str, Any]:
    """Spin up real SQLite + real DecisionClient (MockTransport) + real AirCoordinator + real TurnOrchestrator."""
    settings = Settings(data_dir=tmp_path / subdir, admin_password=TEST_PASSWORD)
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    await run_migrations(db)

    secrets = SecretManager(settings.secret_path)
    wire = WireInspector(db=db, settings=settings)

    await db.set_config("sleep_gate_enabled", sleep_gate_enabled)
    await db.set_config("phone_debounce_enabled", False)
    await db.set_config("multi_char_reply_mode", multi_char_reply_mode)
    await db.set_config("air_followup_mode", air_followup_mode)
    await db.set_config("air_allow_banter", air_allow_banter)
    await db.set_config("user_room_id", user_room_id)
    await db.set_config("user_persona", {"name": "林阳", "description": "潮汐小镇的房东"})
    await db.set_config("system_timezone", "Asia/Shanghai")

    default_residents: list[dict[str, Any]] = [
        {
            "id": CHAR_LINXI,
            "name": "林汐",
            "aliases": ["小汐", "汐汐"],
            "short_bio": "嘴硬心软的傲娇吸血鬼插画师，擅长速写与构图。",
            "persona": "<Role_Profile>\n你是林汐，爱画画的傲娇吸血鬼室友。\n</Role_Profile>",
            "sort_order": 0,
            "room_id": "home_living",
            "sleep_state": "awake",
        },
        {
            "id": CHAR_BAITAO,
            "name": "白桃",
            "aliases": ["桃桃", "小白"],
            "short_bio": "软乎乎元气室友，热心照顾大家并爱泡茶做甜点。",
            "persona": "<Role_Profile>\n你是白桃，元气温软的室友。\n</Role_Profile>",
            "sort_order": 1,
            "room_id": "home_living",
            "sleep_state": "awake",
        },
        {
            "id": CHAR_XINGYE,
            "name": "星野",
            "aliases": ["小野", "星宝"],
            "short_bio": "新搬来的安静观测者室友，温柔细心爱摄影看书。",
            "persona": "<Role_Profile>\n你是星野，安静细心的新室友。\n</Role_Profile>",
            "sort_order": 2,
            "room_id": "home_living",
            "sleep_state": "awake",
        },
    ]
    char_specs = residents if residents is not None else default_residents
    now_iso = utc_now_iso()

    async with db.write_transaction() as conn:
        await conn.execute(
            """
            INSERT INTO providers
              (id, name, protocol, base_url, api_key_enc, is_aether_tunnel, models_json, enabled, created_at, updated_at)
            VALUES
              ('prov_main_chat', 'Main RP Chat', 'openai_chat', 'http://main-rp.test/v1', ?, 0, '["main-rp-model"]', 1, ?, ?),
              ('prov_util_chat', 'Utility Chat', 'openai_chat', 'http://util-chat.test/v1', ?, 0, '["util-chat-model"]', 1, ?, ?),
              ('prov_dec_s1', 'Decision SystemOne', 'decision_systemone', 'http://judge-a.test/v1', ?, 0, '["jev-latest"]', 1, ?, ?),
              ('prov_dec_gem', 'Decision Gemini', 'decision_gemini', 'http://judge-b.test/v1beta', ?, 0, '["gemini-decision-preview"]', 1, ?, ?)
            """,
            (
                secrets.encrypt("sk-main"),
                now_iso,
                now_iso,
                secrets.encrypt("sk-util"),
                now_iso,
                now_iso,
                secrets.encrypt("sk-s1"),
                now_iso,
                now_iso,
                secrets.encrypt("sk-gem"),
                now_iso,
                now_iso,
            ),
        )
        await conn.execute(
            "UPDATE model_routes SET provider_id = 'prov_main_chat', model_id = 'main-rp-model', updated_at = ? WHERE purpose = 'chat_main'",
            (now_iso,),
        )
        await conn.execute(
            "UPDATE model_routes SET provider_id = 'prov_util_chat', model_id = 'util-chat-model', updated_at = ? WHERE purpose = 'utility_default'",
            (now_iso,),
        )
        if enable_decision_routes:
            await conn.execute(
                "UPDATE model_routes SET provider_id = 'prov_dec_s1', model_id = 'jev-latest', updated_at = ? WHERE purpose = 'air_judge_a'",
                (now_iso,),
            )
            await conn.execute(
                "UPDATE model_routes SET provider_id = 'prov_dec_gem', model_id = 'gemini-decision-preview', updated_at = ? WHERE purpose = 'air_judge_b'",
                (now_iso,),
            )

        for spec in char_specs:
            slp = str(spec.get("sleep_state") or "awake")
            await conn.execute(
                """
                INSERT INTO characters (
                  id, name, aliases_json, short_bio, persona_text,
                  sort_order, enabled, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?)
                """,
                (
                    spec["id"],
                    spec["name"],
                    json.dumps(spec.get("aliases") or [], ensure_ascii=False),
                    spec.get("short_bio") or "",
                    spec.get("persona") or f"你是{spec['name']}。",
                    int(spec.get("sort_order", 0)),
                    now_iso,
                    now_iso,
                ),
            )
            await conn.execute(
                """
                INSERT INTO character_states (
                  character_id, room_id, activity_text, activity_basis,
                  energy, mood_joy, mood_anger, mood_sorrow, mood_fear,
                  mood_updated_at, sleep_state, busy_until, conditions_json,
                  input_epoch, updated_at
                )
                VALUES (?, ?, ?, 'planned', 80, 6.0, 6.0, 6.0, 6.0, ?, ?, NULL, '[]', 1, ?)
                """,
                (
                    spec["id"],
                    spec.get("room_id") or "home_living",
                    "在卧室熟睡" if slp == "asleep" else "在客厅聊天",
                    now_iso,
                    slp,
                    now_iso,
                ),
            )

    decision_requests: list[dict[str, Any]] = []

    async def _decision_transport(request: httpx.Request) -> httpx.Response:
        url_str = str(request.url)
        if "main-rp.test" in url_str or "util-chat.test" in url_str or "/chat/completions" in url_str:
            raise AssertionError(f"chat_main / utility_default must NEVER be called for decision routing: {url_str}")

        body = json.loads(request.content.decode("utf-8"))
        protocol = "decision_systemone" if url_str.endswith("/systemone") else "decision_gemini"
        req_idx = len(decision_requests) + 1
        req_record: dict[str, Any] = {
            "idx": req_idx,
            "url": url_str,
            "protocol": protocol,
            "headers": dict(request.headers),
            "body": body,
        }
        decision_requests.append(req_record)

        if decision_handler is None:
            raise AssertionError(f"Unexpected decision HTTP request on 0ms rule path: {url_str}")

        outcome = decision_handler(req_record, req_idx)
        if asyncio.iscoroutine(outcome):
            outcome = await outcome
        if isinstance(outcome, httpx.Response):
            return outcome

        if isinstance(outcome, dict) and "answers" in outcome:
            payload = dict(outcome)
        else:
            payload = {"answers": outcome}

        if protocol == "decision_systemone":
            payload.setdefault("model", body.get("model", "jev-latest"))
            payload.setdefault("usage", {"input_tokens": 96, "output_tokens": 0})
        else:
            payload.setdefault("usage", {"initialInputTokens": 88, "totalInputTokens": 92})
        return httpx.Response(200, json=payload)

    http_client = httpx.AsyncClient(
        transport=httpx.MockTransport(_decision_transport),
        trust_env=False,
    )
    decision_client = DecisionClient(
        db=db,
        settings=settings,
        secrets=secrets,
        wire_inspector=wire,
        http_client=http_client,
    )

    llm = _StubMultiResidentLLM(stream_handler=stream_handler)
    timeline = TimelineService(db, settings)
    composer = PromptComposer(db, settings, timeline)
    rest_gate = RestGate(db, settings)
    air = AirCoordinator(
        db=db,
        settings=settings,
        llm_client=llm,
        timeline_service=timeline,
        decision_client=decision_client,
    )
    orchestrator = TurnOrchestrator(
        db=db,
        settings=settings,
        llm_client=llm,
        prompt_composer=composer,
        timeline_service=timeline,
        rest_gate=rest_gate,
        air_coordinator=air,
    )
    return {
        "settings": settings,
        "db": db,
        "llm": llm,
        "timeline": timeline,
        "composer": composer,
        "rest_gate": rest_gate,
        "air": air,
        "orchestrator": orchestrator,
        "decision_client": decision_client,
        "decision_requests": decision_requests,
        "http_client": http_client,
    }


async def _close_env(env: dict[str, Any]) -> None:
    await env["orchestrator"].flush_post_turn_tasks(timeout=3.0)
    http_client: httpx.AsyncClient | None = env.get("http_client")
    if http_client is not None:
        await http_client.aclose()
    await env["db"].close()


# ===========================================================================
# 1. 21:17 Reproduction — Level 2 「人齐啦」 & Level 4 3-Resident Judge
# ===========================================================================


@pytest.mark.asyncio
async def test_2117_level2_renqila_and_3plus_group_wake_words_all_three_speak(tmp_path: Path) -> None:
    """21:17 repro: '人齐啦' hits Level 2 (0 judge calls) and all 3 residents speak sequentially."""
    replies = {
        CHAR_LINXI: "哼，既然都到齐了，今晚就别太敷衍。（林汐_2117_REPLY）",
        CHAR_BAITAO: "耶！人齐啦好热闹呀！（白桃_2117_REPLY）",
        CHAR_XINGYE: "大家晚上好，我也准备好了。（星野_2117_REPLY）",
    }

    async def _stream(call: dict[str, Any], _idx: int) -> dict[str, Any]:
        cid = str(call["character_id"])
        return {"content": replies[cid], "delay_s": 0.02 if cid == CHAR_LINXI else 0.0}

    env = await _init_env(tmp_path, stream_handler=_stream, enable_decision_routes=False)
    try:
        orchestrator: TurnOrchestrator = env["orchestrator"]
        air: AirCoordinator = env["air"]
        llm: _StubMultiResidentLLM = env["llm"]
        timeline: TimelineService = env["timeline"]

        events = await _collect_events(
            orchestrator.send_turn(
                channel="in_person",
                room_key="room:home_living",
                room_id="home_living",
                visible_char_ids=THREE_RESIDENTS,
                content="人齐啦！今晚一起吃晚饭吗？",
            )
        )

        decision_evt = next(e for e in events if e.get("type") == "air_decision")
        assert decision_evt["level"] == "level2_group_wake"
        assert decision_evt["reason"] == "group_wake_word:人齐"
        assert decision_evt["targets"] == THREE_RESIDENTS
        assert decision_evt["followup"] is False
        assert len(llm.complete_calls) == 0

        done_evts = [e for e in events if e.get("type") == "character_done"]
        assert [e["character_id"] for e in done_evts] == THREE_RESIDENTS
        assert all(not e.get("is_followup") for e in done_evts)

        # Strictly sequential execution: each speaker finishes before next starts & later speakers see earlier replies
        assert llm.stream_lifecycle == [
            f"start:{CHAR_LINXI}",
            f"end:{CHAR_LINXI}",
            f"start:{CHAR_BAITAO}",
            f"end:{CHAR_BAITAO}",
            f"start:{CHAR_XINGYE}",
            f"end:{CHAR_XINGYE}",
        ]
        xingye_prompt = _flatten_prompt_text(llm.stream_calls[2])
        assert "林汐_2117_REPLY" in xingye_prompt
        assert "白桃_2117_REPLY" in xingye_prompt

        saved = [m for m in await timeline.list_messages(room_key="room:home_living") if m["sender_type"] == "character"]
        assert [m["sender_id"] for m in saved] == THREE_RESIDENTS

        # Verify all 12 newly added 3+ group wake words hit Level 2 with exact reason (longest match for 大家伙)
        wake_cases = [
            ("人齐了吗", "人齐"),
            ("全员注意一下", "全员"),
            ("各位晚上好", "各位"),
            ("大伙想吃什么", "大伙"),
            ("你们仨聊什么呢", "你们仨"),
            ("你们几个过来下", "你们几个"),
            ("咱们仨去散步吧", "咱们仨"),
            ("咱们几个商量下", "咱们几个"),
            ("咱们四个拍张照", "咱们四个"),
            ("我们四个一起走", "我们四个"),
            ("大家伙歇会儿吧", "大家伙"),
            ("所有人集合啦", "所有人"),
        ]
        for msg_text, expected_word in wake_cases:
            dec = await air.decide_speakers("room:home_living", msg_text, THREE_RESIDENTS)
            assert dec.level == "level2_group_wake", f"Failed wake word {expected_word!r}"
            assert dec.reason == f"group_wake_word:{expected_word}"
            assert dec.targets == THREE_RESIDENTS
        assert len(llm.complete_calls) == 0

        # Negative check: single-character room with '人齐啦' stays single_bypass (0 judge calls)
        dec_single = await air.decide_speakers("room:solo", "人齐啦", [CHAR_LINXI])
        assert dec_single.level == "single_bypass"
        assert dec_single.targets == [CHAR_LINXI]
        assert len(llm.complete_calls) == 0
        assert len(env["decision_requests"]) == 0
    finally:
        await _close_env(env)


@pytest.mark.asyncio
async def test_2117_level4_three_resident_decision_protocol_antispam_cap_and_relay(
    tmp_path: Path,
) -> None:
    """When not hitting Level 2, Level 4 decision model for 3 residents:
    - Uses structured ASCII decision questions (`primary_speaker`, `speak_0..2`, `allow_followup`) via real DecisionClient;
    - Anti-spam caps initial targets at <= 2 even when all 3 residents score >= 0.62;
    - With `allow_followup >= 0.55` and `air_followup_mode='judge'`, followup decision hands off naturally to 3rd resident;
    - Strictly 0 ordinary-chat `llm.complete()` / `utility_default` calls.
    """
    assert DECISION_PROTOCOLS == frozenset({"decision_systemone", "decision_gemini"})
    assert DEFAULT_INITIAL_MAX_TARGETS == 2
    assert DEFAULT_JUDGE_TIMEOUT_S == 6.0
    assert not hasattr(air_mod, "DEFAULT_JUDGE_MAX_TOKENS")
    assert not hasattr(air_mod, "DEFAULT_FOLLOWUP_JUDGE_MAX_TOKENS")

    def _decision(req: dict[str, Any], _idx: int) -> dict[str, Any]:
        questions = req["body"]["questions"]
        if "primary_speaker" in questions:
            # All 3 residents high (>= 0.62) -> anti-spam must cap initial targets to 2 (CHAR_LINXI + CHAR_XINGYE)
            return {
                "primary_speaker": {
                    "type": "choice",
                    "choice": "c0",
                    "probabilities": {"c0": 0.62, "c1": 0.16, "c2": 0.22},
                },
                "speak_0": {"type": "noul", "noul": 0.90},
                "speak_1": {"type": "noul", "noul": 0.72},
                "speak_2": {"type": "noul", "noul": 0.85},
                "allow_followup": {"type": "noul", "noul": 0.80},
                "address_all": {"type": "noul", "noul": 0.22},
            }
        # Followup stage: remaining unspoken peer is 白桃 (single eligible peer -> merged 4-way followup_action)!
        assert set(questions.keys()) == {"followup_action"}
        assert list(questions["followup_action"]["criteria"].keys()) == ["STOP", "banter", "add_on", "answer"]
        assert "白桃" in questions["followup_action"]["instructions"]
        return {
            "followup_action": {
                "type": "choice",
                "choice": "add_on",
                "probabilities": {"STOP": 0.12, "banter": 0.06, "add_on": 0.76, "answer": 0.06},
            },
        }

    def _stream(call: dict[str, Any], _idx: int) -> str:
        return f"你好呀，我是{call['character_id']}！"

    env = await _init_env(
        tmp_path,
        stream_handler=_stream,
        decision_handler=_decision,
        air_followup_mode="judge",
        air_allow_banter=False,
    )
    try:
        orchestrator: TurnOrchestrator = env["orchestrator"]
        llm: _StubMultiResidentLLM = env["llm"]
        timeline: TimelineService = env["timeline"]
        decision_requests: list[dict[str, Any]] = env["decision_requests"]

        events = await _collect_events(
            orchestrator.send_turn(
                channel="in_person",
                room_key="room:home_living",
                room_id="home_living",
                visible_char_ids=THREE_RESIDENTS,
                content="新伙伴搬进来啦，来互相打个招呼吧！",
            )
        )

        # Strictly 0 ordinary-chat llm.complete() calls!
        assert len(llm.complete_calls) == 0
        init_reqs = [r for r in decision_requests if "primary_speaker" in r["body"]["questions"]]
        fu_reqs = [
            r
            for r in decision_requests
            if "followup_action" in r["body"]["questions"] or "should_followup" in r["body"]["questions"]
        ]
        assert len(init_reqs) >= 1
        assert len(fu_reqs) == 1
        assert fu_reqs[0]["url"] == "http://judge-b.test/v1beta/decisions"

        for jreq in init_reqs:
            body = jreq["body"]
            q_map = body["questions"]
            state_text = body.get("state") or body.get("input") or ""
            assert set(q_map.keys()) == {
                "primary_speaker",
                "speak_0",
                "speak_1",
                "speak_2",
                "allow_followup",
                "address_all",
            }
            for q_key, q_spec in q_map.items():
                assert _ASCII_KEY_RE.match(q_key)
                for opt_key in q_spec.get("criteria", {}):
                    assert _ASCII_KEY_RE.match(opt_key)
            assert list(q_map["primary_speaker"]["criteria"].keys()) == [
                candidate_option_key(0),
                candidate_option_key(1),
                candidate_option_key(2),
            ]
            assert "林汐" in state_text and "白桃" in state_text and "星野" in state_text
            assert "新伙伴搬进来啦" in state_text

        decision_evt = next(e for e in events if e.get("type") == "air_decision")
        assert decision_evt["level"] == "level4_judge"
        # Anti-spam strictly caps Level 4 initial targets to 2 (primary + highest secondary speak_2=0.85)
        assert decision_evt["targets"] == [CHAR_LINXI, CHAR_XINGYE]
        assert len(decision_evt["targets"]) == 2
        assert decision_evt["followup"] is True

        # Followup decision brings in the 3rd resident (白桃) naturally!
        done_evts = [e for e in events if e.get("type") == "character_done"]
        assert [e["character_id"] for e in done_evts] == [CHAR_LINXI, CHAR_XINGYE, CHAR_BAITAO]
        assert [bool(e.get("is_followup")) for e in done_evts] == [False, False, True]
        saved = [m for m in await timeline.list_messages(room_key="room:home_living") if m["sender_type"] == "character"]
        assert [m["sender_id"] for m in saved] == [CHAR_LINXI, CHAR_XINGYE, CHAR_BAITAO]

        # Unit contract of build_initial_air_decision_request & interpret_initial_air_decision for 3 residents:
        profiles = [
            CharacterProfile(id=CHAR_LINXI, name="林汐", short_bio="傲娇画师", sort_order=0, presence_status="在场"),
            CharacterProfile(id=CHAR_BAITAO, name="白桃", short_bio="元气室友", sort_order=1, presence_status="在场"),
            CharacterProfile(id=CHAR_XINGYE, name="星野", short_bio="安静观察者", sort_order=2, presence_status="旁听"),
        ]
        board = SharedBlackboard(
            room_key="room:home_living",
            visible_char_ids=THREE_RESIDENTS,
            entries=[],
            participants=[p.to_participant_dict() for p in profiles],
            formatted_text="",
            latest_seq=0,
        )
        req_state, req_questions = build_initial_air_decision_request(board, profiles, "今晚吃啥？")
        assert "今晚吃啥" in req_state
        assert set(req_questions.keys()) == {
            "primary_speaker",
            candidate_speak_question_key(0),
            candidate_speak_question_key(1),
            candidate_speak_question_key(2),
            "allow_followup",
            "address_all",
        }

        t_two, fu_two, _ = interpret_initial_air_decision(
            {
                "primary_speaker": {"type": "choice", "choice": "c0", "probabilities": {"c0": 0.7, "c1": 0.2, "c2": 0.1}},
                "speak_0": {"type": "noul", "noul": 0.88},
                "speak_1": {"type": "noul", "noul": 0.70},
                "speak_2": {"type": "noul", "noul": 0.40},
                "allow_followup": {"type": "noul", "noul": 0.65},
            },
            THREE_RESIDENTS,
        )
        assert t_two == [CHAR_LINXI, CHAR_BAITAO]
        assert fu_two is True

        # All 3 >= 0.62 -> capped at 2 (primary + highest secondary)
        t_cap, fu_cap, _ = interpret_initial_air_decision(
            {
                "primary_speaker": DecisionAnswer(type="choice", choice="c1", probabilities=[0.2, 0.6, 0.2]),
                "speak_0": DecisionAnswer(type="noul", noul=0.66),
                "speak_1": DecisionAnswer(type="noul", noul=0.90),
                "speak_2": DecisionAnswer(type="noul", noul=0.81),
                "allow_followup": DecisionAnswer(type="noul", noul=0.30),
            },
            THREE_RESIDENTS,
        )
        assert t_cap == [CHAR_BAITAO, CHAR_XINGYE]
        assert len(t_cap) == 2
        assert fu_cap is False

        with pytest.raises(ValueError):
            interpret_initial_air_decision({}, THREE_RESIDENTS)
    finally:
        await _close_env(env)


# ===========================================================================
# 2. Two Initial Speakers Relaying Third Resident (+ _FOLLOWUP_SILENT_HINT)
# ===========================================================================


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reply_mode", "mention_source"),
    [
        ("serial", "first_speaker"),
        ("serial", "second_speaker"),
        ("parallel", "first_speaker"),
    ],
)
async def test_two_initial_speakers_mention_third_resident_triggers_followup_with_silent_hint(
    tmp_path: Path,
    reply_mode: str,
    mention_source: str,
) -> None:
    """When decision model picks [林汐, 白桃] (2/3) and either mentions 星野, 星野 automatically follows up with _FOLLOWUP_SILENT_HINT."""
    def _decision(_req: dict[str, Any], _idx: int) -> dict[str, Any]:
        return {
            "primary_speaker": {
                "type": "choice",
                "choice": "c0",
                "probabilities": {"c0": 0.72, "c1": 0.22, "c2": 0.06},
            },
            "speak_0": {"type": "noul", "noul": 0.88},
            "speak_1": {"type": "noul", "noul": 0.74},
            "speak_2": {"type": "noul", "noul": 0.25},
            "allow_followup": {"type": "noul", "noul": 0.20},
            "address_all": {"type": "noul", "noul": 0.14},
        }

    if mention_source == "first_speaker":
        replies = {
            CHAR_LINXI: "客厅光线正好，星野你待会儿也来坐坐吧。（LINXI_MARKER）",
            CHAR_BAITAO: "嗯嗯我把茶具摆好了，很暖和哦。（BAITAO_MARKER）",
            CHAR_XINGYE: "好呀，我把相机收一下就过去！",
        }
    else:
        replies = {
            CHAR_LINXI: "今晚风挺轻的。（LINXI_MARKER）",
            CHAR_BAITAO: "小野你平时喜欢喝红茶还是乌龙茶呀？（BAITAO_MARKER）",
            CHAR_XINGYE: "乌龙茶就好，谢谢白桃。",
        }

    def _stream(call: dict[str, Any], _idx: int) -> str:
        return replies[str(call["character_id"])]

    env = await _init_env(
        tmp_path,
        stream_handler=_stream,
        decision_handler=_decision,
        multi_char_reply_mode=reply_mode,
    )
    try:
        orchestrator: TurnOrchestrator = env["orchestrator"]
        llm: _StubMultiResidentLLM = env["llm"]
        timeline: TimelineService = env["timeline"]

        events = await _collect_events(
            orchestrator.send_turn(
                channel="in_person",
                room_key="room:home_living",
                room_id="home_living",
                visible_char_ids=THREE_RESIDENTS,
                content="今晚客厅好舒服呀，聊点什么？",
            )
        )

        start_evts = [e for e in events if e.get("type") == "character_start"]
        done_evts = [e for e in events if e.get("type") == "character_done"]

        if reply_mode == "serial":
            assert [e["character_id"] for e in done_evts] == THREE_RESIDENTS
        else:
            assert set(e["character_id"] for e in done_evts[:2]) == {CHAR_LINXI, CHAR_BAITAO}
            assert done_evts[2]["character_id"] == CHAR_XINGYE

        # Initial speakers are NOT followup; 3rd speaker (星野) IS followup
        xingye_start = next(e for e in start_evts if e["character_id"] == CHAR_XINGYE)
        xingye_done = next(e for e in done_evts if e["character_id"] == CHAR_XINGYE)
        assert xingye_start.get("is_followup") is True
        assert xingye_done.get("is_followup") is True
        for cid in (CHAR_LINXI, CHAR_BAITAO):
            st = next(e for e in start_evts if e["character_id"] == cid)
            assert not st.get("is_followup")

        # Verify REAL composed prompt for 星野 includes _FOLLOWUP_SILENT_HINT and BOTH initial replies
        calls_by_cid = {str(c["character_id"]): c for c in llm.stream_calls}
        assert len(llm.stream_calls) == 3
        xingye_prompt = _flatten_prompt_text(calls_by_cid[CHAR_XINGYE])
        assert _FOLLOWUP_SILENT_HINT in xingye_prompt
        assert "LINXI_MARKER" in xingye_prompt
        assert "BAITAO_MARKER" in xingye_prompt

        # Initial speakers must NOT have _FOLLOWUP_SILENT_HINT injected
        assert _FOLLOWUP_SILENT_HINT not in _flatten_prompt_text(calls_by_cid[CHAR_LINXI])
        assert _FOLLOWUP_SILENT_HINT not in _flatten_prompt_text(calls_by_cid[CHAR_BAITAO])

        saved = [m for m in await timeline.list_messages(room_key="room:home_living") if m["sender_type"] == "character"]
        assert len(saved) == 3
        assert len({m["sender_id"] for m in saved}) == 3
        assert len(llm.complete_calls) == 0
        assert len(env["decision_requests"]) >= 1
    finally:
        await _close_env(env)


# ===========================================================================
# 3. 21:22 Reproduction — Group Photo Level 2 & Multi-Peer Mention Queue Order
# ===========================================================================


@pytest.mark.asyncio
async def test_2122_group_photo_level2_and_single_speaker_mentions_two_peers_in_order(
    tmp_path: Path,
) -> None:
    """21:22 repro:
    1) '咱们四个来张合照吧，林汐来画' hits Level 2 (0 judge calls), all 3 speak.
    2) Single initial speaker (林汐) naming both 白桃 & 星野 relays BOTH in first-appearance order
       without dropping either peer (tested in both A->B->C and A->C->B mention orders).
    """
    phase = {"step": "level2"}

    def _stream(call: dict[str, Any], _idx: int) -> str:
        cid = str(call["character_id"])
        step = phase["step"]
        if step == "level2":
            return f"{cid}_合照就位！"
        if step == "mention_baitao_then_xingye":
            if cid == CHAR_LINXI:
                return "行吧我来画构图——白桃站左边比耶，星野站右边拿书别动！"
            if cid == CHAR_BAITAO:
                # Deliberately does NOT mention 星野; 星野 must still drain from pending_followup_queue!
                return "好耶！我已经站好比耶啦！"
            return "好的，林汐快画吧，白桃别眨眼。"
        # mention_xingye_then_baitao (reverse of sort_order & ID order)
        if cid == CHAR_LINXI:
            return "换个站位：星野站中间C位，白桃站她旁边举花束！"
        if cid == CHAR_XINGYE:
            return "收到，我站好啦。"
        return "我也举好花束啦，林汐开始画吧！"

    env = await _init_env(tmp_path, stream_handler=_stream, enable_decision_routes=False)
    try:
        orchestrator: TurnOrchestrator = env["orchestrator"]
        air: AirCoordinator = env["air"]
        llm: _StubMultiResidentLLM = env["llm"]

        # Part A: 21:22 exact prompt -> Level 2 ('咱们四个') wins over Level 3 ('林汐')
        events_a = await _collect_events(
            orchestrator.send_turn(
                channel="in_person",
                room_key="room:home_living",
                room_id="home_living",
                visible_char_ids=THREE_RESIDENTS,
                content="咱们四个来张合照吧，林汐来画",
            )
        )
        dec_a = next(e for e in events_a if e.get("type") == "air_decision")
        assert dec_a["level"] == "level2_group_wake"
        assert dec_a["reason"] == "group_wake_word:咱们四个"
        assert dec_a["targets"] == THREE_RESIDENTS
        assert len(llm.complete_calls) == 0
        assert len(env["decision_requests"]) == 0
        assert [e["character_id"] for e in events_a if e.get("type") == "character_done"] == THREE_RESIDENTS

        # Part B: Single initial speaker (林汐) mentions 白桃 first, then 星野 -> [林汐, 白桃, 星野]
        phase["step"] = "mention_baitao_then_xingye"
        llm.reset_records()
        events_b = await _collect_events(
            orchestrator.send_turn(
                channel="in_person",
                room_key="room:home_living",
                room_id="home_living",
                visible_char_ids=THREE_RESIDENTS,
                content="@林汐 来画一张合照吧",
            )
        )
        done_b = [e for e in events_b if e.get("type") == "character_done"]
        assert [e["character_id"] for e in done_b] == [CHAR_LINXI, CHAR_BAITAO, CHAR_XINGYE]
        assert [bool(e.get("is_followup")) for e in done_b] == [False, True, True]
        assert air.get_bot_chain_count("room:home_living") == 2
        assert _FOLLOWUP_SILENT_HINT in _flatten_prompt_text(llm.stream_calls[1])
        assert _FOLLOWUP_SILENT_HINT in _flatten_prompt_text(llm.stream_calls[2])

        # Part C: Reverse mention order (星野 mentioned BEFORE 白桃) -> [林汐, 星野, 白桃]
        phase["step"] = "mention_xingye_then_baitao"
        llm.reset_records()
        events_c = await _collect_events(
            orchestrator.send_turn(
                channel="in_person",
                room_key="room:home_living",
                room_id="home_living",
                visible_char_ids=THREE_RESIDENTS,
                content="@林汐 换个站位重新构图吧",
            )
        )
        done_c = [e for e in events_c if e.get("type") == "character_done"]
        assert [e["character_id"] for e in done_c] == [CHAR_LINXI, CHAR_XINGYE, CHAR_BAITAO]
        assert [bool(e.get("is_followup")) for e in done_c] == [False, True, True]
        assert air.get_bot_chain_count("room:home_living") == 2

        # Pure helper contract: @mention priority, dedupe, longest-match self-mention safety, [SILENT]
        profiles = [
            CharacterProfile(id=CHAR_LINXI, name="林汐", aliases=["小汐"], sort_order=0),
            CharacterProfile(id=CHAR_BAITAO, name="白桃", aliases=["桃桃"], sort_order=1),
            CharacterProfile(id=CHAR_XINGYE, name="星野", aliases=["小野"], sort_order=2),
        ]
        assert extract_mentioned_unspoken_peers(
            "白桃先听着，@星野 你来拍板，白桃别急。",
            profiles,
            spoken_ids={CHAR_LINXI},
        ) == [CHAR_XINGYE, CHAR_BAITAO]
        assert extract_mentioned_unspoken_peers("[SILENT]", profiles, spoken_ids={CHAR_LINXI}) == []
        overlap = [
            CharacterProfile(id="c_short", name="小星", sort_order=0),
            CharacterProfile(id="c_long", name="小星河", sort_order=1),
        ]
        assert extract_mentioned_unspoken_peers("我小星河自己能搞定", overlap, spoken_ids={"c_long"}) == []
    finally:
        await _close_env(env)


# ===========================================================================
# 4. Anti-Spam Conservative 1-Hop & Least-Recently-Spoken Fairness
# ===========================================================================


@pytest.mark.asyncio
async def test_unmentioned_casual_chat_1_hop_antispam_and_least_recently_spoken_picks_xingye(
    tmp_path: Path,
) -> None:
    """Without explicit mentions (rule mode, banter off):
    - Even under default air_max_bot_chain=2, unmentioned casual chat stays at 1 hop (hop_initial_followup fires on hop 0 only).
    - Fallback selects least-recently-spoken peer (星野 / char_gamma_03), NOT alphabetical/sort_order first.
    """
    def _decision(_req: dict[str, Any], _idx: int) -> dict[str, Any]:
        return {
            "primary_speaker": {
                "type": "choice",
                "choice": "c0",
                "probabilities": {"c0": 0.82, "c1": 0.10, "c2": 0.08},
            },
            "speak_0": {"type": "noul", "noul": 0.86},
            "speak_1": {"type": "noul", "noul": 0.30},
            "speak_2": {"type": "noul", "noul": 0.28},
            "allow_followup": {"type": "noul", "noul": 0.78},
            "address_all": {"type": "noul", "noul": 0.16},
        }

    def _stream(call: dict[str, Any], _idx: int) -> str:
        if call["character_id"] == CHAR_LINXI:
            return "今天的乌龙茶闻起来挺香的。"
        return "嗯，配点小曲奇刚刚好。"

    env = await _init_env(tmp_path, stream_handler=_stream, decision_handler=_decision)
    try:
        db: Database = env["db"]
        orchestrator: TurnOrchestrator = env["orchestrator"]
        air: AirCoordinator = env["air"]
        timeline: TimelineService = env["timeline"]

        room_key = "room:home_living"
        # Sub-case A: 白桃 spoke recently, 星野 (char_gamma_03, last by sort_order & ID) has NEVER spoken.
        await timeline.append_message(
            channel="in_person",
            room_key=room_key,
            room_id="home_living",
            sender_type="character",
            sender_id=CHAR_BAITAO,
            visible_char_ids=THREE_RESIDENTS,
            content="我刚泡好一壶茶哦！",
        )

        events_a = await _collect_events(
            orchestrator.send_turn(
                channel="in_person",
                room_key=room_key,
                room_id="home_living",
                visible_char_ids=THREE_RESIDENTS,
                content="屋里好香呀",
            )
        )
        done_a = [e for e in events_a if e.get("type") == "character_done"]
        assert [e["character_id"] for e in done_a] == [CHAR_LINXI, CHAR_XINGYE]
        assert [bool(e.get("is_followup")) for e in done_a] == [False, True]
        assert air.get_bot_chain_count(room_key) == 1

        # Sub-case B: Both 星野 and 白桃 have spoken, but 星野 spoke much earlier than 白桃.
        base_now = datetime.now(timezone.utc)
        older_ts = (base_now - timedelta(minutes=10)).strftime("%Y-%m-%dT%H:%M:%S.000000Z")
        newer_ts = (base_now - timedelta(seconds=15)).strftime("%Y-%m-%dT%H:%M:%S.000000Z")
        m_xingye = await timeline.append_message(
            channel="in_person",
            room_key=room_key,
            room_id="home_living",
            sender_type="character",
            sender_id=CHAR_XINGYE,
            visible_char_ids=THREE_RESIDENTS,
            content="我早些时候说过一句。",
        )
        m_baitao = await timeline.append_message(
            channel="in_person",
            room_key=room_key,
            room_id="home_living",
            sender_type="character",
            sender_id=CHAR_BAITAO,
            visible_char_ids=THREE_RESIDENTS,
            content="我刚刚才说完话！",
        )
        async with db.write_transaction() as conn:
            await conn.execute(
                "UPDATE timeline_messages SET created_at = ? WHERE sender_id = ?",
                (older_ts, CHAR_XINGYE),
            )
            await conn.execute(
                "UPDATE timeline_messages SET created_at = ? WHERE id = ?",
                (newer_ts, m_baitao["id"]),
            )
            await conn.execute(
                "UPDATE character_read_cursors SET last_spoke_at = ? WHERE character_id = ?",
                (older_ts, CHAR_XINGYE),
            )
            await conn.execute(
                "UPDATE character_read_cursors SET last_spoke_at = ? WHERE character_id = ?",
                (newer_ts, CHAR_BAITAO),
            )
        assert m_xingye["seq"] < m_baitao["seq"]

        events_b = await _collect_events(
            orchestrator.send_turn(
                channel="in_person",
                room_key=room_key,
                room_id="home_living",
                visible_char_ids=THREE_RESIDENTS,
                content="再聊点别的吧",
            )
        )
        done_b = [e for e in events_b if e.get("type") == "character_done"]
        assert [e["character_id"] for e in done_b] == [CHAR_LINXI, CHAR_XINGYE]
        assert air.get_bot_chain_count(room_key) == 1

        # Helper tie-breaker stability: all never spoken or equal timestamps -> deterministic canonical order
        never_spoken = [
            CharacterProfile(id=CHAR_XINGYE, name="星野", sort_order=2),
            CharacterProfile(id=CHAR_BAITAO, name="白桃", sort_order=1),
        ]
        picked_tie = _pick_least_recently_spoken(never_spoken, recent_messages=[])
        assert picked_tie is not None and picked_tie.id == CHAR_BAITAO
        assert len(env["llm"].complete_calls) == 0
        assert len(env["decision_requests"]) >= 2
    finally:
        await _close_env(env)


# ===========================================================================
# 5. Safety Boundaries — No Ping-Pong, 6-Char Cap 4, Mid-Queue [SILENT],
#    Explicit Config 0/1, and Asleep Third Resident Reverse Isolation
# ===========================================================================


@pytest.mark.asyncio
async def test_no_ping_pong_in_2_and_3_resident_rooms_even_under_max_chain_99(tmp_path: Path) -> None:
    """Distinguish air_allow_banter=False (strictly 1 turn per resident) vs air_allow_banter=True (banter capped at 2, no A->A)."""
    def _stream(call: dict[str, Any], _idx: int) -> str:
        cid = str(call["character_id"])
        if cid == CHAR_LINXI:
            return "白桃你来说说看！"
        if cid == CHAR_BAITAO:
            # Mentions already-spoken 林汐 FIRST, then unspoken 星野
            return "林汐别甩锅呀，星野你来评评理！"
        # 星野 mentions both already-spoken companions
        return "林汐和白桃都别闹啦！"

    env = await _init_env(tmp_path, stream_handler=_stream, air_followup_mode="rule", air_allow_banter=False)
    try:
        db: Database = env["db"]
        orchestrator: TurnOrchestrator = env["orchestrator"]
        air: AirCoordinator = env["air"]

        await db.set_config("air_max_bot_chain", 99)

        # 1. air_allow_banter=False -> strictly 1 turn per resident (NEVER A->B->A)
        await db.set_config("air_allow_banter", False)
        events_2 = await _collect_events(
            orchestrator.send_turn(
                channel="in_person",
                room_key="room:home_living",
                room_id="home_living",
                visible_char_ids=[CHAR_LINXI, CHAR_BAITAO],
                content="@林汐 我们俩聊聊吧",
            )
        )
        done_2 = [e for e in events_2 if e.get("type") == "character_done"]
        assert [e["character_id"] for e in done_2] == [CHAR_LINXI, CHAR_BAITAO]
        assert len({e["character_id"] for e in done_2}) == 2
        assert air.get_bot_chain_count("room:home_living") == 1

        events_3 = await _collect_events(
            orchestrator.send_turn(
                channel="in_person",
                room_key="room:home_living",
                room_id="home_living",
                visible_char_ids=THREE_RESIDENTS,
                content="@林汐 三个人的话题开始吧",
            )
        )
        done_3 = [e for e in events_3 if e.get("type") == "character_done"]
        assert [e["character_id"] for e in done_3] == [CHAR_LINXI, CHAR_BAITAO, CHAR_XINGYE]
        assert len({e["character_id"] for e in done_3}) == 3
        assert air.get_bot_chain_count("room:home_living") == 2

        # 2. air_allow_banter=True -> allows A->B->A banter, strictly capped at 2 turns per resident, NEVER A->A
        await db.set_config("air_allow_banter", True)
        await db.set_config("air_max_bot_chain", 2)
        events_2_banter = await _collect_events(
            orchestrator.send_turn(
                channel="in_person",
                room_key="room:home_living",
                room_id="home_living",
                visible_char_ids=[CHAR_LINXI, CHAR_BAITAO],
                content="@林汐 我们俩拌拌嘴吧",
            )
        )
        done_2_banter = [e for e in events_2_banter if e.get("type") == "character_done"]
        assert [e["character_id"] for e in done_2_banter] == [CHAR_LINXI, CHAR_BAITAO, CHAR_LINXI]
        assert air.get_bot_chain_count("room:home_living") == 2

        await db.set_config("air_max_bot_chain", 99)
        events_2_cap = await _collect_events(
            orchestrator.send_turn(
                channel="in_person",
                room_key="room:home_living",
                room_id="home_living",
                visible_char_ids=[CHAR_LINXI, CHAR_BAITAO],
                content="@林汐 继续拌嘴测单人上限2",
            )
        )
        done_2_cap = [e["character_id"] for e in events_2_cap if e.get("type") == "character_done"]
        assert done_2_cap == [CHAR_LINXI, CHAR_BAITAO, CHAR_LINXI, CHAR_BAITAO]
        assert done_2_cap.count(CHAR_LINXI) == 2
        assert done_2_cap.count(CHAR_BAITAO) == 2
        assert all(a != b for a, b in zip(done_2_cap, done_2_cap[1:]))
        assert air.get_bot_chain_count("room:home_living") == 3
    finally:
        await _close_env(env)


@pytest.mark.asyncio
async def test_six_resident_room_hard_cap_4_hops_via_orchestrator(tmp_path: Path) -> None:
    """In a 6-resident room, default air_max_bot_chain=2 runs 2 hops (3 replies) and =99 is hard-clamped at 4 hops (5 replies)."""
    six_specs = [
        {
            "id": f"char_r{i}",
            "name": f"居民{label}",
            "aliases": [f"小{label}"],
            "short_bio": f"测试居民{label}",
            "sort_order": i - 1,
            "room_id": "home_living",
            "sleep_state": "awake",
        }
        for i, label in enumerate(("一", "二", "三", "四", "五", "六"), start=1)
    ]
    six_ids = [s["id"] for s in six_specs]
    relay_text = {
        "char_r1": "居民二接球！",
        "char_r2": "居民三接球！",
        "char_r3": "居民四接球！",
        "char_r4": "居民五接球！",
        "char_r5": "居民六接球！",
        "char_r6": "居民一接球！",
    }

    def _stream(call: dict[str, Any], _idx: int) -> str:
        return relay_text[str(call["character_id"])]

    env = await _init_env(tmp_path, stream_handler=_stream, residents=six_specs)
    try:
        db: Database = env["db"]
        orchestrator: TurnOrchestrator = env["orchestrator"]
        air: AirCoordinator = env["air"]

        assert DEFAULT_MAX_BOT_CHAIN == 2
        assert MAX_BOT_CHAIN_HARD_LIMIT == 4

        # 1. Default air_max_bot_chain == 2 -> strictly 2 hops (3 replies, 0 dupes)
        events_default = await _collect_events(
            orchestrator.send_turn(
                channel="in_person",
                room_key="room:home_living",
                room_id="home_living",
                visible_char_ids=six_ids,
                content="@居民一 开始六人接力",
            )
        )
        done_default = [e for e in events_default if e.get("type") == "character_done"]
        assert [e["character_id"] for e in done_default] == ["char_r1", "char_r2", "char_r3"]
        assert len({e["character_id"] for e in done_default}) == 3
        assert air.get_bot_chain_count("room:home_living") == 2

        # 2. Explicit air_max_bot_chain=99 -> hard-clamped at 4 hops (5 replies, char_r6 blocked)
        await db.set_config("air_max_bot_chain", 99)
        events_99 = await _collect_events(
            orchestrator.send_turn(
                channel="in_person",
                room_key="room:home_living",
                room_id="home_living",
                visible_char_ids=six_ids,
                content="@居民一 再试一次99上限",
            )
        )
        done_99 = [e for e in events_99 if e.get("type") == "character_done"]
        assert [e["character_id"] for e in done_99] == ["char_r1", "char_r2", "char_r3", "char_r4", "char_r5"]
        assert len({e["character_id"] for e in done_99}) == 5
        assert air.get_bot_chain_count("room:home_living") == 4
    finally:
        await _close_env(env)


@pytest.mark.asyncio
async def test_mid_queue_silent_continues_draining_remaining_peer_and_empty_queue_silent_stops(
    tmp_path: Path,
) -> None:
    """When a queued peer outputs [SILENT]:
    - If earlier reply explicitly queued another unspoken peer, continue draining that remaining peer.
    - If queue is already empty, terminate chain immediately without waking anyone else.
    """
    mode = {"case": "two_queued"}

    def _stream(call: dict[str, Any], _idx: int) -> str:
        cid = str(call["character_id"])
        if mode["case"] == "two_queued":
            if cid == CHAR_LINXI:
                return "白桃帮忙泡壶茶，星野帮忙摆一下碗筷吧。"
            if cid == CHAR_BAITAO:
                return "[SILENT]"
            return "好呀，碗筷我来摆！"
        # one_queued_only: 林汐 only mentions 白桃, who returns [SILENT]
        if cid == CHAR_LINXI:
            return "白桃你觉得茶够不够烫？"
        if cid == CHAR_BAITAO:
            return "  [SILENT]  "
        return "不该触发星野"

    env = await _init_env(tmp_path, stream_handler=_stream)
    try:
        orchestrator: TurnOrchestrator = env["orchestrator"]
        timeline: TimelineService = env["timeline"]

        # Case A: 白桃 [SILENT] swallowed, 星野 still drains from pending_followup_queue!
        events_a = await _collect_events(
            orchestrator.send_turn(
                channel="in_person",
                room_key="room:home_living",
                room_id="home_living",
                visible_char_ids=THREE_RESIDENTS,
                content="@林汐 安排一下晚饭分工",
            )
        )
        done_a = [e for e in events_a if e.get("type") == "character_done"]
        assert [e["character_id"] for e in done_a] == [CHAR_LINXI, CHAR_BAITAO, CHAR_XINGYE]
        assert not done_a[0].get("silent") and done_a[0]["message_id"] is not None
        assert done_a[1].get("silent") is True and done_a[1]["message_id"] is None
        assert not done_a[2].get("silent") and done_a[2]["message_id"] is not None
        assert done_a[2].get("is_followup") is True

        saved_a = [m for m in await timeline.list_messages(room_key="room:home_living") if m["sender_type"] == "character"]
        assert [m["sender_id"] for m in saved_a] == [CHAR_LINXI, CHAR_XINGYE]
        assert all("[SILENT]" not in m["content"] for m in saved_a)

        # Case B: Only 白桃 queued -> returns [SILENT] -> empty queue -> immediate stop, 星野 never called
        mode["case"] = "one_queued_only"
        events_b = await _collect_events(
            orchestrator.send_turn(
                channel="in_person",
                room_key="room:home_living",
                room_id="home_living",
                visible_char_ids=THREE_RESIDENTS,
                content="@林汐 看看水开了没",
            )
        )
        done_b = [e for e in events_b if e.get("type") == "character_done"]
        assert [e["character_id"] for e in done_b] == [CHAR_LINXI, CHAR_BAITAO]
        assert done_b[1].get("silent") is True
        assert CHAR_XINGYE not in [e["character_id"] for e in done_b]
    finally:
        await _close_env(env)


@pytest.mark.asyncio
async def test_explicit_air_max_bot_chain_0_and_1_strictly_enforced(tmp_path: Path) -> None:
    """Explicit air_max_bot_chain=0 disables ALL followups even with explicit mentions; =1 caps strictly at 1."""
    def _stream(call: dict[str, Any], _idx: int) -> str:
        cid = str(call["character_id"])
        if cid == CHAR_LINXI:
            return "白桃和星野，快来帮我看看这张草图！"
        if cid == CHAR_BAITAO:
            return "哇画得好好看，星野快来看呀！"
        return "我也来看看！"

    env = await _init_env(tmp_path, stream_handler=_stream)
    try:
        db: Database = env["db"]
        orchestrator: TurnOrchestrator = env["orchestrator"]
        air: AirCoordinator = env["air"]

        # 1. Explicit air_max_bot_chain=0 -> 0 followups (never bypassed by non-empty pending_followup_queue!)
        await db.set_config("air_max_bot_chain", 0)
        events_0 = await _collect_events(
            orchestrator.send_turn(
                channel="in_person",
                room_key="room:home_living",
                room_id="home_living",
                visible_char_ids=THREE_RESIDENTS,
                content="@林汐 看看桌上的草图",
            )
        )
        done_0 = [e for e in events_0 if e.get("type") == "character_done"]
        assert [e["character_id"] for e in done_0] == [CHAR_LINXI]
        assert air.get_bot_chain_count("room:home_living") == 0

        # 2. Explicit air_max_bot_chain=1 -> strictly 1 followup (白桃 only, 星野 capped)
        await db.set_config("air_max_bot_chain", 1)
        events_1 = await _collect_events(
            orchestrator.send_turn(
                channel="in_person",
                room_key="room:home_living",
                room_id="home_living",
                visible_char_ids=THREE_RESIDENTS,
                content="@林汐 再画一版草图看看",
            )
        )
        done_1 = [e for e in events_1 if e.get("type") == "character_done"]
        assert [e["character_id"] for e in done_1] == [CHAR_LINXI, CHAR_BAITAO]
        assert air.get_bot_chain_count("room:home_living") == 1
    finally:
        await _close_env(env)


@pytest.mark.asyncio
async def test_asleep_third_resident_never_pulled_into_followup_when_mentioned(tmp_path: Path) -> None:
    """Reverse isolation guard: when 星野 is asleep in a 3-resident conversation, explicit mentions
    (including @星野) by awake companions MUST NEVER wake or pull 星野 into followup — verified on
    BOTH `phone:group` (RestGate) and `in_person` (room sleep isolation).
    """
    def _stream(call: dict[str, Any], _idx: int) -> str:
        cid = str(call["character_id"])
        if cid == CHAR_LINXI:
            # Mentions sleeping @星野 FIRST, then awake 白桃
            return "@星野 你醒着吗？星野和白桃都说说周末计划吧！"
        if cid == CHAR_BAITAO:
            return "好呀，等星野醒了一起去海边！"
        raise AssertionError("Asleep resident CHAR_XINGYE must NEVER be called by LLM!")

    residents = [
        {
            "id": CHAR_LINXI,
            "name": "林汐",
            "aliases": ["小汐"],
            "short_bio": "吸血鬼插画师",
            "sort_order": 0,
            "room_id": "home_living",
            "sleep_state": "awake",
        },
        {
            "id": CHAR_BAITAO,
            "name": "白桃",
            "aliases": ["桃桃"],
            "short_bio": "元气室友",
            "sort_order": 1,
            "room_id": "home_living",
            "sleep_state": "awake",
        },
        {
            "id": CHAR_XINGYE,
            "name": "星野",
            "aliases": ["小野"],
            "short_bio": "安静室友",
            "sort_order": 2,
            "room_id": "home_living",
            "sleep_state": "asleep",
        },
    ]

    # User starts in home_my_bedroom so phone:group passes same-room guard
    env = await _init_env(
        tmp_path,
        stream_handler=_stream,
        residents=residents,
        user_room_id="home_my_bedroom",
        sleep_gate_enabled=True,
        enable_decision_routes=False,
    )
    try:
        db: Database = env["db"]
        orchestrator: TurnOrchestrator = env["orchestrator"]
        llm: _StubMultiResidentLLM = env["llm"]
        timeline: TimelineService = env["timeline"]

        # --- Channel A: phone:group (RestGate defers asleep 星野; awake companions still relay each other) ---
        phone_events = await _collect_events(
            orchestrator.send_turn(
                channel="phone",
                room_key="phone:group",
                visible_char_ids=THREE_RESIDENTS,
                content="@林汐 群里聊聊周末计划吧",
            )
        )
        assert any(
            e.get("type") == "defer_asleep" and e.get("character_id") == CHAR_XINGYE
            for e in phone_events
        )
        phone_done = [e for e in phone_events if e.get("type") == "character_done"]
        assert [e["character_id"] for e in phone_done] == [CHAR_LINXI, CHAR_BAITAO]
        assert [c["character_id"] for c in llm.stream_calls] == [CHAR_LINXI, CHAR_BAITAO]
        assert CHAR_XINGYE not in [e.get("character_id") for e in phone_events if e.get("type") == "character_start"]

        # Sleep state stays 'asleep' and Scheme 2A symmetric visibility is preserved for wakeup catchup
        row_slp = await db.fetchone(
            "SELECT sleep_state FROM character_states WHERE character_id = ?",
            (CHAR_XINGYE,),
        )
        assert row_slp is not None and row_slp["sleep_state"] == "asleep"
        phone_msgs = await timeline.list_messages(room_key="phone:group")
        assert [m["sender_id"] for m in phone_msgs if m["sender_type"] == "character"] == [CHAR_LINXI, CHAR_BAITAO]
        assert all(CHAR_XINGYE in m["visible_char_ids"] for m in phone_msgs)

        # --- Channel B: in_person room:home_living (same-room sleep isolation) ---
        await db.set_config("user_room_id", "home_living")
        llm.reset_records()
        room_events = await _collect_events(
            orchestrator.send_turn(
                channel="in_person",
                room_key="room:home_living",
                room_id="home_living",
                visible_char_ids=THREE_RESIDENTS,
                content="@林汐 小声聊聊明天的早餐",
            )
        )
        room_done = [e for e in room_events if e.get("type") == "character_done"]
        assert [e["character_id"] for e in room_done] == [CHAR_LINXI, CHAR_BAITAO]
        assert [c["character_id"] for c in llm.stream_calls] == [CHAR_LINXI, CHAR_BAITAO]
        assert CHAR_XINGYE not in [e.get("character_id") for e in room_events if e.get("type") == "character_start"]

        row_slp2 = await db.fetchone(
            "SELECT sleep_state FROM character_states WHERE character_id = ?",
            (CHAR_XINGYE,),
        )
        assert row_slp2 is not None and row_slp2["sleep_state"] == "asleep"
        room_msgs = await timeline.list_messages(room_key="room:home_living")
        assert [m["sender_id"] for m in room_msgs if m["sender_type"] == "character"] == [CHAR_LINXI, CHAR_BAITAO]
        assert all(CHAR_XINGYE not in m["visible_char_ids"] for m in room_msgs)

        # --- Channel C: Level 2 group wake ('人齐啦') with asleep 3rd resident never wakes 星野 ---
        llm.reset_records()
        l2_events = await _collect_events(
            orchestrator.send_turn(
                channel="in_person",
                room_key="room:home_living",
                room_id="home_living",
                visible_char_ids=THREE_RESIDENTS,
                content="人齐啦，聊聊晚饭吧",
            )
        )
        l2_dec = next(e for e in l2_events if e.get("type") == "air_decision")
        assert l2_dec["level"] == "level2_group_wake"
        assert l2_dec["targets"] == [CHAR_LINXI, CHAR_BAITAO]
        assert [c["character_id"] for c in llm.stream_calls] == [CHAR_LINXI, CHAR_BAITAO]
    finally:
        await _close_env(env)


# ===========================================================================
# 6. Structured INFO Observability Logs (`air_decision` & `air_followup`)
# ===========================================================================


@pytest.mark.asyncio
async def test_structured_info_logs_air_decision_and_air_followup(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify structured INFO logs `air_decision` and `air_followup` across TurnOrchestrator and AirCoordinator."""
    scenario = {"mode": "peer_mentioned"}

    def _decision(_req: dict[str, Any], _idx: int) -> dict[str, Any]:
        if scenario["mode"] == "peer_mentioned":
            return {
                "primary_speaker": {
                    "type": "choice",
                    "choice": "c0",
                    "probabilities": {"c0": 0.72, "c1": 0.22, "c2": 0.06},
                },
                "speak_0": {"type": "noul", "noul": 0.88},
                "speak_1": {"type": "noul", "noul": 0.75},
                "speak_2": {"type": "noul", "noul": 0.20},
                "allow_followup": {"type": "noul", "noul": 0.20},
                "address_all": {"type": "noul", "noul": 0.12},
            }
        return {
            "primary_speaker": {
                "type": "choice",
                "choice": "c0",
                "probabilities": {"c0": 0.81, "c1": 0.11, "c2": 0.08},
            },
            "speak_0": {"type": "noul", "noul": 0.85},
            "speak_1": {"type": "noul", "noul": 0.25},
            "speak_2": {"type": "noul", "noul": 0.20},
            "allow_followup": {"type": "noul", "noul": 0.79},
            "address_all": {"type": "noul", "noul": 0.10},
        }

    def _stream(call: dict[str, Any], _idx: int) -> str:
        cid = str(call["character_id"])
        if scenario["mode"] == "peer_mentioned":
            if cid == CHAR_LINXI:
                return "星野你觉得灯光会不会太暗？"
            if cid == CHAR_BAITAO:
                return "我觉得挺温馨的。"
            return "嗯，灯光刚好很柔和。"
        if cid == CHAR_LINXI:
            return "今晚微风挺凉爽的。"
        return "确实很舒服。"

    env = await _init_env(tmp_path, stream_handler=_stream, decision_handler=_decision)
    try:
        orchestrator: TurnOrchestrator = env["orchestrator"]
        air: AirCoordinator = env["air"]

        with caplog.at_level(logging.INFO, logger="app.chat.air_coordinator"), caplog.at_level(
            logging.INFO, logger="app.chat.turn_orchestrator"
        ):
            # 1. TurnOrchestrator: Level 4 decision + peer_mentioned followup
            caplog.clear()
            await _collect_events(
                orchestrator.send_turn(
                    channel="in_person",
                    room_key="room:home_living",
                    room_id="home_living",
                    visible_char_ids=THREE_RESIDENTS,
                    content="这盏落地灯怎么样？",
                )
            )
            air_dec_logs = [
                r.message
                for r in caplog.records
                if r.name == "app.chat.air_coordinator" and r.levelno == logging.INFO and r.message.startswith("air_decision ")
            ]
            orch_fu_logs = [
                r.message
                for r in caplog.records
                if r.name == "app.chat.turn_orchestrator" and r.levelno == logging.INFO and r.message.startswith("air_followup ")
            ]
            assert len(air_dec_logs) == 1
            assert "room_key=room:home_living" in air_dec_logs[0]
            assert "present_count=3" in air_dec_logs[0]
            assert "level=level4_judge" in air_dec_logs[0]
            assert f"targets=['{CHAR_LINXI}', '{CHAR_BAITAO}']" in air_dec_logs[0]
            assert "followup=False" in air_dec_logs[0]
            assert f"reason=decision:primary={CHAR_LINXI}" in air_dec_logs[0]
            assert f"secondary={CHAR_BAITAO}(speak=0.75,p=0.22)" in air_dec_logs[0]
            assert len(env["llm"].complete_calls) == 0

            assert len(orch_fu_logs) == 1
            assert "room_key=room:home_living" in orch_fu_logs[0]
            assert "hop=0" in orch_fu_logs[0]
            assert f"prev_speaker={CHAR_BAITAO}" in orch_fu_logs[0]
            assert f"next_speaker={CHAR_XINGYE}" in orch_fu_logs[0]
            assert "reason=peer_mentioned" in orch_fu_logs[0]
            assert "queue_remaining=0" in orch_fu_logs[0]

            # 2. TurnOrchestrator: initial_followup log reason
            scenario["mode"] = "initial_followup"
            caplog.clear()
            await _collect_events(
                orchestrator.send_turn(
                    channel="in_person",
                    room_key="room:home_living",
                    room_id="home_living",
                    visible_char_ids=THREE_RESIDENTS,
                    content="窗外夜景真好看",
                )
            )
            orch_fu_logs_2 = [
                r.message
                for r in caplog.records
                if r.name == "app.chat.turn_orchestrator" and r.levelno == logging.INFO and r.message.startswith("air_followup ")
            ]
            assert len(orch_fu_logs_2) == 1
            assert "hop=0" in orch_fu_logs_2[0]
            assert f"prev_speaker={CHAR_LINXI}" in orch_fu_logs_2[0]
            assert "reason=initial_followup" in orch_fu_logs_2[0]
            assert "queue_remaining=0" in orch_fu_logs_2[0]

            # 3. AirCoordinator.run_multi_character_turn: air_decision + 2-hop air_followup logs with queue_remaining
            caplog.clear()

            async def _gen(char_id: str, is_followup: bool = False) -> str:
                if char_id == CHAR_LINXI:
                    return "白桃和星野都来说一句吧！"
                return "好呀！"

            await air.run_multi_character_turn(
                room_key="room:direct_log",
                user_message="@林汐 发起接力",
                present_characters=THREE_RESIDENTS,
                generate_for_char=_gen,
                persist_if_missing=True,
            )
            direct_dec_logs = [
                r.message
                for r in caplog.records
                if r.name == "app.chat.air_coordinator" and r.levelno == logging.INFO and r.message.startswith("air_decision ")
            ]
            direct_fu_logs = [
                r.message
                for r in caplog.records
                if r.name == "app.chat.air_coordinator" and r.levelno == logging.INFO and r.message.startswith("air_followup ")
            ]
            assert len(direct_dec_logs) == 1
            assert "room_key=room:direct_log" in direct_dec_logs[0]
            assert "level=level1_at_mention" in direct_dec_logs[0]
            assert len(direct_fu_logs) == 2
            assert f"hop=0 prev_speaker={CHAR_LINXI} next_speaker={CHAR_BAITAO}" in direct_fu_logs[0]
            assert "style=answer" in direct_fu_logs[0]
            assert "reason=peer_mentioned" in direct_fu_logs[0]
            assert "queue_remaining=1" in direct_fu_logs[0]
            assert f"hop=1 prev_speaker={CHAR_BAITAO} next_speaker={CHAR_XINGYE}" in direct_fu_logs[1]
            assert "style=answer" in direct_fu_logs[1]
            assert "reason=peer_mentioned" in direct_fu_logs[1]
            assert "queue_remaining=0" in direct_fu_logs[1]
    finally:
        await _close_env(env)
