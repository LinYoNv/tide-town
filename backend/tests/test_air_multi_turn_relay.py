"""Dedicated regression test suite for multi-turn AIR relay (pure decision models) & safe disable-thinking.

Covers:
1. Version & default relay config contract (`APP_VERSION == "1.1.0"`, pure decision timeout/constants, old-DB safe defaults)
2. 2-resident banter (`A -> B -> A`), per-speaker cap=2, strict no consecutive `A -> A`,
   independent multi-bubble persistence/draft isolation, and `air_allow_banter=False` 0ms stop
3. 3+ resident multi-turn relay (`A -> B -> C` & `A -> B -> C -> A` under `air_max_bot_chain=3`)
4. Dedicated `air_judge_b` / `air_judge_a` followup decision director (`decision_gemini` & `decision_systemone`):
   - Route priority fallback (`air_judge_b` -> `air_judge_a` -> `rule_fallback`; NEVER `utility_default` / `chat_main`)
   - Structured `build_followup_decision_request` & `interpret_followup_decision` protocol, `STOP`,
     `choice_p >= 0.68` override, styles, anti-self-consecutive & invalid ID safety
   - Reverse anti-stall guards (capped / empty eligible -> strictly 0 decision HTTP calls, 0ms stop)
   - 3+ char explicit `@mention` of unspoken peer -> 0ms `fast_mention` without calling decision model
   - Decision timeout, malformed response & HTTP 5xx graceful stop without breaking the main turn
5. Pure rule fast mode (`air_followup_mode="rule"`): 0 decision calls & 0 chat LLM calls for mention relay & banter
6. Safe disable-thinking downgrade in `LLMClient` (`openai_responses`, `openai_chat`, `gemini_native`):
   - Protocol-native param injection, internal key stripping, explicit param preservation
   - HTTP 400/422 auto-strip retry + `_thinking_param_unsupported` cache (2nd call = 1 HTTP req!)
   - HTTP 429 strictly 0 retries
7. Room-level mid-relay interruption on `in_person` multi-char rooms (cancels in-flight decision call & remaining hops)
8. `phone:group` online/asleep member injection in `PromptComposer` `<live_state>` (byte-identical `static_prefix`)
9. `GET/PUT /api/system/config` validation boundaries for `air_max_bot_chain`, `air_allow_banter`, `air_followup_mode`

External LLM/HTTP boundaries use explicit ``[STUB: ...]`` doubles (`httpx.MockTransport` with `trust_env=False` or async stub).
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from pathlib import Path
from typing import Any, AsyncIterator, Callable

import httpx
import pytest

try:
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse

    _HAS_FASTAPI = True
except ImportError:  # pragma: no cover - local runs without fastapi still execute all core tests
    FastAPI = None  # type: ignore[assignment,misc]
    Request = None  # type: ignore[assignment,misc]
    JSONResponse = None  # type: ignore[assignment,misc]
    _HAS_FASTAPI = False

import app.chat.air_coordinator as air_mod
from app.chat.air_coordinator import (
    DECISION_PROTOCOLS,
    DEFAULT_ALLOW_BANTER,
    DEFAULT_FOLLOWUP_CHOICE_OVERRIDE_THRESHOLD,
    DEFAULT_FOLLOWUP_JUDGE_TIMEOUT_S,
    DEFAULT_FOLLOWUP_MODE,
    DEFAULT_FOLLOWUP_SHOULD_THRESHOLD,
    DEFAULT_MAX_BOT_CHAIN,
    FOLLOWUP_STOP_OPTION_KEY,
    MAX_BOT_CHAIN_HARD_LIMIT,
    AirCoordinator,
    CharacterProfile,
    build_followup_decision_request,
    candidate_option_key,
    clamp_max_bot_chain,
    interpret_followup_decision,
)
from app.chat.timeline_service import TimelineService
from app.chat.turn_orchestrator import _FOLLOWUP_STYLE_HINTS, TurnOrchestrator
from app.config import APP_VERSION, AppError, Settings
from app.db.crypto import SecretManager
from app.db.database import Database, utc_now_iso
from app.db.migrations import DEFAULT_SYSTEM_CONFIG, run_migrations
from app.llm.client import LLMClient, LLMResult, LLMStreamChunk
from app.llm.decision_client import DecisionAnswer, DecisionClient, DecisionResult
from app.llm.wire_inspector import WireInspector
from app.prompt.composer import PromptComposer
from app.prompt.templates import AETHER_LIVE_BLOCK_RE, split_system_like_aether_8320
from app.world.rest_gate import RestGate

_ASCII_KEY_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

TEST_PASSWORD = "RelaySuitePassword!2026"

CHAR_LINXI = "char_alpha_01"
CHAR_BAITAO = "char_beta_02"
CHAR_XINGYE = "char_gamma_03"
THREE_RESIDENTS: list[str] = [CHAR_LINXI, CHAR_BAITAO, CHAR_XINGYE]
_CHAR_NAMES: dict[str, str] = {
    CHAR_LINXI: "林汐",
    CHAR_BAITAO: "白桃",
    CHAR_XINGYE: "星野",
}


# ---------------------------------------------------------------------------
# Shared helpers & explicit [STUB: LLM / HTTP upstream] doubles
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


class _RecordingWSHub:
    """In-memory WS hub capturing `(event_type, payload)` broadcasts."""

    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    async def broadcast(self, event_type: str, payload: dict[str, Any]) -> None:
        self.events.append((event_type, dict(payload)))


class _StubRelayLLM:
    """[STUB: LLM] Deterministic async LLM double for stream_chat() and complete()."""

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
        self.cancelled_complete_purposes: list[str] = []

    def reset_records(self) -> None:
        self.stream_calls.clear()
        self.complete_calls.clear()
        self.cancelled_complete_purposes.clear()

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
        call_record: dict[str, Any] = {
            "idx": call_idx,
            "purpose": purpose,
            "system_prompt": system_prompt,
            "messages": list(messages or []),
            "manifest": manifest,
            "character_id": character_id,
            "cancel_event": cancel_event,
        }
        self.stream_calls.append(call_record)

        if self._stream_handler is not None:
            spec = self._stream_handler(call_record, call_idx)
            if asyncio.iscoroutine(spec):
                spec = await spec
        else:
            spec = {"content": self.default_reply}

        if isinstance(spec, str):
            spec = {"content": spec}

        on_start = spec.get("on_start")
        if callable(on_start):
            on_start()

        wait_gate: asyncio.Event | None = spec.get("wait_gate")
        delay_s = float(spec.get("delay_s", 0.0))
        chunks: list[str] = list(spec.get("chunks") or [str(spec.get("content", self.default_reply))])

        for idx, chunk_text in enumerate(chunks):
            if idx == 0 and wait_gate is not None:
                while not wait_gate.is_set():
                    if cancel_event is not None and cancel_event.is_set():
                        raise asyncio.CancelledError("Cancelled inside stub stream")
                    await asyncio.sleep(0.01)
            if delay_s > 0:
                await asyncio.sleep(delay_s)
            if cancel_event is not None and cancel_event.is_set():
                raise asyncio.CancelledError("Cancelled inside stub stream")
            if chunk_text:
                yield LLMStreamChunk(kind="content", delta=chunk_text)

        full_text = "".join(chunks)
        yield LLMStreamChunk(
            kind="done",
            result=LLMResult(
                content=full_text,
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

        try:
            if self._complete_handler is not None:
                outcome = self._complete_handler(call_record, call_idx)
                if asyncio.iscoroutine(outcome):
                    outcome = await outcome
            else:
                raise AssertionError(
                    f"AirCoordinator must NEVER call ordinary chat llm.complete(purpose={purpose!r})"
                )
        except asyncio.CancelledError:
            self.cancelled_complete_purposes.append(purpose)
            raise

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


def _sse_openai_chat(content: str) -> bytes:
    chunks = [
        "data: "
        + json.dumps({"choices": [{"delta": {"content": content}, "finish_reason": None}]}, ensure_ascii=False)
        + "\n\n",
        "data: "
        + json.dumps(
            {
                "choices": [{"delta": {}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 30, "completion_tokens": 12, "total_tokens": 42},
            },
            ensure_ascii=False,
        )
        + "\n\n",
        "data: [DONE]\n\n",
    ]
    return "".join(chunks).encode("utf-8")


def _sse_openai_responses(content: str) -> bytes:
    chunks = [
        "data: " + json.dumps({"type": "response.output_text.delta", "delta": content}, ensure_ascii=False) + "\n\n",
        "data: "
        + json.dumps(
            {
                "type": "response.completed",
                "response": {"usage": {"input_tokens": 28, "output_tokens": 10, "total_tokens": 38}},
            },
            ensure_ascii=False,
        )
        + "\n\n",
    ]
    return "".join(chunks).encode("utf-8")


def _sse_gemini_native(content: str) -> bytes:
    payload = {
        "candidates": [{"content": {"role": "model", "parts": [{"text": content}]}}],
        "usageMetadata": {"promptTokenCount": 26, "candidatesTokenCount": 9, "totalTokenCount": 35},
    }
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")


def _build_followup_answers_from_spec(
    body: dict[str, Any],
    spec: dict[str, Any],
) -> dict[str, Any]:
    """Translate a concise test spec (`{'next_char_id': ..., 'style': ...}`) or raw answers dict
    into a wire-valid SystemOne / Gemini Decisions `answers` mapping supporting both the merged
    single-candidate `followup_action` schema and the multi-candidate 3-question schema.
    """
    if "followup_action" in spec or "should_followup" in spec or "next_speaker" in spec:
        return dict(spec)

    questions = body.get("questions") or {}
    target = spec.get("next_char_id")
    style = str(spec.get("style") or ("stop" if target is None else "add_on"))
    choice_prob = float(spec.get("choice_prob", 0.84))

    if "followup_action" in questions:
        action_spec = questions.get("followup_action") or {}
        action_criteria: dict[str, str] = action_spec.get("criteria") or {}
        action_instr = str(action_spec.get("instructions") or "")
        if target is None or str(target).upper() == FOLLOWUP_STOP_OPTION_KEY:
            other_p = round((1.0 - 0.82) / max(1, len(action_criteria) - 1), 4)
            probs = {k: (0.82 if k == FOLLOWUP_STOP_OPTION_KEY else other_p) for k in action_criteria}
            return {
                "followup_action": {
                    "type": "choice",
                    "choice": FOLLOWUP_STOP_OPTION_KEY,
                    "probabilities": probs,
                }
            }
        target_str = str(target)
        target_name = _CHAR_NAMES.get(target_str, target_str)
        # Only map to a valid style if target matches the sole eligible candidate described in instructions.
        # Otherwise (e.g. adversarial last_speaker_id / ghost ID), emit raw target_str to exercise guardrails.
        if f"当前唯一合格候选同伴为 {target_name}" in action_instr and style in action_criteria:
            other_p = round((1.0 - choice_prob) / max(1, len(action_criteria) - 1), 4)
            probs = {k: (choice_prob if k == style else other_p) for k in action_criteria}
            return {
                "followup_action": {
                    "type": "choice",
                    "choice": style,
                    "probabilities": probs,
                }
            }
        return {
            "followup_action": {
                "type": "choice",
                "choice": target_str,
                "probabilities": {target_str: choice_prob},
            }
        }

    criteria: dict[str, str] = questions.get("next_speaker", {}).get("criteria") or {}

    if target is None or str(target).upper() == FOLLOWUP_STOP_OPTION_KEY:
        probs = {k: (0.82 if k == FOLLOWUP_STOP_OPTION_KEY else 0.09) for k in criteria}
        return {
            "should_followup": {"type": "noul", "noul": float(spec.get("should_noul", 0.18))},
            "next_speaker": {"type": "choice", "choice": FOLLOWUP_STOP_OPTION_KEY, "probabilities": probs},
            "followup_style": {"type": "choice", "choice": "add_on"},
        }

    # Resolve target char_id -> exact `c{i}` option key present in `next_speaker.criteria`.
    # If not present (e.g. adversarial last_speaker_id or ghost ID), pass raw target through to test guardrails.
    target_str = str(target)
    target_name = _CHAR_NAMES.get(target_str, target_str)
    matched_key: str | None = None
    for opt_key, desc in criteria.items():
        if opt_key == FOLLOWUP_STOP_OPTION_KEY:
            continue
        if opt_key == target_str or desc.startswith(f"{target_name}：") or desc.startswith(f"{target_name}:"):
            matched_key = opt_key
            break

    chosen_key = matched_key if matched_key is not None else target_str
    probs = {k: (choice_prob if k == chosen_key else 0.08) for k in criteria}
    probs.setdefault(chosen_key, choice_prob)
    return {
        "should_followup": {"type": "noul", "noul": float(spec.get("should_noul", 0.86))},
        "next_speaker": {"type": "choice", "choice": chosen_key, "probabilities": probs},
        "followup_style": {"type": "choice", "choice": style},
    }


async def _init_relay_env(
    tmp_path: Path,
    *,
    stream_handler: Callable[[dict[str, Any], int], Any] | None = None,
    decision_handler: Callable[[dict[str, Any], int], Any] | None = None,
    residents: list[dict[str, Any]] | None = None,
    user_room_id: str = "home_living",
    air_max_bot_chain: int | None = None,
    air_allow_banter: bool | None = None,
    air_followup_mode: str | None = None,
    subdir: str = "data",
) -> dict[str, Any]:
    """Spin up real SQLite + DecisionClient (MockTransport) + AirCoordinator + TurnOrchestrator + PromptComposer."""
    settings = Settings(data_dir=tmp_path / subdir, admin_password=TEST_PASSWORD)
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    await run_migrations(db)

    secrets = SecretManager(settings.secret_path)
    wire = WireInspector(db=db, settings=settings)

    await db.set_config("sleep_gate_enabled", True)
    await db.set_config("phone_debounce_enabled", False)
    await db.set_config("multi_char_reply_mode", "serial")
    await db.set_config("user_room_id", user_room_id)
    await db.set_config("user_persona", {"name": "林阳", "description": "潮汐小镇的房东"})
    await db.set_config("system_timezone", "Asia/Shanghai")
    if air_max_bot_chain is not None:
        await db.set_config("air_max_bot_chain", air_max_bot_chain)
    if air_allow_banter is not None:
        await db.set_config("air_allow_banter", air_allow_banter)
    if air_followup_mode is not None:
        await db.set_config("air_followup_mode", air_followup_mode)

    default_residents: list[dict[str, Any]] = [
        {
            "id": CHAR_LINXI,
            "name": "林汐",
            "aliases": ["小汐", "汐汐"],
            "short_bio": "嘴硬心软的插画师室友，爱吐槽和速写。",
            "persona": "<Role_Profile>\n你是林汐，嘴硬心软的插画师室友。\n</Role_Profile>",
            "sort_order": 0,
            "room_id": "home_living",
            "sleep_state": "awake",
        },
        {
            "id": CHAR_BAITAO,
            "name": "白桃",
            "aliases": ["桃桃", "小白"],
            "short_bio": "元气温软的室友，爱泡茶、做甜点和接梗。",
            "persona": "<Role_Profile>\n你是白桃，元气温软的室友。\n</Role_Profile>",
            "sort_order": 1,
            "room_id": "home_living",
            "sleep_state": "awake",
        },
        {
            "id": CHAR_XINGYE,
            "name": "星野",
            "aliases": ["小野", "星宝"],
            "short_bio": "安静细心的摄影师室友，擅长冷幽默补刀。",
            "persona": "<Role_Profile>\n你是星野，安静细心的摄影师室友。\n</Role_Profile>",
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
              ('prov_dec_a', 'Decision SystemOne A', 'decision_systemone', 'http://judge-a.test/v1', ?, 0, '["jev-latest"]', 1, ?, ?),
              ('prov_dec_b', 'Decision Gemini B', 'decision_gemini', 'http://judge-b.test/v1beta', ?, 0, '["gemini-decision-preview"]', 1, ?, ?)
            """,
            (
                secrets.encrypt("sk-main"),
                now_iso,
                now_iso,
                secrets.encrypt("sk-util"),
                now_iso,
                now_iso,
                secrets.encrypt("sk-dec-a"),
                now_iso,
                now_iso,
                secrets.encrypt("sk-dec-b"),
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
        await conn.execute(
            "UPDATE model_routes SET provider_id = 'prov_dec_a', model_id = 'jev-latest', updated_at = ? WHERE purpose = 'air_judge_a'",
            (now_iso,),
        )
        await conn.execute(
            "UPDATE model_routes SET provider_id = 'prov_dec_b', model_id = 'gemini-decision-preview', updated_at = ? WHERE purpose = 'air_judge_b'",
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
            raise AssertionError(f"chat_main / utility_default must NEVER be called for AIR decision: {url_str}")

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
            raise AssertionError(f"Unexpected decision HTTP request when no decision_handler configured: {url_str}")

        outcome = decision_handler(req_record, req_idx)
        if asyncio.iscoroutine(outcome):
            outcome = await outcome
        if isinstance(outcome, httpx.Response):
            return outcome

        if isinstance(outcome, dict) and "answers" in outcome:
            payload = dict(outcome)
        elif isinstance(outcome, dict):
            payload = {"answers": _build_followup_answers_from_spec(body, outcome)}
        else:
            raise AssertionError(f"Unsupported decision_handler return type: {type(outcome).__name__}")

        if protocol == "decision_systemone":
            payload.setdefault("model", body.get("model", "jev-latest"))
            payload.setdefault("usage", {"input_tokens": 90, "output_tokens": 0})
        else:
            payload.setdefault("usage", {"initialInputTokens": 84, "totalInputTokens": 92})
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

    llm = _StubRelayLLM(stream_handler=stream_handler)
    ws_hub = _RecordingWSHub()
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
        ws_hub=ws_hub,
    )
    return {
        "settings": settings,
        "db": db,
        "llm": llm,
        "ws_hub": ws_hub,
        "timeline": timeline,
        "composer": composer,
        "rest_gate": rest_gate,
        "air": air,
        "orchestrator": orchestrator,
        "decision_client": decision_client,
        "decision_requests": decision_requests,
        "http_client": http_client,
    }


async def _close_relay_env(env: dict[str, Any]) -> None:
    await env["orchestrator"].flush_post_turn_tasks(timeout=3.0)
    http_client: httpx.AsyncClient | None = env.get("http_client")
    if http_client is not None:
        await http_client.aclose()
    await env["db"].close()


# ===========================================================================
# 1. Version & Default Config Contract (Old-DB Safe Fallback)
# ===========================================================================


@pytest.mark.asyncio
async def test_v1_0_0_version_and_default_relay_config_contract(tmp_path: Path) -> None:
    """Verify APP_VERSION == '1.1.0', pure decision relay defaults, clamping, and old-DB missing-row fallback."""
    assert APP_VERSION == "1.1.0"
    assert DEFAULT_MAX_BOT_CHAIN == 2
    assert MAX_BOT_CHAIN_HARD_LIMIT == 4
    assert DEFAULT_ALLOW_BANTER is True
    assert DEFAULT_FOLLOWUP_MODE == "judge"
    assert DEFAULT_FOLLOWUP_JUDGE_TIMEOUT_S == 6.0
    assert DECISION_PROTOCOLS == frozenset({"decision_systemone", "decision_gemini"})
    assert not hasattr(air_mod, "DEFAULT_FOLLOWUP_JUDGE_MAX_TOKENS")
    assert not hasattr(air_mod, "DEFAULT_JUDGE_MAX_TOKENS")

    assert DEFAULT_SYSTEM_CONFIG["air_max_bot_chain"] == 2
    assert DEFAULT_SYSTEM_CONFIG["air_allow_banter"] is True
    assert DEFAULT_SYSTEM_CONFIG["air_followup_mode"] == "judge"

    # Defensive clamping (including bool rejection)
    assert clamp_max_bot_chain(None) == 2
    assert clamp_max_bot_chain(True) == 2
    assert clamp_max_bot_chain(False) == 2
    assert clamp_max_bot_chain(-3) == 0
    assert clamp_max_bot_chain(0) == 0
    assert clamp_max_bot_chain(2) == 2
    assert clamp_max_bot_chain(4) == 4
    assert clamp_max_bot_chain(99) == 4

    env = await _init_relay_env(tmp_path)
    try:
        db: Database = env["db"]
        air: AirCoordinator = env["air"]

        # Fresh DB defaults
        cfg_fresh = await air.load_relay_config()
        assert cfg_fresh == {
            "max_bot_chain": 2,
            "allow_banter": True,
            "per_char_cap": 2,
            "followup_mode": "judge",
        }

        # Simulate legacy DB missing all 3 new keys -> safe defaults preserved
        await db.execute_write(
            "DELETE FROM system_config WHERE key IN ('air_max_bot_chain', 'air_allow_banter', 'air_followup_mode')"
        )
        cfg_legacy = await air.load_relay_config()
        assert cfg_legacy == {
            "max_bot_chain": 2,
            "allow_banter": True,
            "per_char_cap": 2,
            "followup_mode": "judge",
        }
    finally:
        await _close_relay_env(env)


# ===========================================================================
# 2. 2-Resident Banter (A -> B -> A), Per-Char Cap 2, No A -> A, Banter Off
# ===========================================================================


@pytest.mark.asyncio
async def test_2char_banter_a_b_a_cap_independent_bubbles_and_no_consecutive_self_reply(
    tmp_path: Path,
) -> None:
    """2-resident room: A -> B -> A banter succeeds with independent bubbles, caps at speak_counts==2, never A -> A."""
    seq_replies = {
        (CHAR_LINXI, 1): "哼，这杯乌龙茶明显是我先挑的茶叶。（LINXI_BUBBLE_1）",
        (CHAR_BAITAO, 1): "才怪呢，林汐你刚才明明只顾着画画！（BAITAO_BUBBLE_1）",
        (CHAR_LINXI, 2): "我那是在观察茶汤颜色好不好！（LINXI_BUBBLE_2）",
        (CHAR_BAITAO, 2): "好好好，画师大人说什么都对～（BAITAO_BUBBLE_2）",
    }
    char_counts: dict[str, int] = {}
    judge_script: list[dict[str, Any]] = []

    def _stream(call: dict[str, Any], _idx: int) -> str:
        cid = str(call["character_id"])
        char_counts[cid] = char_counts.get(cid, 0) + 1
        return seq_replies[(cid, char_counts[cid])]

    def _decision(_req: dict[str, Any], _idx: int) -> dict[str, Any]:
        assert judge_script, "Decision judge should NOT have been called when capped or no eligible peers remain!"
        return judge_script.pop(0)

    env = await _init_relay_env(
        tmp_path,
        stream_handler=_stream,
        decision_handler=_decision,
        air_max_bot_chain=2,
        air_allow_banter=True,
        air_followup_mode="judge",
    )
    try:
        db: Database = env["db"]
        orchestrator: TurnOrchestrator = env["orchestrator"]
        air: AirCoordinator = env["air"]
        llm: _StubRelayLLM = env["llm"]
        timeline: TimelineService = env["timeline"]
        ws_hub: _RecordingWSHub = env["ws_hub"]
        decision_requests: list[dict[str, Any]] = env["decision_requests"]
        two_chars = [CHAR_LINXI, CHAR_BAITAO]

        # Part A: air_max_bot_chain=2 -> A -> B -> A (2 hops), then 0ms capped stop (strictly 2 decision calls)
        judge_script.extend(
            [
                {"next_char_id": CHAR_BAITAO, "style": "banter"},
                {"next_char_id": CHAR_LINXI, "style": "banter"},
            ]
        )
        events_a = await _collect_events(
            orchestrator.send_turn(
                channel="in_person",
                room_key="room:home_living",
                room_id="home_living",
                visible_char_ids=two_chars,
                content="@林汐 这茶是谁泡的呀？",
            )
        )

        starts_a = [e for e in events_a if e.get("type") == "character_start"]
        dones_a = [e for e in events_a if e.get("type") == "character_done"]
        assert [e["character_id"] for e in dones_a] == [CHAR_LINXI, CHAR_BAITAO, CHAR_LINXI]
        assert [bool(e.get("is_followup")) for e in dones_a] == [False, True, True]
        assert dones_a[1].get("followup_style") == "banter"
        assert dones_a[2].get("followup_style") == "banter"
        assert air.get_bot_chain_count("room:home_living") == 2

        # Both bubbles from CHAR_LINXI MUST have distinct draft_id and persisted message_id (zero overwrite!)
        linxi_starts = [e for e in starts_a if e["character_id"] == CHAR_LINXI]
        linxi_dones = [e for e in dones_a if e["character_id"] == CHAR_LINXI]
        assert len(linxi_starts) == 2 and len(linxi_dones) == 2
        assert linxi_starts[0]["draft_id"] != linxi_starts[1]["draft_id"]
        assert linxi_dones[0]["draft_id"] == linxi_starts[0]["draft_id"]
        assert linxi_dones[1]["draft_id"] == linxi_starts[1]["draft_id"]
        assert linxi_dones[0]["message_id"] != linxi_dones[1]["message_id"]
        assert "LINXI_BUBBLE_1" in linxi_dones[0]["content"]
        assert "LINXI_BUBBLE_2" in linxi_dones[1]["content"]

        # Verify WS broadcasts also carry distinct draft_ids for A's 2 bubbles
        ws_linxi_done = [
            p for t, p in ws_hub.events if t == "chat.character_done" and p.get("character_id") == CHAR_LINXI
        ]
        assert len(ws_linxi_done) == 2
        assert ws_linxi_done[0]["draft_id"] != ws_linxi_done[1]["draft_id"]
        assert ws_linxi_done[0]["message_id"] != ws_linxi_done[1]["message_id"]

        # Verify banter prompt hint injected on A's 2nd bubble & A saw B's reply
        assert _FOLLOWUP_STYLE_HINTS["banter"] in _flatten_prompt_text(llm.stream_calls[2])
        assert "BAITAO_BUBBLE_1" in _flatten_prompt_text(llm.stream_calls[2])

        # Strictly 2 decision HTTP calls on air_judge_b (/v1beta/decisions) & 0 ordinary-chat llm.complete() calls!
        assert len(decision_requests) == 2
        assert all(r["url"] == "http://judge-b.test/v1beta/decisions" for r in decision_requests)
        assert len(llm.complete_calls) == 0

        # Persisted timeline contains all 3 distinct character messages in order
        persisted = [
            m for m in await timeline.list_messages(room_key="room:home_living") if m["sender_type"] == "character"
        ]
        assert [m["sender_id"] for m in persisted] == [CHAR_LINXI, CHAR_BAITAO, CHAR_LINXI]
        assert "LINXI_BUBBLE_1" in persisted[0]["content"]
        assert "LINXI_BUBBLE_2" in persisted[2]["content"]

        # Part B: air_max_bot_chain=4 -> A -> B -> A -> B (both capped at 2), then 0ms no_eligible_peers!
        await db.set_config("air_max_bot_chain", 4)
        char_counts.clear()
        llm.reset_records()
        decision_requests.clear()
        judge_script.extend(
            [
                {"next_char_id": CHAR_BAITAO, "style": "banter"},
                {"next_char_id": CHAR_LINXI, "style": "banter"},
                {"next_char_id": CHAR_BAITAO, "style": "banter"},
            ]
        )
        events_b = await _collect_events(
            orchestrator.send_turn(
                channel="in_person",
                room_key="room:home_living",
                room_id="home_living",
                visible_char_ids=two_chars,
                content="@林汐 再拌嘴一轮测单人2次封顶",
            )
        )
        dones_b = [e["character_id"] for e in events_b if e.get("type") == "character_done"]
        assert dones_b == [CHAR_LINXI, CHAR_BAITAO, CHAR_LINXI, CHAR_BAITAO]
        assert dones_b.count(CHAR_LINXI) == 2
        assert dones_b.count(CHAR_BAITAO) == 2
        assert all(a != b for a, b in zip(dones_b, dones_b[1:]))
        # Strictly 3 decision calls: once both reach count=2, eligible_profiles is empty -> 0ms stop!
        assert len(decision_requests) == 3
        assert len(llm.complete_calls) == 0

        # Part C: Strict anti-consecutive guard (both primary air_judge_b and cross-route failover air_judge_a
        # maliciously return last_speaker_id -> both rejected, chain stops cleanly!)
        char_counts.clear()
        llm.reset_records()
        decision_requests.clear()
        judge_script.extend(
            [
                {"next_char_id": CHAR_LINXI, "style": "banter"},  # Malicious A -> A on air_judge_b
                {"next_char_id": CHAR_LINXI, "style": "banter"},  # Malicious A -> A on failover air_judge_a
            ]
        )
        events_c = await _collect_events(
            orchestrator.send_turn(
                channel="in_person",
                room_key="room:home_living",
                room_id="home_living",
                visible_char_ids=two_chars,
                content="@林汐 绝不允许连发测试",
            )
        )
        dones_c = [e["character_id"] for e in events_c if e.get("type") == "character_done"]
        assert dones_c == [CHAR_LINXI]
        assert air.get_bot_chain_count("room:home_living") == 0
        assert len(decision_requests) == 2
        assert len(llm.complete_calls) == 0
    finally:
        await _close_relay_env(env)


@pytest.mark.asyncio
async def test_2char_banter_disabled_stops_0ms_after_b_with_zero_tail_judge_call(
    tmp_path: Path,
) -> None:
    """When air_allow_banter=False in a 2-resident room, B speaking fills per_char_cap=1 -> 0ms stop (0 extra decision calls)."""
    judge_calls_seen: list[dict[str, Any]] = []

    def _stream(call: dict[str, Any], _idx: int) -> str:
        if call["character_id"] == CHAR_LINXI:
            return "今天的晚风真舒服。"
        return "是呀，林汐你别着凉了！"

    def _decision(req: dict[str, Any], _idx: int) -> dict[str, Any]:
        judge_calls_seen.append(req)
        return {"next_char_id": CHAR_BAITAO, "style": "add_on"}

    env = await _init_relay_env(
        tmp_path,
        stream_handler=_stream,
        decision_handler=_decision,
        air_max_bot_chain=3,
        air_allow_banter=False,
        air_followup_mode="judge",
    )
    try:
        orchestrator: TurnOrchestrator = env["orchestrator"]
        air: AirCoordinator = env["air"]
        llm: _StubRelayLLM = env["llm"]

        events = await _collect_events(
            orchestrator.send_turn(
                channel="in_person",
                room_key="room:home_living",
                room_id="home_living",
                visible_char_ids=[CHAR_LINXI, CHAR_BAITAO],
                content="@林汐 吹吹风吧",
            )
        )
        dones = [e["character_id"] for e in events if e.get("type") == "character_done"]
        assert dones == [CHAR_LINXI, CHAR_BAITAO]
        assert air.get_bot_chain_count("room:home_living") == 1
        # Decision model called ONLY once (after A -> picks B). After B finishes, both have count==1 == cap -> 0ms stop!
        assert len(judge_calls_seen) == 1
        assert len(llm.complete_calls) == 0
    finally:
        await _close_relay_env(env)


# ===========================================================================
# 3. 3+ Resident Multi-Turn Relay (A -> B -> C and A -> B -> C -> A)
# ===========================================================================


@pytest.mark.asyncio
async def test_3char_multi_turn_relay_a_b_c_and_a_b_c_a_under_max_bot_chain_3(
    tmp_path: Path,
) -> None:
    """Under air_max_bot_chain=3, 3-resident room runs A -> B -> C (decision STOP) and A -> B -> C -> A (capped 0ms)."""
    counts: dict[str, int] = {}
    judge_script: list[dict[str, Any]] = []

    def _stream(call: dict[str, Any], _idx: int) -> str:
        cid = str(call["character_id"])
        counts[cid] = counts.get(cid, 0) + 1
        return f"{cid}_TURN_{counts[cid]}_MARKER"

    def _decision(_req: dict[str, Any], _idx: int) -> dict[str, Any]:
        assert judge_script, "Unexpected extra decision call!"
        return judge_script.pop(0)

    env = await _init_relay_env(
        tmp_path,
        stream_handler=_stream,
        decision_handler=_decision,
        air_max_bot_chain=3,
        air_allow_banter=True,
        air_followup_mode="judge",
    )
    try:
        orchestrator: TurnOrchestrator = env["orchestrator"]
        air: AirCoordinator = env["air"]
        llm: _StubRelayLLM = env["llm"]
        decision_requests: list[dict[str, Any]] = env["decision_requests"]

        # Scenario 1: A -> B -> C -> STOP
        judge_script.extend(
            [
                {"next_char_id": CHAR_BAITAO, "style": "add_on"},
                {"next_char_id": CHAR_XINGYE, "style": "add_on"},
                {"next_char_id": None, "style": "stop"},
            ]
        )
        ev_abc = await _collect_events(
            orchestrator.send_turn(
                channel="in_person",
                room_key="room:home_living",
                room_id="home_living",
                visible_char_ids=THREE_RESIDENTS,
                content="@林汐 今晚大家看什么电影？",
            )
        )
        done_abc = [e["character_id"] for e in ev_abc if e.get("type") == "character_done"]
        assert done_abc == [CHAR_LINXI, CHAR_BAITAO, CHAR_XINGYE]
        assert air.get_bot_chain_count("room:home_living") == 2
        assert len(decision_requests) == 3
        assert len(llm.complete_calls) == 0

        # Scenario 2: A -> B -> C -> A (3 full hops) -> capped at 3 -> 0ms stop (strictly 3 decision calls!)
        counts.clear()
        llm.reset_records()
        decision_requests.clear()
        judge_script.extend(
            [
                {"next_char_id": CHAR_BAITAO, "style": "add_on"},
                {"next_char_id": CHAR_XINGYE, "style": "banter"},
                {"next_char_id": CHAR_LINXI, "style": "banter"},
            ]
        )
        ev_abca = await _collect_events(
            orchestrator.send_turn(
                channel="in_person",
                room_key="room:home_living",
                room_id="home_living",
                visible_char_ids=THREE_RESIDENTS,
                content="@林汐 选片大战开始",
            )
        )
        done_abca = [e for e in ev_abca if e.get("type") == "character_done"]
        assert [e["character_id"] for e in done_abca] == [CHAR_LINXI, CHAR_BAITAO, CHAR_XINGYE, CHAR_LINXI]
        assert air.get_bot_chain_count("room:home_living") == 3
        assert len(decision_requests) == 3  # Strictly 0 call after hitting bot_chain_count == max_bot_chain!
        assert len(llm.complete_calls) == 0

        # A's 2nd bubble saw both B and C's complete replies and has distinct message_id/draft_id
        assert done_abca[0]["message_id"] != done_abca[3]["message_id"]
        assert done_abca[0]["draft_id"] != done_abca[3]["draft_id"]
        a2_prompt = _flatten_prompt_text(llm.stream_calls[3])
        assert f"{CHAR_BAITAO}_TURN_1_MARKER" in a2_prompt
        assert f"{CHAR_XINGYE}_TURN_1_MARKER" in a2_prompt
    finally:
        await _close_relay_env(env)


# ===========================================================================
# 4. Dedicated `air_judge_b` / `air_judge_a` Followup Director: Routing, Guards, Errors
# ===========================================================================


@pytest.mark.asyncio
async def test_followup_judge_route_priority_fallback_with_real_llm_client(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """[STUB: HTTP upstream] Real DecisionClient + WireInspector + MockTransport (trust_env=False) verifies:
    `air_judge_b` (`decision_gemini`) -> `air_judge_a` (`decision_systemone`) -> `rule_fallback` (0 HTTP calls),
    NEVER falling back to `utility_default` or `chat_main`, and rejecting legacy `openai_chat` bindings.
    """
    settings = Settings(data_dir=tmp_path / "data", admin_password=TEST_PASSWORD)
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    await run_migrations(db)

    secrets = SecretManager(settings.secret_path)
    wire = WireInspector(db=db, settings=settings)
    timeline = TimelineService(db=db, settings=settings)

    now_iso = utc_now_iso()
    async with db.write_transaction() as conn:
        for pid, name, proto, base_url, model_id in (
            ("prov_jb", "Decision Gemini B", "decision_gemini", "http://judge-b.test/v1beta", "gemini-decision-preview"),
            ("prov_ja", "Decision SystemOne A", "decision_systemone", "http://judge-a.test/v1", "jev-latest"),
            ("prov_util", "Utility Chat", "openai_chat", "http://util.test/v1", "flash-util"),
            ("prov_main", "Main Chat", "openai_chat", "http://main-rp.test/v1", "main-rp-model"),
        ):
            await conn.execute(
                """
                INSERT INTO providers
                  (id, name, protocol, base_url, api_key_enc, is_aether_tunnel, models_json, enabled, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, 0, ?, 1, ?, ?)
                """,
                (pid, name, proto, base_url, secrets.encrypt(f"sk-{pid}"), json.dumps([model_id]), now_iso, now_iso),
            )
        await conn.execute(
            "UPDATE model_routes SET provider_id = 'prov_jb', model_id = 'gemini-decision-preview', updated_at = ? WHERE purpose = 'air_judge_b'",
            (now_iso,),
        )
        await conn.execute(
            "UPDATE model_routes SET provider_id = 'prov_ja', model_id = 'jev-latest', updated_at = ? WHERE purpose = 'air_judge_a'",
            (now_iso,),
        )
        await conn.execute(
            "UPDATE model_routes SET provider_id = 'prov_util', model_id = 'flash-util', updated_at = ? WHERE purpose = 'utility_default'",
            (now_iso,),
        )
        await conn.execute(
            "UPDATE model_routes SET provider_id = 'prov_main', model_id = 'main-rp-model', updated_at = ? WHERE purpose = 'chat_main'",
            (now_iso,),
        )

    recorded_requests: list[tuple[str, dict[str, str], dict[str, Any]]] = []
    forbidden_requests: list[str] = []

    def _mock_transport(request: httpx.Request) -> httpx.Response:
        url_str = str(request.url)
        if "util.test" in url_str or "main-rp.test" in url_str or "/chat/completions" in url_str:
            forbidden_requests.append(url_str)
            return httpx.Response(500, text="utility_default / chat_main must NEVER be called!")

        body = json.loads(request.content.decode("utf-8"))
        recorded_requests.append((url_str, dict(request.headers), body))
        if url_str == "http://judge-b.test/v1beta/decisions":
            assert request.headers.get("x-goog-api-key") == "sk-prov_jb"
            assert "input" in body and "questions" in body
            if "followup_action" in body["questions"]:
                answers_b: dict[str, Any] = {
                    "followup_action": {
                        "choice": "banter",
                        "probabilities": {"STOP": 0.10, "banter": 0.80, "add_on": 0.06, "answer": 0.04},
                    },
                }
            else:
                answers_b = {
                    "should_followup": {"noul": 0.88},
                    "next_speaker": {"choice": "c0", "probabilities": {"c0": 0.85, "STOP": 0.15}},
                    "followup_style": {"choice": "banter", "probabilities": {"banter": 0.80, "add_on": 0.15, "answer": 0.05}},
                }
            return httpx.Response(
                200,
                json={
                    "answers": answers_b,
                    "usage": {"initialInputTokens": 70, "totalInputTokens": 80},
                },
            )
        if url_str == "http://judge-a.test/v1/systemone":
            assert request.headers.get("authorization") == "Bearer sk-prov_ja"
            assert "state" in body and "questions" in body
            if "followup_action" in body["questions"]:
                answers_a: dict[str, Any] = {
                    "followup_action": {
                        "type": "choice",
                        "choice": "banter",
                        "probabilities": {"STOP": 0.12, "banter": 0.78, "add_on": 0.06, "answer": 0.04},
                    },
                }
            else:
                answers_a = {
                    "should_followup": {"type": "noul", "noul": 0.86},
                    "next_speaker": {"type": "choice", "choice": "c0", "probabilities": {"c0": 0.82, "STOP": 0.18}},
                    "followup_style": {"type": "choice", "choice": "banter"},
                }
            return httpx.Response(
                200,
                json={
                    "model": "jev-latest",
                    "answers": answers_a,
                    "usage": {"input_tokens": 75, "output_tokens": 0},
                },
            )
        return httpx.Response(404, json={"error": f"unexpected url {url_str}"})

    profiles = [
        CharacterProfile(id=CHAR_LINXI, name="林汐", aliases=["小汐"], short_bio="傲娇画师", sort_order=0),
        CharacterProfile(id=CHAR_BAITAO, name="白桃", aliases=["桃桃"], short_bio="元气室友", sort_order=1),
    ]

    try:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(_mock_transport),
            trust_env=False,
        ) as http_client:
            decision_client = DecisionClient(
                db=db,
                settings=settings,
                secrets=secrets,
                wire_inspector=wire,
                http_client=http_client,
            )
            canary_llm = _StubRelayLLM()
            air = AirCoordinator(
                db=db,
                settings=settings,
                llm_client=canary_llm,
                timeline_service=timeline,
                decision_client=decision_client,
            )

            # 1. All configured -> strictly prefers air_judge_b (`decision_gemini`)
            d1 = await air.decide_followup_speaker(
                room_key="room:home_living",
                speak_counts={CHAR_LINXI: 1},
                last_speaker_id=CHAR_LINXI,
                eligible_profiles=[profiles[1]],
                bot_chain_count=0,
                max_bot_chain=2,
                latest_reply_text="哼，我才不稀罕呢。",
                all_profiles=profiles,
                followup_mode="judge",
            )
            assert d1.next_char_id == CHAR_BAITAO
            assert d1.style == "banter"
            assert d1.path == "judge"
            assert d1.purpose == "air_judge_b"
            assert recorded_requests[-1][0] == "http://judge-b.test/v1beta/decisions"
            assert set(recorded_requests[-1][2]["questions"].keys()) == {"followup_action"}
            assert list(recorded_requests[-1][2]["questions"]["followup_action"]["criteria"].keys()) == [
                "STOP",
                "banter",
                "add_on",
                "answer",
            ]
            assert d1.trace_id is not None
            trace1 = await wire.get_trace(d1.trace_id)
            assert trace1 is not None
            assert trace1["purpose"] == "air_judge_b"
            assert trace1["provider_id"] == "prov_jb"
            assert trace1["wire_request"]["protocol"] == "decision_gemini"

            # 2. Clear air_judge_b -> falls back to air_judge_a (`decision_systemone`)
            await db.execute_write(
                "UPDATE model_routes SET provider_id = NULL, model_id = NULL WHERE purpose = 'air_judge_b'"
            )
            d2 = await air.decide_followup_speaker(
                room_key="room:home_living",
                speak_counts={CHAR_LINXI: 1},
                last_speaker_id=CHAR_LINXI,
                eligible_profiles=[profiles[1]],
                bot_chain_count=0,
                max_bot_chain=2,
                latest_reply_text="哼，我才不稀罕呢。",
                all_profiles=profiles,
                followup_mode="judge",
            )
            assert d2.next_char_id == CHAR_BAITAO
            assert d2.style == "banter"
            assert d2.purpose == "air_judge_a"
            assert recorded_requests[-1][0] == "http://judge-a.test/v1/systemone"
            assert d2.trace_id is not None
            trace2 = await wire.get_trace(d2.trace_id)
            assert trace2 is not None and trace2["purpose"] == "air_judge_a"
            assert trace2["wire_request"]["protocol"] == "decision_systemone"

            # 3. Clear air_judge_a (while utility_default & chat_main remain configured!) ->
            #    MUST NOT call utility_default or chat_main; degrades smoothly to rule_fallback with 0 HTTP calls!
            await db.execute_write(
                "UPDATE model_routes SET provider_id = NULL, model_id = NULL WHERE purpose = 'air_judge_a'"
            )
            req_count_before = len(recorded_requests)
            caplog.clear()
            with caplog.at_level(logging.INFO, logger="app.chat.air_coordinator"):
                assert await air.has_followup_judge_route() is False
                d3 = await air.decide_followup_speaker(
                    room_key="room:home_living",
                    speak_counts={CHAR_LINXI: 1},
                    last_speaker_id=CHAR_LINXI,
                    eligible_profiles=[profiles[1]],
                    bot_chain_count=0,
                    max_bot_chain=2,
                    latest_reply_text="白桃你觉得呢？",
                    all_profiles=profiles,
                    followup_mode="judge",
                )
            assert len(recorded_requests) == req_count_before
            assert d3.path == "rule_fallback"
            assert d3.next_char_id == CHAR_BAITAO
            assert d3.style == "answer"
            assert any("falling back to rule mode" in rec.message for rec in caplog.records)

            # 4. Bind legacy `openai_chat` directly to air_judge_b & air_judge_a ->
            #    strictly rejected with 0 HTTP calls, degrades smoothly to rule_fallback!
            await db.execute_write(
                "UPDATE model_routes SET provider_id = 'prov_util', model_id = 'flash-util' WHERE purpose IN ('air_judge_b', 'air_judge_a')"
            )
            assert await air.has_followup_judge_route() is False
            d4 = await air.decide_followup_speaker(
                room_key="room:home_living",
                speak_counts={CHAR_LINXI: 1},
                last_speaker_id=CHAR_LINXI,
                eligible_profiles=[profiles[1]],
                bot_chain_count=0,
                max_bot_chain=2,
                latest_reply_text="白桃你觉得呢？",
                all_profiles=profiles,
                followup_mode="judge",
            )
            assert len(recorded_requests) == req_count_before
            assert d4.path == "rule_fallback"
            assert d4.next_char_id == CHAR_BAITAO
            assert d4.style == "answer"

            assert forbidden_requests == []
            assert canary_llm.complete_calls == []
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_parse_followup_judge_json_zero_ms_guards_fast_mention_and_timeout_safety(
    tmp_path: Path,
) -> None:
    """Verify structured followup decision protocol (`build_followup_decision_request` / `interpret_followup_decision`),
    0ms capped/empty/fast_mention guards (0 decision HTTP calls), and malformed/timeout/error/cancel safety.
    """
    profiles = [
        CharacterProfile(id=CHAR_LINXI, name="林汐", aliases=["小汐"], short_bio="傲娇画师", sort_order=0),
        CharacterProfile(id=CHAR_BAITAO, name="白桃", aliases=["桃桃"], short_bio="元气室友", sort_order=1),
        CharacterProfile(id=CHAR_XINGYE, name="星野", aliases=["小野"], short_bio="安静观察者", sort_order=2),
    ]
    eligible_bc = [profiles[1], profiles[2]]
    eligible_ids = [CHAR_BAITAO, CHAR_XINGYE]

    # 1. Structured followup builder & interpreter unit contract
    state, questions = build_followup_decision_request(
        "room:home_living",
        [{"sender_name": "林阳", "content": "今晚吃什么"}],
        CHAR_LINXI,
        "哼，我才不挑食呢。",
        profiles,  # intentionally includes last_speaker_id to verify builder filters it out!
        bot_chain_count=0,
        max_bot_chain=2,
        last_speaker_name="林汐",
        speak_counts={CHAR_LINXI: 1},
    )
    assert set(questions.keys()) == {"should_followup", "next_speaker", "followup_style"}
    assert list(questions["next_speaker"]["criteria"].keys()) == [
        candidate_option_key(0),
        candidate_option_key(1),
        FOLLOWUP_STOP_OPTION_KEY,
    ]
    assert "林汐" not in questions["next_speaker"]["criteria"]["c0"]
    assert "白桃" in questions["next_speaker"]["criteria"]["c0"]
    assert "星野" in questions["next_speaker"]["criteria"]["c1"]
    assert set(questions["followup_style"]["criteria"].keys()) == {"banter", "add_on", "answer"}
    for q_key, q_spec in questions.items():
        assert _ASCII_KEY_RE.match(q_key)
        for opt_key in q_spec.get("criteria", {}):
            assert _ASCII_KEY_RE.match(opt_key)
    assert "当前第0跳 / 上限2跳" in state

    # Valid choice + style cases (dict & Gemini positional list probabilities)
    assert interpret_followup_decision(
        {
            "should_followup": {"type": "noul", "noul": 0.85},
            "next_speaker": {"type": "choice", "choice": "c0", "probabilities": {"c0": 0.78, "c1": 0.12, "STOP": 0.10}},
            "followup_style": {"type": "choice", "choice": "banter"},
        },
        eligible_ids,
        CHAR_LINXI,
    )[:2] == (CHAR_BAITAO, "banter")
    assert interpret_followup_decision(
        {
            "should_followup": DecisionAnswer(type="noul", noul=0.90),
            "next_speaker": DecisionAnswer(type="choice", choice="STOP", probabilities=[0.1, 0.1, 0.8]),
            "followup_style": DecisionAnswer(type="choice", choice="banter"),
        },
        eligible_ids,
        CHAR_LINXI,
    )[:2] == (None, "stop")
    # Low should_followup (<0.52) & low choice_p (<0.68) -> stop
    assert DEFAULT_FOLLOWUP_SHOULD_THRESHOLD == 0.52
    assert DEFAULT_FOLLOWUP_CHOICE_OVERRIDE_THRESHOLD == 0.68
    assert interpret_followup_decision(
        {
            "should_followup": {"type": "noul", "noul": 0.40},
            "next_speaker": {"type": "choice", "choice": "c1", "probabilities": {"c0": 0.20, "c1": 0.55, "STOP": 0.25}},
            "followup_style": {"type": "choice", "choice": "add_on"},
        },
        eligible_ids,
        CHAR_LINXI,
    )[:2] == (None, "stop")
    # Low should_followup (<0.52) BUT strong choice_p (>=0.68) -> override selects peer
    assert interpret_followup_decision(
        {
            "should_followup": DecisionAnswer(type="noul", noul=0.41),
            "next_speaker": DecisionAnswer(type="choice", choice="c1", probabilities=[0.10, 0.74, 0.16]),
            "followup_style": DecisionAnswer(type="choice", choice="answer"),
        },
        eligible_ids,
        CHAR_LINXI,
    )[:2] == (CHAR_XINGYE, "answer")
    # Invalid followup_style falls back cleanly to "add_on"
    assert interpret_followup_decision(
        {
            "should_followup": {"type": "noul", "noul": 0.80},
            "next_speaker": {"type": "choice", "choice": "c0", "probabilities": {"c0": 0.75, "STOP": 0.25}},
            "followup_style": {"type": "choice", "choice": "bogus_style"},
        },
        eligible_ids,
        CHAR_LINXI,
    )[:2] == (CHAR_BAITAO, "add_on")

    # Hard invariants: empty, unknown, out-of-range, and last_speaker_id MUST converge safely to (None, "stop")
    for bad_answers, test_elig in (
        ({}, eligible_ids),
        ({"should_followup": {"noul": 0.9}}, eligible_ids),  # missing next_speaker
        ({"should_followup": {"noul": 0.9}, "next_speaker": {"choice": "ghost_char"}}, eligible_ids),
        ({"should_followup": {"noul": 0.9}, "next_speaker": {"choice": "c9"}}, eligible_ids),
        ({"should_followup": {"noul": 0.9}, "next_speaker": {"choice": CHAR_LINXI}}, eligible_ids),
        ({"should_followup": {"noul": 0.9}, "next_speaker": {"choice": "c0"}}, [CHAR_LINXI, CHAR_BAITAO]),
    ):
        nxt, st, _ = interpret_followup_decision(bad_answers, test_elig, CHAR_LINXI)
        assert (nxt, st) == (None, "stop")
        assert nxt != CHAR_LINXI

    # 2. Reverse anti-stall assertions: capped / max=0 / no_eligible_peers / @mention -> STRICTLY 0 decision calls!
    judge_behavior: dict[str, Any] = {"mode": "fail_if_called"}

    async def _decision_handler(_req: dict[str, Any], _idx: int) -> Any:
        mode = judge_behavior["mode"]
        if mode == "fail_if_called":
            raise AssertionError("Followup decision model MUST NOT be invoked on 0ms short-circuit paths!")
        if mode == "timeout":
            await asyncio.sleep(3.0)
            return {"next_char_id": CHAR_BAITAO, "style": "banter"}
        if mode == "error":
            return httpx.Response(502, json={"error": {"message": "upstream 502 simulated failure"}})
        if mode == "malformed_200":
            return httpx.Response(200, json={"unexpected": "missing_answers"})
        if mode == "invalid_id":
            return {"next_char_id": "char_nonexistent", "style": "banter"}
        return {"next_char_id": CHAR_BAITAO, "style": "add_on"}

    env = await _init_relay_env(
        tmp_path,
        stream_handler=lambda call, _i: f"{call['character_id']}_ok",
        decision_handler=_decision_handler,
        air_max_bot_chain=2,
        air_allow_banter=True,
        air_followup_mode="judge",
    )
    try:
        air: AirCoordinator = env["air"]
        llm: _StubRelayLLM = env["llm"]
        orchestrator: TurnOrchestrator = env["orchestrator"]
        decision_requests: list[dict[str, Any]] = env["decision_requests"]

        # 2a. bot_chain_count >= max_bot_chain -> 0ms capped, 0 decision calls
        dec_capped = await air.decide_followup_speaker(
            room_key="room:home_living",
            speak_counts={CHAR_LINXI: 1},
            last_speaker_id=CHAR_LINXI,
            eligible_profiles=eligible_bc,
            bot_chain_count=2,
            max_bot_chain=2,
            latest_reply_text="大家怎么看？",
            all_profiles=profiles,
            followup_mode="judge",
        )
        assert dec_capped.next_char_id is None
        assert dec_capped.path == "capped"
        assert dec_capped.latency_ms == 0
        assert len(decision_requests) == 0

        # 2b. max_bot_chain == 0 -> 0ms capped, 0 decision calls
        dec_zero = await air.decide_followup_speaker(
            room_key="room:home_living",
            speak_counts={CHAR_LINXI: 1},
            last_speaker_id=CHAR_LINXI,
            eligible_profiles=eligible_bc,
            bot_chain_count=0,
            max_bot_chain=0,
            latest_reply_text="@星野 快来说一句",
            all_profiles=profiles,
            followup_mode="judge",
        )
        assert dec_zero.next_char_id is None
        assert dec_zero.path == "capped"
        assert len(decision_requests) == 0

        # 2c. No eligible peers (empty OR all capped/equal to last_speaker) -> 0ms stop, 0 decision calls
        dec_empty = await air.decide_followup_speaker(
            room_key="room:home_living",
            speak_counts={CHAR_LINXI: 1, CHAR_BAITAO: 2, CHAR_XINGYE: 2},
            last_speaker_id=CHAR_LINXI,
            eligible_profiles=profiles,
            bot_chain_count=0,
            max_bot_chain=3,
            latest_reply_text="有人吗？",
            all_profiles=profiles,
            followup_mode="judge",
            allow_banter=True,
        )
        assert dec_empty.next_char_id is None
        assert dec_empty.path == "no_eligible_peers"
        assert dec_empty.latency_ms == 0
        assert len(decision_requests) == 0

        # 2d. 3+ char room explicit `@星野` of unspoken peer -> 0ms fast_mention, 0 decision calls!
        dec_fast = await air.decide_followup_speaker(
            room_key="room:home_living",
            speak_counts={CHAR_LINXI: 1},
            last_speaker_id=CHAR_LINXI,
            eligible_profiles=eligible_bc,
            bot_chain_count=0,
            max_bot_chain=3,
            latest_reply_text="这个构图我觉得很稳，@星野 你来掌镜吧！",
            all_profiles=profiles,
            followup_mode="judge",
        )
        assert dec_fast.next_char_id == CHAR_XINGYE
        assert dec_fast.style == "answer"
        assert dec_fast.path == "fast_mention"
        assert dec_fast.latency_ms == 0
        assert len(decision_requests) == 0

        # 2e. Negative check: plain name (without `@`) in judge mode consults decision model instead of fast_mention!
        judge_behavior["mode"] = "pick_baitao"
        dec_plain = await air.decide_followup_speaker(
            room_key="room:home_living",
            speak_counts={CHAR_LINXI: 1},
            last_speaker_id=CHAR_LINXI,
            eligible_profiles=eligible_bc,
            bot_chain_count=0,
            max_bot_chain=3,
            latest_reply_text="白桃今天泡的茶挺香的。",
            all_profiles=profiles,
            followup_mode="judge",
        )
        assert dec_plain.path == "judge"
        assert dec_plain.next_char_id == CHAR_BAITAO
        assert len(decision_requests) == 1

        # 3a. Invalid/unknown ID returned by decision model -> strictly rejected by parser & blocked safely to stop (never crashes)
        judge_behavior["mode"] = "invalid_id"
        dec_invalid = await air.decide_followup_speaker(
            room_key="room:home_living",
            speak_counts={CHAR_LINXI: 1},
            last_speaker_id=CHAR_LINXI,
            eligible_profiles=eligible_bc,
            bot_chain_count=0,
            max_bot_chain=2,
            latest_reply_text="今晚风挺舒服的。",
            all_profiles=profiles,
            followup_mode="judge",
        )
        assert dec_invalid.next_char_id is None
        assert dec_invalid.style == "stop"
        assert dec_invalid.path == "judge_fallback_stop"
        assert dec_invalid.reason == "judge_error"

        # Malformed HTTP 200 decision payload (missing answers) -> parse error safely converges to judge_fallback_stop
        judge_behavior["mode"] = "malformed_200"
        dec_malformed = await air.decide_followup_speaker(
            room_key="room:home_living",
            speak_counts={CHAR_LINXI: 1},
            last_speaker_id=CHAR_LINXI,
            eligible_profiles=eligible_bc,
            bot_chain_count=0,
            max_bot_chain=2,
            latest_reply_text="今晚风挺舒服的。",
            all_profiles=profiles,
            followup_mode="judge",
        )
        assert dec_malformed.next_char_id is None
        assert dec_malformed.style == "stop"
        assert dec_malformed.path == "judge_fallback_stop"
        assert dec_malformed.reason == "judge_error"

        # 3b. Decision timeout -> fast abort & safe stop
        judge_behavior["mode"] = "timeout"
        t0 = time.monotonic()
        dec_to = await air.decide_followup_speaker(
            room_key="room:home_living",
            speak_counts={CHAR_LINXI: 1},
            last_speaker_id=CHAR_LINXI,
            eligible_profiles=eligible_bc,
            bot_chain_count=0,
            max_bot_chain=2,
            latest_reply_text="嗯哼。",
            all_profiles=profiles,
            followup_mode="judge",
            judge_timeout_s=0.12,
        )
        assert (time.monotonic() - t0) < 0.7
        assert dec_to.next_char_id is None
        assert dec_to.path == "judge_fallback_stop"
        assert dec_to.reason == "judge_timeout"

        # 3c. Decision HTTP 502 error inside full TurnOrchestrator turn -> main turn still finishes cleanly!
        judge_behavior["mode"] = "error"
        events_err = await _collect_events(
            orchestrator.send_turn(
                channel="in_person",
                room_key="room:home_living",
                room_id="home_living",
                visible_char_ids=THREE_RESIDENTS,
                content="@林汐 聊聊晚饭",
            )
        )
        assert [e["character_id"] for e in events_err if e.get("type") == "character_done"] == [CHAR_LINXI]
        assert any(e.get("type") == "done" and not e.get("stopped") for e in events_err)
        assert not any(e.get("type") == "error" for e in events_err)

        # 3d. Public `resolve_profiles` API & secondary cancel check before `create_task`
        resolved = await air.resolve_profiles(THREE_RESIDENTS, room_key="room:home_living")
        assert [p.id for p in resolved] == THREE_RESIDENTS

        cancel_before_dispatch = asyncio.Event()
        orig_select = air._select_followup_judge_purpose

        async def _select_and_cancel() -> str | None:
            purpose = await orig_select()
            cancel_before_dispatch.set()
            return purpose

        air._select_followup_judge_purpose = _select_and_cancel  # type: ignore[method-assign]
        try:
            before_calls = len(decision_requests)
            dec_pre_cancel = await air.decide_followup_speaker(
                room_key="room:home_living",
                speak_counts={CHAR_LINXI: 1},
                last_speaker_id=CHAR_LINXI,
                eligible_profiles=eligible_bc,
                bot_chain_count=0,
                max_bot_chain=2,
                latest_reply_text="嗯哼。",
                all_profiles=profiles,
                followup_mode="judge",
                cancel_event=cancel_before_dispatch,
            )
            assert dec_pre_cancel.next_char_id is None
            assert dec_pre_cancel.path == "cancelled"
            assert dec_pre_cancel.reason == "cancelled"
            assert len(decision_requests) == before_calls, (
                "Secondary cancel_event check before create_task must prevent decision dispatch"
            )
        finally:
            air._select_followup_judge_purpose = orig_select  # type: ignore[method-assign]

        # 3e. Timed-out decision task ignoring cancel past 0.15s and raising late -> swallowed cleanly!
        unhandled_loop_errors: list[dict[str, Any]] = []
        loop = asyncio.get_running_loop()
        prev_handler = loop.get_exception_handler()

        def _capture_loop_exc(
            _loop: asyncio.AbstractEventLoop,
            context: dict[str, Any],
        ) -> None:
            unhandled_loop_errors.append(context)

        orig_decide = air.decision_client.decide

        async def _stubborn_late_failing_judge(**_kwargs: Any) -> DecisionResult:
            try:
                await asyncio.sleep(0.25)
            except asyncio.CancelledError:
                await asyncio.sleep(0.22)
                raise RuntimeError("late decision explosion after reap window")
            raise RuntimeError("late decision explosion")

        loop.set_exception_handler(_capture_loop_exc)
        air.decision_client.decide = _stubborn_late_failing_judge  # type: ignore[method-assign]
        try:
            dec_late = await air.decide_followup_speaker(
                room_key="room:home_living",
                speak_counts={CHAR_LINXI: 1},
                last_speaker_id=CHAR_LINXI,
                eligible_profiles=eligible_bc,
                bot_chain_count=0,
                max_bot_chain=2,
                latest_reply_text="嗯哼。",
                all_profiles=profiles,
                followup_mode="judge",
                judge_timeout_s=0.05,
            )
            assert dec_late.next_char_id is None
            assert dec_late.reason == "judge_timeout"
            # Allow stubborn task to finish and trigger done-callback, then force GC to catch unretrieved exceptions
            await asyncio.sleep(0.32)
            import gc

            gc.collect()
            assert unhandled_loop_errors == [], f"Unexpected unhandled task exceptions: {unhandled_loop_errors}"
        finally:
            air.decision_client.decide = orig_decide  # type: ignore[method-assign]
            loop.set_exception_handler(prev_handler)

        assert len(llm.complete_calls) == 0
    finally:
        await _close_relay_env(env)


# ===========================================================================
# 5. Pure Rule Fast Mode (`air_followup_mode="rule"`, 0 Judge Calls)
# ===========================================================================


@pytest.mark.asyncio
async def test_rule_followup_mode_completes_mention_relay_and_banter_with_zero_judge_calls(
    tmp_path: Path,
) -> None:
    """In `air_followup_mode="rule"`, both 3-char mention relay and 2-char banter finish with strictly 0 decision/LLM calls."""
    scenario = {"case": "3char"}

    def _stream(call: dict[str, Any], _idx: int) -> str:
        cid = str(call["character_id"])
        if scenario["case"] == "3char":
            if cid == CHAR_LINXI:
                return "白桃先泡茶，星野来摆杯子吧。"
            if cid == CHAR_BAITAO:
                return "好呀，水马上开啦！"
            return "杯子我都擦干净摆好了。"
        # 2char banter
        if cid == CHAR_LINXI:
            return "白桃你别偷吃曲奇！"
        return "才没有，林汐你冤枉我！"

    def _forbid_decision(_req: dict[str, Any], _idx: int) -> Any:
        raise AssertionError("Rule mode must NEVER invoke any followup decision call!")

    env = await _init_relay_env(
        tmp_path,
        stream_handler=_stream,
        decision_handler=_forbid_decision,
        air_max_bot_chain=2,
        air_allow_banter=True,
        air_followup_mode="rule",
    )
    try:
        db: Database = env["db"]
        orchestrator: TurnOrchestrator = env["orchestrator"]
        llm: _StubRelayLLM = env["llm"]
        decision_requests: list[dict[str, Any]] = env["decision_requests"]

        # 1. 3-resident mention relay: A -> B -> C with 0 decision/LLM calls
        ev_3 = await _collect_events(
            orchestrator.send_turn(
                channel="in_person",
                room_key="room:home_living",
                room_id="home_living",
                visible_char_ids=THREE_RESIDENTS,
                content="@林汐 准备下午茶吧",
            )
        )
        assert [e["character_id"] for e in ev_3 if e.get("type") == "character_done"] == [
            CHAR_LINXI,
            CHAR_BAITAO,
            CHAR_XINGYE,
        ]
        assert len(decision_requests) == 0
        assert len(llm.complete_calls) == 0

        # 2. 2-resident banter (allow_banter=True): A -> B -> A with 0 decision/LLM calls
        scenario["case"] = "2char"
        ev_2_on = await _collect_events(
            orchestrator.send_turn(
                channel="in_person",
                room_key="room:home_living",
                room_id="home_living",
                visible_char_ids=[CHAR_LINXI, CHAR_BAITAO],
                content="@林汐 曲奇呢？",
            )
        )
        done_2_on = [e for e in ev_2_on if e.get("type") == "character_done"]
        assert [e["character_id"] for e in done_2_on] == [CHAR_LINXI, CHAR_BAITAO, CHAR_LINXI]
        assert done_2_on[2].get("followup_style") == "banter"
        assert len(decision_requests) == 0
        assert len(llm.complete_calls) == 0

        # 3. 2-resident banter off (allow_banter=False): A -> B stops immediately with 0 decision/LLM calls
        await db.set_config("air_allow_banter", False)
        ev_2_off = await _collect_events(
            orchestrator.send_turn(
                channel="in_person",
                room_key="room:home_living",
                room_id="home_living",
                visible_char_ids=[CHAR_LINXI, CHAR_BAITAO],
                content="@林汐 再问一次曲奇",
            )
        )
        assert [e["character_id"] for e in ev_2_off if e.get("type") == "character_done"] == [
            CHAR_LINXI,
            CHAR_BAITAO,
        ]
        assert len(decision_requests) == 0
        assert len(llm.complete_calls) == 0
    finally:
        await _close_relay_env(env)


# ===========================================================================
# 6. `LLMClient` Safe Disable-Thinking Downgrade Across All 3 Protocols
# ===========================================================================


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("protocol", "sse_factory", "has_param_check"),
    [
        (
            "openai_responses",
            _sse_openai_responses,
            lambda b: b.get("reasoning") == {"effort": "none"},
        ),
        (
            "openai_chat",
            _sse_openai_chat,
            lambda b: b.get("reasoning_effort") == "none",
        ),
        (
            "gemini_native",
            _sse_gemini_native,
            lambda b: isinstance(b.get("generationConfig"), dict)
            and b["generationConfig"].get("thinkingConfig") == {"thinkingBudget": 0},
        ),
    ],
)
async def test_llm_client_disable_thinking_injection_400_retry_and_unsupported_cache(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    protocol: str,
    sse_factory: Callable[[str], bytes],
    has_param_check: Callable[[dict[str, Any]], bool],
) -> None:
    """[STUB: HTTP upstream] Verify disable_thinking across all 3 protocols:
    1) Normal injection (and absence when disabled);
    2) First HTTP 400 rejecting thinking param -> auto-strip + 1 retry -> cached in `_thinking_param_unsupported`;
    3) Second request hits cache -> omits thinking param and sends STRICTLY 1 HTTP request;
    4) HTTP 429 strictly performs 0 retries.
    """
    settings = Settings(data_dir=tmp_path / f"data_{protocol}", admin_password=TEST_PASSWORD)
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    await run_migrations(db)

    secrets = SecretManager(settings.secret_path)
    wire = WireInspector(db=db, settings=settings)
    now_iso = utc_now_iso()

    async with db.write_transaction() as conn:
        for pid, model_id, purpose in (
            (f"prov_ok_{protocol}", "fast-ok", "schedule_planner"),
            (f"prov_reject_{protocol}", "fast-reject", "schedule_revisor"),
            (f"prov_always400_{protocol}", "fast-always400", "chat_main"),
            (f"prov_429_{protocol}", "fast-429", "utility_default"),
        ):
            await conn.execute(
                """
                INSERT INTO providers
                  (id, name, protocol, base_url, api_key_enc, is_aether_tunnel, models_json, enabled, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, 0, ?, 1, ?, ?)
                """,
                (
                    pid,
                    pid,
                    protocol,
                    f"http://{pid}.test/v1",
                    secrets.encrypt("sk-test-dummy"),
                    json.dumps([model_id]),
                    now_iso,
                    now_iso,
                ),
            )
            await conn.execute(
                "UPDATE model_routes SET provider_id = ?, model_id = ?, updated_at = ? WHERE purpose = ?",
                (pid, model_id, now_iso, purpose),
            )

    seen_bodies: dict[str, list[dict[str, Any]]] = {
        "ok": [],
        "reject": [],
        "reject_v2": [],
        "always400": [],
        "429": [],
    }

    def _transport(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        body = json.loads(request.content.decode("utf-8"))
        # Internal flag MUST NEVER leak into outbound HTTP body!
        assert "disable_thinking" not in body

        if f"prov_ok_{protocol}" in url:
            seen_bodies["ok"].append(body)
            return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=sse_factory("OK_RESP"))

        if f"prov_reject_{protocol}-v2" in url:
            seen_bodies["reject_v2"].append(body)
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                content=sse_factory('{"n":null,"s":"stop"}'),
            )

        if f"prov_reject_{protocol}" in url:
            seen_bodies["reject"].append(body)
            if has_param_check(body):
                return httpx.Response(
                    400,
                    json={"error": {"message": "Unknown/unsupported thinking parameter"}},
                )
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                content=sse_factory('{"n":null,"s":"stop"}'),
            )

        if f"prov_always400_{protocol}" in url:
            seen_bodies["always400"].append(body)
            return httpx.Response(
                400,
                json={"error": {"message": "Unrelated malformed prompt payload"}},
            )

        seen_bodies["429"].append(body)
        return httpx.Response(
            429,
            json={"error": {"status": "RESOURCE_EXHAUSTED", "message": "rate limited"}},
        )

    try:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(_transport),
            trust_env=False,
        ) as http_client:
            client = LLMClient(
                db=db,
                secrets=secrets,
                wire_inspector=wire,
                settings=settings,
                http_client=http_client,
            )

            # 1a. Normal call WITHOUT disable_thinking -> param NOT injected
            res_normal = await client.complete(
                purpose="schedule_planner",
                system_prompt="sys",
                messages=[{"role": "user", "content": "hi"}],
                manifest={"slots": []},
            )
            assert res_normal.content == "OK_RESP"
            assert not has_param_check(seen_bodies["ok"][-1])

            # 1b. Call WITH disable_thinking=True -> protocol-native param injected
            res_fast = await client.complete(
                purpose="schedule_planner",
                system_prompt="sys",
                messages=[{"role": "user", "content": "hi"}],
                manifest={"slots": []},
                params={"temperature": 0.0, "max_tokens": 32, "disable_thinking": True},
            )
            assert res_fast.content == "OK_RESP"
            assert has_param_check(seen_bodies["ok"][-1])

            # 1c. Explicit caller thinking config is preserved (never overwritten by disable_thinking=True)
            explicit_params: dict[str, Any] = (
                {"reasoning": {"effort": "high"}}
                if protocol == "openai_responses"
                else (
                    {"reasoning_effort": "low"}
                    if protocol == "openai_chat"
                    else {"generationConfig": {"thinkingConfig": {"thinkingBudget": 512}}}
                )
            )
            res_explicit = await client.complete(
                purpose="schedule_planner",
                system_prompt="sys",
                messages=[{"role": "user", "content": "explicit"}],
                manifest={"slots": []},
                params={**explicit_params, "disable_thinking": True},
            )
            assert res_explicit.content == "OK_RESP"
            assert not has_param_check(seen_bodies["ok"][-1])
            if protocol == "openai_responses":
                assert seen_bodies["ok"][-1]["reasoning"] == {"effort": "high"}
            elif protocol == "openai_chat":
                assert seen_bodies["ok"][-1]["reasoning_effort"] == "low"
            else:
                assert seen_bodies["ok"][-1]["generationConfig"]["thinkingConfig"] == {"thinkingBudget": 512}

            # 2. Upstream returns HTTP 400 on first attempt -> auto-strip + retry succeeds + cached!
            with caplog.at_level(logging.INFO, logger="app.llm.client"):
                res_fallback_1 = await client.complete(
                    purpose="schedule_revisor",
                    system_prompt="sys",
                    messages=[{"role": "user", "content": "decide"}],
                    manifest={"slots": []},
                    params={"temperature": 0.0, "max_tokens": 32},
                    disable_thinking=True,
                )
            assert res_fallback_1.content == '{"n":null,"s":"stop"}'
            assert len(seen_bodies["reject"]) == 2
            assert has_param_check(seen_bodies["reject"][0]) is True
            assert has_param_check(seen_bodies["reject"][1]) is False

            cache_key = (
                f"prov_reject_{protocol}",
                protocol,
                f"http://prov_reject_{protocol}.test/v1",
                "fast-reject",
            )
            assert cache_key in client._thinking_param_unsupported
            assert any("disable_thinking" in rec.message for rec in caplog.records)

            tr_fallback = await wire.get_trace(res_fallback_1.trace_id)
            assert tr_fallback is not None
            assert tr_fallback["response_meta"].get("thinking_param_fallback") is True

            # 3. Second request to same (provider_id, protocol, base_url, model_id) -> cache hit, STRICTLY 1 HTTP req!
            seen_bodies["reject"].clear()
            res_fallback_2 = await client.complete(
                purpose="schedule_revisor",
                system_prompt="sys",
                messages=[{"role": "user", "content": "decide again"}],
                manifest={"slots": []},
                params={"temperature": 0.0, "max_tokens": 32, "disable_thinking": True},
            )
            assert res_fallback_2.content == '{"n":null,"s":"stop"}'
            assert len(seen_bodies["reject"]) == 1, "Cached unsupported route must send strictly 1 HTTP request!"
            assert has_param_check(seen_bodies["reject"][0]) is False

            # 3b. Changing provider base_url MUST NOT hit the stale negative cache
            async with db.write_transaction() as conn:
                await conn.execute(
                    "UPDATE providers SET base_url = ? WHERE id = ?",
                    (f"http://prov_reject_{protocol}-v2.test/v1", f"prov_reject_{protocol}"),
                )
            res_v2 = await client.complete(
                purpose="schedule_revisor",
                system_prompt="sys",
                messages=[{"role": "user", "content": "new relay url"}],
                manifest={"slots": []},
                params={"temperature": 0.0, "max_tokens": 32, "disable_thinking": True},
            )
            assert res_v2.content == '{"n":null,"s":"stop"}'
            assert len(seen_bodies["reject_v2"]) == 1
            assert has_param_check(seen_bodies["reject_v2"][0]) is True

            # 3c. Negative check: unrelated HTTP 400 (retry ALSO returns 400) MUST NOT pollute cache!
            with pytest.raises(AppError) as exc_400:
                await client.complete(
                    purpose="chat_main",
                    system_prompt="sys",
                    messages=[{"role": "user", "content": "unrelated 400"}],
                    manifest={"slots": []},
                    disable_thinking=True,
                )
            assert exc_400.value.code == "ERR_UPSTREAM_HTTP"
            assert exc_400.value.detail["upstream_status"] == 400
            assert len(seen_bodies["always400"]) == 2
            assert has_param_check(seen_bodies["always400"][0]) is True
            assert has_param_check(seen_bodies["always400"][1]) is False
            always400_cache_key = (
                f"prov_always400_{protocol}",
                protocol,
                f"http://prov_always400_{protocol}.test/v1",
                "fast-always400",
            )
            assert always400_cache_key not in client._thinking_param_unsupported

            # 3d. Gemini native shallow-copy & snake_case `generation_config` non-dual-key defense
            if protocol == "gemini_native":
                orig_gen_cfg = {"temperature": 0.1}
                body_camel: dict[str, Any] = {"generationConfig": orig_gen_cfg}
                assert LLMClient._apply_disable_thinking("gemini_native", body_camel) is True
                assert "thinkingConfig" not in orig_gen_cfg, "Must shallow-copy generationConfig!"
                assert body_camel["generationConfig"]["thinkingConfig"] == {"thinkingBudget": 0}

                orig_snake_cfg = {"temperature": 0.2}
                body_snake: dict[str, Any] = {"generation_config": orig_snake_cfg}
                assert LLMClient._apply_disable_thinking("gemini_native", body_snake) is True
                assert "generationConfig" not in body_snake, "Must not create dual generationConfig key!"
                assert "thinking_config" not in orig_snake_cfg
                assert body_snake["generation_config"]["thinking_config"] == {"thinking_budget": 0}
                stripped_snake = LLMClient._strip_auto_disable_thinking("gemini_native", body_snake)
                assert stripped_snake == {"generation_config": {"temperature": 0.2}}

                body_snake_explicit: dict[str, Any] = {
                    "generation_config": {"thinking_config": {"thinking_budget": 128}}
                }
                assert LLMClient._apply_disable_thinking("gemini_native", body_snake_explicit) is False
                assert "generationConfig" not in body_snake_explicit

            # 4. Negative check: HTTP 429 MUST NOT retry even with disable_thinking=True
            with pytest.raises(AppError) as exc_429:
                await client.complete(
                    purpose="utility_default",
                    system_prompt="sys",
                    messages=[{"role": "user", "content": "rate limit"}],
                    manifest={"slots": []},
                    disable_thinking=True,
                )
            assert exc_429.value.code == "ERR_UPSTREAM_RATE_LIMITED"
            assert len(seen_bodies["429"]) == 1
    finally:
        await db.close()


# ===========================================================================
# 7. Room-Level Interrupt on `in_person` Multi-Char Rooms During Relay
# ===========================================================================


@pytest.mark.asyncio
async def test_in_person_room_interrupt_cancels_inflight_followup_judge_and_remaining_hops(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """In an `in_person` multi-char room, a new user message during relay triggers `cancel_event`,
    aborting both in-flight `air_judge_b` and any remaining hops while preserving completed Turn 1 bubbles.
    """
    phase: dict[str, Any] = {"step": "inflight_judge", "is_turn2": False}
    judge_entered = asyncio.Event()
    hop1_started = asyncio.Event()
    hop1_release = asyncio.Event()
    stream_log: list[tuple[str, str]] = []

    def _stream(call: dict[str, Any], _idx: int) -> dict[str, Any]:
        cid = str(call["character_id"])
        is_turn2 = bool(phase["is_turn2"])
        tag = "turn2" if is_turn2 else "turn1"
        stream_log.append((tag, cid))

        if phase["step"] == "inflight_judge":
            if is_turn2:
                return {"content": "收到你的插话啦！"}
            return {"content": "林汐先回第一句。（TURN1_A_PERSISTED）"}

        # Phase B: interrupt during hop-1 B reply (C must never be called!)
        if is_turn2:
            return {"content": "收到第二次插话啦！"}
        if cid == CHAR_LINXI:
            return {"content": "白桃和星野快来聊聊！（TURN1B_A_PERSISTED）"}
        if cid == CHAR_BAITAO:
            return {
                "chunks": ["白桃说到一半被插话..."],
                "on_start": hop1_started.set,
                "wait_gate": hop1_release,
            }
        raise AssertionError("CHAR_XINGYE (remaining hop) MUST NOT start after room interrupt!")

    async def _decision(_req: dict[str, Any], idx: int) -> dict[str, Any]:
        if phase["step"] == "inflight_judge" and idx == 1:
            judge_entered.set()
            await asyncio.sleep(3.0)
            return {"next_char_id": CHAR_BAITAO, "style": "banter"}
        return {"next_char_id": None, "style": "stop"}

    env = await _init_relay_env(
        tmp_path,
        stream_handler=_stream,
        decision_handler=_decision,
        air_max_bot_chain=3,
        air_allow_banter=True,
        air_followup_mode="judge",
    )
    try:
        db: Database = env["db"]
        orchestrator: TurnOrchestrator = env["orchestrator"]
        llm: _StubRelayLLM = env["llm"]
        timeline: TimelineService = env["timeline"]

        # --- Part A: Interrupt while `air_judge_b` is in-flight after A finishes ---
        with caplog.at_level(logging.INFO, logger="app.chat"):
            run1, q1 = await orchestrator.start_send_turn(
                channel="in_person",
                room_key="room:home_living",
                room_id="home_living",
                visible_char_ids=THREE_RESIDENTS,
                content="@林汐 先聊第一轮",
            )
            t1_collector = asyncio.create_task(_collect_events(orchestrator.iter_run_events(run1, q1)))

            await asyncio.wait_for(judge_entered.wait(), timeout=2.0)

            phase["is_turn2"] = True
            t_int_start = time.monotonic()
            # User interrupts right while air_judge_b is thinking!
            events_2 = await _collect_events(
                orchestrator.send_turn(
                    channel="in_person",
                    room_key="room:home_living",
                    room_id="home_living",
                    visible_char_ids=THREE_RESIDENTS,
                    content="@星野 插话新消息！",
                )
            )
            interrupt_elapsed = time.monotonic() - t_int_start
            events_1 = await asyncio.wait_for(t1_collector, timeout=2.0)

        assert interrupt_elapsed < 1.5, f"Interrupt took too long ({interrupt_elapsed:.2f}s)"
        assert run1.cancel_event.is_set() is True
        assert any(e.get("type") == "superseded" for e in events_1)
        assert any(e.get("type") == "character_done" and e["character_id"] == CHAR_LINXI for e in events_1)
        assert not any(e.get("type") == "character_done" and e["character_id"] == CHAR_BAITAO for e in events_1)
        assert any(e.get("type") == "character_done" and e["character_id"] == CHAR_XINGYE for e in events_2)
        assert any("air_interrupted" in r.message for r in caplog.records)
        assert len(llm.complete_calls) == 0

        # Turn 1's completed A bubble is preserved intact in timeline_messages
        msgs_a = await timeline.list_messages(room_key="room:home_living")
        assert any("TURN1_A_PERSISTED" in m["content"] for m in msgs_a)
        assert any("收到你的插话啦！" in m["content"] for m in msgs_a)

        # --- Part B: Interrupt mid-hop-1 (rule mode) cancels remaining hop (CHAR_XINGYE never called) ---
        phase["step"] = "mid_hop1"
        phase["is_turn2"] = False
        await db.set_config("air_followup_mode", "rule")
        await db.set_config("air_allow_banter", False)
        stream_log.clear()
        llm.reset_records()

        run_b1, q_b1 = await orchestrator.start_send_turn(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            visible_char_ids=THREE_RESIDENTS,
            content="@林汐 叫大家聊一轮",
        )
        t_b1 = asyncio.create_task(_collect_events(orchestrator.iter_run_events(run_b1, q_b1)))

        await asyncio.wait_for(hop1_started.wait(), timeout=2.0)
        phase["is_turn2"] = True
        events_b2 = await _collect_events(
            orchestrator.send_turn(
                channel="in_person",
                room_key="room:home_living",
                room_id="home_living",
                visible_char_ids=THREE_RESIDENTS,
                content="@林汐 插话新消息打断剩余跳数！",
            )
        )
        hop1_release.set()
        events_b1 = await asyncio.wait_for(t_b1, timeout=2.0)

        assert run_b1.cancel_event.is_set() is True
        assert any(e.get("type") == "superseded" for e in events_b1)
        assert CHAR_XINGYE not in [cid for tag, cid in stream_log if tag == "turn1"]
        assert any(e.get("type") == "character_done" and e["character_id"] == CHAR_LINXI for e in events_b2)
        msgs_b = await timeline.list_messages(room_key="room:home_living")
        assert any("TURN1B_A_PERSISTED" in m["content"] for m in msgs_b)
    finally:
        hop1_release.set()
        await _close_relay_env(env)


# ===========================================================================
# 8. `phone:group` Online / Asleep Member Injection in `PromptComposer`
# ===========================================================================


@pytest.mark.asyncio
async def test_phone_group_live_state_injects_online_and_asleep_members_and_preserves_static_prefix(
    tmp_path: Path,
) -> None:
    """`PromptComposer.build` in `phone:group` injects online & asleep peers into `<live_state>`
    while preserving room locations and keeping `static_prefix` byte-for-byte identical to `phone:dm`.
    """
    residents = [
        {
            "id": CHAR_LINXI,
            "name": "林汐",
            "aliases": ["小汐"],
            "short_bio": "插画师室友",
            "persona": "你是林汐，固定静态人设前缀_STATIC_GUARD。",
            "sort_order": 0,
            "room_id": "cafe_window",
            "sleep_state": "awake",
        },
        {
            "id": CHAR_BAITAO,
            "name": "白桃",
            "aliases": ["桃桃"],
            "short_bio": "元气室友",
            "persona": "你是白桃。",
            "sort_order": 1,
            "room_id": "bookstore_reading",
            "sleep_state": "awake",
        },
        {
            "id": CHAR_XINGYE,
            "name": "星野",
            "aliases": ["小野"],
            "short_bio": "安静室友",
            "persona": "你是星野。",
            "sort_order": 2,
            "room_id": "home_my_bedroom",
            "sleep_state": "asleep",
        },
    ]
    env = await _init_relay_env(tmp_path, residents=residents, user_room_id="home_living")
    try:
        composer: PromptComposer = env["composer"]

        composed_group = await composer.build(
            character_id=CHAR_LINXI,
            channel="phone",
            room_key="phone:group",
            group_members=THREE_RESIDENTS,
        )
        composed_dm = await composer.build(
            character_id=CHAR_LINXI,
            channel="phone",
            room_key=f"phone:dm:{CHAR_LINXI}",
        )

        # Extract <live_state> slot rendered text from manifest & full system prompt
        live_slot_group = next(s for s in composed_group.manifest["slots"] if s["slot_key"] == "live_state")
        live_text_group = str(live_slot_group["rendered_text"])

        assert "当前群聊成员：" in live_text_group
        assert "白桃（在线）" in live_text_group
        assert "星野（正在熟睡）" in live_text_group
        assert "熟睡中的同伴暂未看手机" in live_text_group
        # Existing room-location awareness ("不关透视") is preserved
        assert "林阳位于" in live_text_group
        assert "通过手机发消息联系" in live_text_group

        # Reverse check: 1v1 phone DM MUST NOT inject group member list (even if group_members mis-passed!)
        live_slot_dm = next(s for s in composed_dm.manifest["slots"] if s["slot_key"] == "live_state")
        assert "当前群聊成员：" not in str(live_slot_dm["rendered_text"])

        composed_dm_mispassed = await composer.build(
            character_id=CHAR_LINXI,
            channel="phone",
            room_key=f"phone:dm:{CHAR_LINXI}",
            group_members=THREE_RESIDENTS,
        )
        live_slot_dm_mis = next(
            s for s in composed_dm_mispassed.manifest["slots"] if s["slot_key"] == "live_state"
        )
        assert "当前群聊成员：" not in str(live_slot_dm_mis["rendered_text"])

        # Explicit non-None `group_members` (self-only or empty) MUST NOT fall back to full-DB query!
        for explicit_members in ([CHAR_LINXI], []):
            composed_self_only = await composer.build(
                character_id=CHAR_LINXI,
                channel="phone",
                room_key="phone:group",
                group_members=explicit_members,
            )
            live_slot_self = next(
                s for s in composed_self_only.manifest["slots"] if s["slot_key"] == "live_state"
            )
            live_text_self = str(live_slot_self["rendered_text"])
            assert "当前群聊成员：只有你和林阳。" in live_text_self
            assert "白桃" not in live_text_self
            assert "星野" not in live_text_self

        # KV-Cache safety: static_prefix is 100% byte-for-byte unchanged and live blocks stay flattened!
        static_group, live_blocks_group = split_system_like_aether_8320(composed_group.system_prompt)
        static_dm, _live_blocks_dm = split_system_like_aether_8320(composed_dm.system_prompt)
        assert static_group == static_dm
        assert "当前群聊成员：" not in static_group
        for blk in live_blocks_group:
            assert "\n\n" not in blk
            assert AETHER_LIVE_BLOCK_RE.match(blk)
    finally:
        await _close_relay_env(env)


# ===========================================================================
# 9. `PUT /api/system/config` Boundary Validation (Full FastAPI HTTP E2E)
# ===========================================================================


@pytest.mark.skipif(not _HAS_FASTAPI, reason="fastapi not installed in local environment")
@pytest.mark.asyncio
async def test_put_system_config_relay_boundary_validation(tmp_path: Path) -> None:
    """Real FastAPI GET/PUT /api/system/config validates air_max_bot_chain (0..4, no bool),
    air_allow_banter (bool), air_followup_mode ('judge'|'rule'), legacy fallback, and atomic rollback.
    """
    from app.api.auth import router as auth_router
    from app.api.system import PUBLIC_CONFIG_KEYS, router as system_router
    from app.auth.service import AuthService
    from app.runtime import AppContainer

    settings = Settings(data_dir=tmp_path / "data", admin_password=TEST_PASSWORD, cookie_secure=False)
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    await run_migrations(db)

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
        assert {"air_max_bot_chain", "air_allow_banter", "air_followup_mode"}.issubset(set(PUBLIC_CONFIG_KEYS))

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
            trust_env=False,
        ) as client:
            login_resp = await client.post(
                "/api/auth/login",
                json={"password": TEST_PASSWORD, "issue_token": True},
            )
            assert login_resp.status_code == 200
            headers = {"Authorization": f"Bearer {login_resp.json()['token']}"}

            # 1. Default values returned by GET /api/system/config
            cfg0 = (await client.get("/api/system/config", headers=headers)).json()
            assert cfg0["air_max_bot_chain"] == 2
            assert cfg0["air_allow_banter"] is True
            assert cfg0["air_followup_mode"] == "judge"

            # 2. air_max_bot_chain valid boundary: 0..4 all succeed
            for valid_chain in (0, 1, 2, 3, 4):
                r = await client.put("/api/system/config", headers=headers, json={"air_max_bot_chain": valid_chain})
                assert r.status_code == 200, f"Expected 200 for air_max_bot_chain={valid_chain}"
                assert r.json()["air_max_bot_chain"] == valid_chain

            # 3. air_max_bot_chain invalid: -1, 5, True, False, "2", 1.5, None -> 400 ERR_INVALID_CONFIG
            for bad_chain in (-1, 5, True, False, "2", 1.5, None):
                r = await client.put("/api/system/config", headers=headers, json={"air_max_bot_chain": bad_chain})
                assert r.status_code == 400, f"Expected 400 for air_max_bot_chain={bad_chain!r}"
                assert r.json()["error"]["code"] == "ERR_INVALID_CONFIG"
            assert await db.get_config("air_max_bot_chain") == 4

            # 4. air_allow_banter valid & invalid
            for valid_b in (False, True):
                r = await client.put("/api/system/config", headers=headers, json={"air_allow_banter": valid_b})
                assert r.status_code == 200
                assert r.json()["air_allow_banter"] is valid_b
            for bad_b in ("true", "false", 1, 0, None):
                r = await client.put("/api/system/config", headers=headers, json={"air_allow_banter": bad_b})
                assert r.status_code == 400, f"Expected 400 for air_allow_banter={bad_b!r}"
                assert r.json()["error"]["code"] == "ERR_INVALID_CONFIG"

            # 5. air_followup_mode valid ('judge'|'rule') & invalid
            for valid_mode in ("rule", "judge"):
                r = await client.put("/api/system/config", headers=headers, json={"air_followup_mode": valid_mode})
                assert r.status_code == 200
                assert r.json()["air_followup_mode"] == valid_mode
            for bad_mode in ("auto", "JUDGE", "rule ", "", 123, True, None):
                r = await client.put("/api/system/config", headers=headers, json={"air_followup_mode": bad_mode})
                assert r.status_code == 400, f"Expected 400 for air_followup_mode={bad_mode!r}"
                assert r.json()["error"]["code"] == "ERR_INVALID_CONFIG"

            # 6. Atomic rejection: mixing valid key + invalid key writes NEITHER
            await client.put("/api/system/config", headers=headers, json={"air_max_bot_chain": 2})
            r_atomic = await client.put(
                "/api/system/config",
                headers=headers,
                json={"air_max_bot_chain": 3, "air_followup_mode": "invalid_mode"},
            )
            assert r_atomic.status_code == 400
            assert await db.get_config("air_max_bot_chain") == 2

            # 7. Legacy DB missing-row fallback on GET /api/system/config
            await db.execute_write(
                "DELETE FROM system_config WHERE key IN ('air_max_bot_chain', 'air_allow_banter', 'air_followup_mode')"
            )
            cfg_fb = (await client.get("/api/system/config", headers=headers)).json()
            assert cfg_fb["air_max_bot_chain"] == 2
            assert cfg_fb["air_allow_banter"] is True
            assert cfg_fb["air_followup_mode"] == "judge"
    finally:
        await db.close()
