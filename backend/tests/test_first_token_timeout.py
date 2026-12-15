"""Regression tests for `first_token_timeout_s` (1A + 2A semantics & zero double-wait fallback).

Covers:
1. Default timeout resolution (`chat_main` -> 30s; non-`chat_main` -> disabled), explicit disable (`0`),
   invalid value fallback, and strict request-body hygiene across `openai_chat`, `openai_responses`,
   and `gemini_native` (never leaked into upstream JSON bodies).
2. Heartbeat & empty-frame immunity (`: keep-alive`, blank lines, `event: response.in_progress`,
   `delta: {}`, empty/whitespace deltas, `usage`-only frames MUST NOT disarm the first-token timer).
3. Phase 1 HTTP header hang enforcement + `disable_thinking` 400 bare retry deadline reset.
4. `1A` thought-token disarm across all 3 protocols (`reasoning_content`, English CoT with
   `filter_english_cot=True`, `response.reasoning_summary_text.delta`, Gemini `thought=True`).
5. Content-token disarm (both CJK immediate emit and short ASCII held in `_PseudoErrorPrefixBuffer`).
6. `2A` no-fallback retry-once policy on `ERR_UPSTREAM_FIRST_TOKEN_TIMEOUT`, immediate cancel
   during wait/backoff with 0 retries, and preserved 0-retry behavior for 502/429/`ReadTimeout`.
7. With fallback: both `httpx.ReadTimeout`/`ConnectTimeout` and `ERR_UPSTREAM_FIRST_TOKEN_TIMEOUT`
   skip primary retry (`primary=1, fallback=1`, `retries=0`), plus end-to-end `TurnOrchestrator.send_turn()`
   verification (draft rotation, SSE/WS `fallback_used=True`, dual trace linkage).
8. Cross-protocol fallback preserves `first_token_timeout_s` cleanly without leaking it into upstream bodies.
9. `PUT /api/model-routes` validation for `first_token_timeout_s` (`0`, `5~300`, `null` accepted;
   `-5`, `3`, `301`, `bool`, non-numeric, `NaN`/`inf` rejected with HTTP 400 `ERR_VALIDATION`).

All external LLM HTTP upstreams use explicit `[STUB: HTTP upstream]` `httpx.MockTransport` doubles.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from pathlib import Path
from typing import Any, AsyncIterator, Callable

import httpx
import pytest

try:
    from fastapi import FastAPI
    from fastapi.responses import JSONResponse

    _HAS_FASTAPI = True
except ImportError:  # pragma: no cover - allows non-fastapi local runs
    FastAPI = Any  # type: ignore[misc, assignment]
    JSONResponse = Any  # type: ignore[misc, assignment]
    _HAS_FASTAPI = False

_SKIP_WITHOUT_FASTAPI = pytest.mark.skipif(
    not _HAS_FASTAPI,
    reason="fastapi not installed in local environment",
)

from app.api.providers import _validate_and_normalize_route_params
from app.chat.air_coordinator import AirCoordinator
from app.chat.timeline_service import TimelineService
from app.chat.turn_orchestrator import TurnOrchestrator
from app.config import AppError, Settings
from app.db.crypto import SecretManager
from app.db.database import Database, utc_now_iso
from app.db.migrations import run_migrations
from app.llm.client import (
    DEFAULT_CHAT_MAIN_FIRST_TOKEN_TIMEOUT_S,
    LLMClient,
    _resolve_first_token_timeout_s,
)
from app.llm.wire_inspector import WireInspector
from app.prompt.composer import PromptComposer
from app.runtime import AppContainer
from app.world.rest_gate import RestGate

TEST_PASSWORD = "FirstTokenSuitePassword!2026"
CHAR_TEST_A = "char_test_alpha_01"


# ---------------------------------------------------------------------------
# Shared test doubles ([STUB: HTTP upstream]) & helpers
# ---------------------------------------------------------------------------


class _DelayedChunkStream(httpx.AsyncByteStream):
    """[STUB: HTTP upstream] Emits `(delay_s, chunk_bytes)` pairs sequentially."""

    def __init__(self, schedule: list[tuple[float, bytes]]) -> None:
        self._schedule = schedule

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for delay_s, payload in self._schedule:
            if delay_s > 0:
                await asyncio.sleep(delay_s)
            yield payload


class _InfiniteHeartbeatStream(httpx.AsyncByteStream):
    """[STUB: HTTP upstream] Sends heartbeats / empty frames forever until closed or cancelled."""

    def __init__(self, frames: list[bytes], *, interval_s: float = 0.03) -> None:
        self._frames = frames
        self._interval_s = interval_s
        self.frames_sent = 0

    async def __aiter__(self) -> AsyncIterator[bytes]:
        idx = 0
        while True:
            yield self._frames[idx % len(self._frames)]
            self.frames_sent += 1
            idx += 1
            await asyncio.sleep(self._interval_s)


class _RecordingWSHub:
    """In-memory WS hub capturing `(event_type, payload)` broadcasts with optional live hook."""

    def __init__(self, on_broadcast: Callable[[str, dict[str, Any]], None] | None = None) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []
        self._on_broadcast = on_broadcast

    async def broadcast(self, event_type: str, payload: dict[str, Any]) -> None:
        snap = dict(payload)
        self.events.append((event_type, snap))
        if self._on_broadcast is not None:
            self._on_broadcast(event_type, snap)


def _sse_data(payload: dict[str, Any]) -> bytes:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")


def _sse_openai_chat(content: str, *, thought: str | None = None) -> bytes:
    parts: list[bytes] = []
    if thought:
        parts.append(_sse_data({"choices": [{"delta": {"reasoning_content": thought}}]}))
    if content:
        parts.append(_sse_data({"choices": [{"delta": {"content": content}}]}))
    parts.append(
        _sse_data(
            {
                "choices": [{"delta": {}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 18, "completion_tokens": 9, "total_tokens": 27},
            }
        )
    )
    parts.append(b"data: [DONE]\n\n")
    return b"".join(parts)


async def _collect_events(stream: AsyncIterator[dict[str, Any]]) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    async for evt in stream:
        events.append(evt)
    return events


async def _setup_llm_env(
    tmp_path: Path,
    transport_handler: Callable[[httpx.Request], Any],
    *,
    subdir: str = "data",
    primary_retry_backoff_s: float = 0.0,
) -> tuple[Settings, Database, SecretManager, WireInspector, httpx.AsyncClient, LLMClient]:
    settings = Settings(data_dir=tmp_path / subdir, admin_password=TEST_PASSWORD)
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    await run_migrations(db)
    secrets = SecretManager(settings.secret_path)
    inspector = WireInspector(db, settings)
    http_client = httpx.AsyncClient(transport=httpx.MockTransport(transport_handler))
    llm_client = LLMClient(
        db=db,
        secrets=secrets,
        wire_inspector=inspector,
        settings=settings,
        http_client=http_client,
        primary_retry_backoff_s=primary_retry_backoff_s,
    )
    return settings, db, secrets, inspector, http_client, llm_client


async def _insert_provider(
    db: Database,
    secrets: SecretManager,
    *,
    provider_id: str,
    name: str,
    protocol: str = "openai_chat",
    base_url: str,
    api_key: str | None = "sk-test-first-token-0001",
    models: list[str] | None = None,
    enabled: bool = True,
    is_aether_tunnel: bool = False,
) -> None:
    now = utc_now_iso()
    enc = secrets.encrypt(api_key) if api_key else None
    await db.execute_write(
        """
        INSERT INTO providers
          (id, name, protocol, base_url, api_key_enc, is_aether_tunnel,
           extra_headers_json, models_json, enabled, created_at, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, '{}', ?, ?, ?, ?)
        """,
        (
            provider_id,
            name,
            protocol,
            base_url,
            enc,
            1 if is_aether_tunnel else 0,
            json.dumps(models or [], ensure_ascii=False),
            1 if enabled else 0,
            now,
            now,
        ),
    )


async def _configure_route(
    db: Database,
    *,
    purpose: str,
    provider_id: str | None = None,
    model_id: str | None = None,
    fallback_provider_id: str | None = None,
    fallback_model_id: str | None = None,
    params: dict[str, Any] | None = None,
) -> None:
    await db.execute_write(
        """
        UPDATE model_routes
        SET provider_id = ?,
            provider_key_id = NULL,
            model_id = ?,
            fallback_provider_id = ?,
            fallback_provider_key_id = NULL,
            fallback_model_id = ?,
            params_json = ?,
            updated_at = ?
        WHERE purpose = ?
        """,
        (
            provider_id,
            model_id,
            fallback_provider_id,
            fallback_model_id,
            json.dumps(params or {}, ensure_ascii=False),
            utc_now_iso(),
            purpose,
        ),
    )


async def _seed_orchestrator_env(
    tmp_path: Path,
    transport_handler: Callable[[httpx.Request], Any],
    *,
    subdir: str = "orch",
    primary_retry_backoff_s: float = 0.0,
    on_ws_broadcast: Callable[[str, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Spin up real SQLite + LLMClient + WireInspector + PromptComposer + TurnOrchestrator."""
    settings, db, secrets, inspector, http_client, llm_client = await _setup_llm_env(
        tmp_path,
        transport_handler,
        subdir=subdir,
        primary_retry_backoff_s=primary_retry_backoff_s,
    )
    await db.set_config("sleep_gate_enabled", True)
    await db.set_config("phone_debounce_enabled", False)
    await db.set_config("multi_char_reply_mode", "serial")
    await db.set_config("user_room_id", "home_living")
    await db.set_config("user_persona", {"name": "测试用户", "description": "测试场景中的普通访客"})
    await db.set_config("system_timezone", "Asia/Shanghai")

    now = utc_now_iso()
    async with db.write_transaction() as conn:
        await conn.execute(
            """
            INSERT INTO characters
              (id, name, aliases_json, short_bio, persona_text, sort_order, enabled, created_at, updated_at)
            VALUES (?, '测试角色甲', '["角色甲"]', '用于测试首字超时回退的虚拟角色', '<Role_Profile>你是测试角色甲。</Role_Profile>', 0, 1, ?, ?)
            """,
            (CHAR_TEST_A, now, now),
        )
        await conn.execute(
            """
            INSERT INTO character_states
              (character_id, room_id, activity_text, activity_basis, energy,
               mood_joy, mood_anger, mood_sorrow, mood_fear, mood_updated_at,
               sleep_state, busy_until, conditions_json, input_epoch, updated_at)
            VALUES (?, 'home_living', '在客厅看书', 'planned', 80,
                    6.0, 6.0, 6.0, 6.0, ?, 'awake', NULL, '[]', 1, ?)
            """,
            (CHAR_TEST_A, now, now),
        )

    ws_hub = _RecordingWSHub(on_broadcast=on_ws_broadcast)
    timeline = TimelineService(db, settings)
    composer = PromptComposer(db, settings, timeline)
    rest_gate = RestGate(db, settings)
    air = AirCoordinator(db=db, settings=settings, llm_client=llm_client, timeline_service=timeline)
    orchestrator = TurnOrchestrator(
        db=db,
        settings=settings,
        llm_client=llm_client,
        prompt_composer=composer,
        timeline_service=timeline,
        rest_gate=rest_gate,
        air_coordinator=air,
        ws_hub=ws_hub,
    )
    return {
        "settings": settings,
        "db": db,
        "secrets": secrets,
        "inspector": inspector,
        "http_client": http_client,
        "llm_client": llm_client,
        "ws_hub": ws_hub,
        "timeline": timeline,
        "orchestrator": orchestrator,
    }


async def _close_orchestrator_env(env: dict[str, Any]) -> None:
    await env["orchestrator"].flush_post_turn_tasks(timeout=3.0)
    await env["http_client"].aclose()
    await env["db"].close()


# ===========================================================================
# 1. Default Resolution & Request Body Hygiene Across All 3 Protocols
# ===========================================================================


def test_resolve_first_token_timeout_defaults_and_overrides() -> None:
    assert DEFAULT_CHAT_MAIN_FIRST_TOKEN_TIMEOUT_S == pytest.approx(30.0)

    # Default for chat_main vs non-chat_main routes
    assert _resolve_first_token_timeout_s("chat_main", {}) == pytest.approx(30.0)
    for bg_purpose in (
        "memory_summarizer",
        "schedule_planner",
        "schedule_revisor",
        "backstage",
        "utility_default",
        "air_judge_a",
        "air_judge_b",
    ):
        assert _resolve_first_token_timeout_s(bg_purpose, {}) is None

    # Explicit disable via <= 0
    assert _resolve_first_token_timeout_s("chat_main", {"first_token_timeout_s": 0}) is None
    assert _resolve_first_token_timeout_s("chat_main", {"first_token_timeout_s": 0.0}) is None
    assert _resolve_first_token_timeout_s("chat_main", {"first_token_timeout_s": -10}) is None

    # Explicit positive value works for both chat_main and non-chat_main
    assert _resolve_first_token_timeout_s("chat_main", {"first_token_timeout_s": 15}) == pytest.approx(15.0)
    assert _resolve_first_token_timeout_s("memory_summarizer", {"first_token_timeout_s": 25.5}) == pytest.approx(25.5)

    # None / empty / bool / invalid / non-finite fall back cleanly to route default
    for fallback_val in (None, "", "   ", True, False, "invalid", float("nan"), float("inf"), float("-inf")):
        assert _resolve_first_token_timeout_s("chat_main", {"first_token_timeout_s": fallback_val}) == pytest.approx(
            30.0
        )
        assert _resolve_first_token_timeout_s("schedule_revisor", {"first_token_timeout_s": fallback_val}) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol", ["openai_chat", "openai_responses", "gemini_native"])
async def test_first_token_timeout_never_leaks_into_upstream_request_body(
    tmp_path: Path,
    protocol: str,
) -> None:
    seen_bodies: list[dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        seen_bodies.append(json.loads(request.content.decode("utf-8")))
        if protocol == "openai_chat":
            body = _sse_openai_chat("收到啦")
        elif protocol == "openai_responses":
            body = b"".join(
                [
                    _sse_data({"type": "response.output_text.delta", "delta": "收到啦"}),
                    _sse_data({"type": "response.completed", "response": {"usage": {"total_tokens": 12}}}),
                ]
            )
        else:
            body = _sse_data(
                {
                    "candidates": [{"content": {"role": "model", "parts": [{"text": "收到啦"}]}}],
                    "usageMetadata": {"promptTokenCount": 8, "candidatesTokenCount": 4, "totalTokenCount": 12},
                }
            )
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=body)

    settings, db, secrets, inspector, http_client, llm_client = await _setup_llm_env(
        tmp_path,
        _handler,
        subdir=f"hygiene_{protocol}",
    )
    try:
        await _insert_provider(
            db,
            secrets,
            provider_id="prov_hygiene",
            name="协议卫生测试供应商",
            protocol=protocol,
            base_url="http://primary.local/v1",
            models=["model-v1"],
        )
        await _configure_route(
            db,
            purpose="chat_main",
            provider_id="prov_hygiene",
            model_id="model-v1",
            params={"temperature": 0.7, "first_token_timeout_s": 18},
        )
        res = await llm_client.complete(
            purpose="chat_main",
            system_prompt="你是测试助手",
            messages=[{"role": "user", "content": "测试参数过滤"}],
            manifest={"protocol": protocol},
        )
        assert res.content == "收到啦"
        assert len(seen_bodies) == 1
        assert "first_token_timeout_s" not in seen_bodies[0]
        assert "first_token_timeout_s" not in json.dumps(seen_bodies[0])

        trace = await inspector.get_trace(res.trace_id)
        assert trace is not None
        assert "first_token_timeout_s" not in trace["wire_request"]["body"]
        assert isinstance(trace["response_meta"].get("first_token_ms"), int)
    finally:
        await http_client.aclose()
        await db.close()


@pytest.mark.asyncio
async def test_first_token_timeout_zero_disables_enforcement_on_chat_main(tmp_path: Path) -> None:
    def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            stream=_DelayedChunkStream([(0.16, _sse_openai_chat("关闭首字超时后等待成功"))]),
        )

    settings, db, secrets, inspector, http_client, llm_client = await _setup_llm_env(tmp_path, _handler)
    try:
        await _insert_provider(
            db,
            secrets,
            provider_id="prov_main",
            name="主线路",
            base_url="http://primary.local/v1",
            models=["main-m1"],
        )
        await _configure_route(
            db,
            purpose="chat_main",
            provider_id="prov_main",
            model_id="main-m1",
            params={"first_token_timeout_s": 0},
        )
        res = await llm_client.complete(
            purpose="chat_main",
            system_prompt="测试",
            messages=[{"role": "user", "content": "你好"}],
            manifest={},
        )
        assert res.content == "关闭首字超时后等待成功"
    finally:
        await http_client.aclose()
        await db.close()


# ===========================================================================
# 2. Heartbeat & Empty-Frame Immunity
# ===========================================================================


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol", ["openai_chat", "openai_responses"])
async def test_heartbeats_and_empty_frames_do_not_disarm_first_token_timeout(
    tmp_path: Path,
    protocol: str,
) -> None:
    counts = {"primary": 0, "fallback": 0}
    active_streams: list[_InfiniteHeartbeatStream] = []

    if protocol == "openai_chat":
        heartbeat_frames = [
            b": keep-alive\n\n",
            b"\n",
            _sse_data({"choices": [{"delta": {}}]}),
            _sse_data({"choices": [{"delta": {"role": "assistant", "content": ""}}]}),
            _sse_data({"choices": [{"delta": {"content": "   "}}]}),
            _sse_data({"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 0}}),
        ]
    else:
        heartbeat_frames = [
            b": keep-alive\n\n",
            b"event: response.created\n" + _sse_data({"type": "response.created"}),
            b"event: response.in_progress\n" + _sse_data({"type": "response.in_progress"}),
            _sse_data({"type": "response.output_text.delta", "delta": ""}),
            _sse_data({"type": "response.reasoning_summary_text.delta", "delta": "  "}),
        ]

    def _handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "primary.local" in url:
            counts["primary"] += 1
            hb_stream = _InfiniteHeartbeatStream(heartbeat_frames, interval_s=0.03)
            active_streams.append(hb_stream)
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                stream=hb_stream,
            )
        if "backup.local" in url:
            counts["fallback"] += 1
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                content=_sse_openai_chat("心跳假活已被识破，备用模型秒切接管！"),
            )
        raise AssertionError(f"Unexpected URL: {url}")

    settings, db, secrets, inspector, http_client, llm_client = await _setup_llm_env(
        tmp_path,
        _handler,
        subdir=f"heartbeat_{protocol}",
        primary_retry_backoff_s=1.0,  # Large backoff proves timeout does NOT retry primary
    )
    try:
        await _insert_provider(
            db,
            secrets,
            provider_id="prov_main",
            name="主线路",
            protocol=protocol,
            base_url="http://primary.local/v1",
            models=["main-m1"],
        )
        await _insert_provider(
            db,
            secrets,
            provider_id="prov_fb",
            name="备线路",
            protocol="openai_chat",
            base_url="http://backup.local/v1",
            models=["fb-m1"],
        )
        await _configure_route(
            db,
            purpose="chat_main",
            provider_id="prov_main",
            model_id="main-m1",
            fallback_provider_id="prov_fb",
            fallback_model_id="fb-m1",
            params={"first_token_timeout_s": 0.12},
        )

        t0 = time.monotonic()
        res = await llm_client.complete(
            purpose="chat_main",
            system_prompt="你是测试角色",
            messages=[{"role": "user", "content": "心跳假活测试"}],
            manifest={"case": protocol},
        )
        elapsed = time.monotonic() - t0

        assert elapsed < 0.8
        assert counts == {"primary": 1, "fallback": 1}
        assert len(active_streams) == 1 and active_streams[0].frames_sent >= 2
        assert res.fallback_used is True
        assert res.model_id == "fb-m1"
        assert res.content == "心跳假活已被识破，备用模型秒切接管！"
        assert res.fallback_from_trace_id is not None

        primary_trace = await inspector.get_trace(res.fallback_from_trace_id)
        assert primary_trace is not None
        assert primary_trace["status"] == "error"
        assert primary_trace["response_meta"]["retries"] == 0
        assert primary_trace["response_meta"]["timeout_stage"] == "first_token"
        assert primary_trace["response_meta"]["first_token_timeout_s"] == pytest.approx(0.12)
        assert primary_trace["response_meta"]["fallback_triggered"] is True
    finally:
        await http_client.aclose()
        await db.close()


# ===========================================================================
# 3. Phase 1 Header Hang & disable_thinking 400 Bare Retry Deadline Reset
# ===========================================================================


@pytest.mark.asyncio
async def test_phase1_header_hang_triggers_first_token_timeout_and_immediate_fallback(
    tmp_path: Path,
) -> None:
    counts = {"primary": 0, "fallback": 0}

    async def _handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "primary.local" in url:
            counts["primary"] += 1
            await asyncio.sleep(5.0)  # Hang before returning HTTP headers
            return httpx.Response(200, content=_sse_openai_chat("不应返回"))
        if "backup.local" in url:
            counts["fallback"] += 1
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                content=_sse_openai_chat("响应头挂起已立即切换备用线路！"),
            )
        raise AssertionError(f"Unexpected URL: {url}")

    settings, db, secrets, inspector, http_client, llm_client = await _setup_llm_env(
        tmp_path,
        _handler,
        primary_retry_backoff_s=1.0,
    )
    try:
        await _insert_provider(db, secrets, provider_id="prov_main", name="主线路", base_url="http://primary.local/v1")
        await _insert_provider(db, secrets, provider_id="prov_fb", name="备线路", base_url="http://backup.local/v1")
        await _configure_route(
            db,
            purpose="chat_main",
            provider_id="prov_main",
            model_id="main-m1",
            fallback_provider_id="prov_fb",
            fallback_model_id="fb-m1",
            params={"first_token_timeout_s": 0.12},
        )

        t0 = time.monotonic()
        res = await llm_client.complete(
            purpose="chat_main",
            system_prompt="你是测试角色",
            messages=[{"role": "user", "content": "阶段一挂起测试"}],
            manifest={},
        )
        elapsed = time.monotonic() - t0

        assert elapsed < 0.8
        assert counts == {"primary": 1, "fallback": 1}
        assert res.fallback_used is True
        assert res.content == "响应头挂起已立即切换备用线路！"
        assert res.fallback_from_trace_id is not None

        primary_trace = await inspector.get_trace(res.fallback_from_trace_id)
        assert primary_trace is not None
        assert primary_trace["response_meta"]["retries"] == 0
        assert primary_trace["response_meta"]["timeout_stage"] == "first_token"
    finally:
        await http_client.aclose()
        await db.close()


@pytest.mark.asyncio
async def test_disable_thinking_400_retry_resets_first_token_deadline(tmp_path: Path) -> None:
    attempt_num = 0

    async def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempt_num
        attempt_num += 1
        if attempt_num == 1:
            # Consume 0.09s (> half of 0.14s budget) before returning 400 for reasoning_effort
            await asyncio.sleep(0.09)
            return httpx.Response(400, json={"error": {"message": "unsupported parameter: reasoning_effort"}})
        # Second (bare) attempt takes 0.09s -> total 0.18s > 0.14s, MUST succeed because deadline reset!
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            stream=_DelayedChunkStream([(0.09, _sse_openai_chat("裸请求重试重置超时窗口成功"))]),
        )

    settings, db, secrets, inspector, http_client, llm_client = await _setup_llm_env(tmp_path, _handler)
    try:
        await _insert_provider(db, secrets, provider_id="prov_main", name="主线路", base_url="http://primary.local/v1")
        await _configure_route(
            db,
            purpose="chat_main",
            provider_id="prov_main",
            model_id="main-m1",
            params={"first_token_timeout_s": 0.14},
        )
        res = await llm_client.complete(
            purpose="chat_main",
            system_prompt="测试",
            messages=[{"role": "user", "content": "测试重试窗口重置"}],
            manifest={},
            disable_thinking=True,
        )
        assert attempt_num == 2
        assert res.content == "裸请求重试重置超时窗口成功"
        trace = await inspector.get_trace(res.trace_id)
        assert trace is not None
        assert trace["response_meta"].get("thinking_param_fallback") is True
        assert isinstance(trace["response_meta"].get("first_token_ms"), int)
    finally:
        await http_client.aclose()
        await db.close()


# ===========================================================================
# 4. `1A` Thought Token Disarms Timer Across All Protocols (+ English CoT)
# ===========================================================================


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    [
        "openai_chat_thought",
        "openai_chat_english_cot_filtered",
        "openai_responses_thought",
        "gemini_native_thought",
    ],
)
async def test_thought_token_disarms_first_token_timer_all_protocols(
    tmp_path: Path,
    case: str,
) -> None:
    counts = {"primary": 0, "fallback": 0}
    protocol = (
        "openai_responses"
        if case == "openai_responses_thought"
        else ("gemini_native" if case == "gemini_native_thought" else "openai_chat")
    )
    is_tunnel = case == "openai_chat_english_cot_filtered"

    def _handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "primary.local" in url:
            counts["primary"] += 1
            if case == "openai_chat_thought":
                schedule = [
                    (0.04, _sse_data({"choices": [{"delta": {"reasoning_content": "先认真想一下这个问题……"}}]})),
                    (0.20, _sse_openai_chat("想明白了，这是完整回答。")),
                ]
            elif case == "openai_chat_english_cot_filtered":
                schedule = [
                    (
                        0.04,
                        _sse_data(
                            {
                                "choices": [
                                    {
                                        "delta": {
                                            "reasoning_content": "Thinking Process: Let me analyze the user's request carefully."
                                        }
                                    }
                                ]
                            }
                        ),
                    ),
                    (0.20, _sse_openai_chat("英文推理后输出的正式回复。")),
                ]
            elif case == "openai_responses_thought":
                schedule = [
                    (0.04, _sse_data({"type": "response.reasoning_summary_text.delta", "delta": "正在规划思路……"})),
                    (
                        0.20,
                        b"".join(
                            [
                                _sse_data({"type": "response.output_text.delta", "delta": "Responses 思考完成后的回答。"}),
                                _sse_data({"type": "response.completed", "response": {"usage": {"total_tokens": 20}}}),
                            ]
                        ),
                    ),
                ]
            else:
                schedule = [
                    (
                        0.04,
                        _sse_data(
                            {"candidates": [{"content": {"role": "model", "parts": [{"text": "仔细推敲中……", "thought": True}]}}]}
                        ),
                    ),
                    (
                        0.20,
                        _sse_data(
                            {
                                "candidates": [{"content": {"role": "model", "parts": [{"text": "Gemini 思考完成后的回答。"}]}}],
                                "usageMetadata": {"promptTokenCount": 12, "candidatesTokenCount": 8, "totalTokenCount": 20},
                            }
                        ),
                    ),
                ]
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                stream=_DelayedChunkStream(schedule),
            )
        counts["fallback"] += 1
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=_sse_openai_chat("绝不应触发回退"),
        )

    settings, db, secrets, inspector, http_client, llm_client = await _setup_llm_env(
        tmp_path,
        _handler,
        subdir=f"thought_disarm_{case}",
    )
    try:
        await _insert_provider(
            db,
            secrets,
            provider_id="prov_main",
            name="主线路",
            protocol=protocol,
            base_url="http://primary.local/v1",
            is_aether_tunnel=is_tunnel,
        )
        await _insert_provider(
            db,
            secrets,
            provider_id="prov_fb",
            name="备线路",
            protocol="openai_chat",
            base_url="http://backup.local/v1",
        )
        await _configure_route(
            db,
            purpose="chat_main",
            provider_id="prov_main",
            model_id="main-m1",
            fallback_provider_id="prov_fb",
            fallback_model_id="fb-m1",
            params={"first_token_timeout_s": 0.12},
        )

        res = await llm_client.complete(
            purpose="chat_main",
            system_prompt="你是测试角色",
            messages=[{"role": "user", "content": "思考阶段不该超时"}],
            manifest={"case": case},
        )
        assert counts == {"primary": 1, "fallback": 0}
        assert res.fallback_used is False
        assert res.content != ""
        assert res.model_id == "main-m1"

        trace = await inspector.get_trace(res.trace_id)
        assert trace is not None and trace["status"] == "ok"
        first_token_ms = trace["response_meta"].get("first_token_ms")
        assert isinstance(first_token_ms, int)
        assert 0 <= first_token_ms < trace["response_meta"]["latency_ms"]
    finally:
        await http_client.aclose()
        await db.close()


# ===========================================================================
# 5. Content Token Disarms Timer (CJK & Short ASCII Micro-Buffered)
# ===========================================================================


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("first_delta", "second_delta", "expected"),
    [
        ("你好，", "这是停顿后的后半句。", "你好，这是停顿后的后半句。"),
        ("Hi", ", this arrived after a slow pause.", "Hi, this arrived after a slow pause."),
    ],
)
async def test_content_token_disarms_first_token_timer(
    tmp_path: Path,
    first_delta: str,
    second_delta: str,
    expected: str,
) -> None:
    counts = {"primary": 0, "fallback": 0}

    def _handler(request: httpx.Request) -> httpx.Response:
        if "primary.local" in str(request.url):
            counts["primary"] += 1
            schedule = [
                (0.04, _sse_data({"choices": [{"delta": {"content": first_delta}}]})),
                (0.20, _sse_data({"choices": [{"delta": {"content": second_delta}}]})),
                (0.0, b"data: [DONE]\n\n"),
            ]
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                stream=_DelayedChunkStream(schedule),
            )
        counts["fallback"] += 1
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=_sse_openai_chat("绝不应触发回退"),
        )

    settings, db, secrets, inspector, http_client, llm_client = await _setup_llm_env(
        tmp_path,
        _handler,
        subdir=f"content_disarm_{len(first_delta)}",
    )
    try:
        await _insert_provider(db, secrets, provider_id="prov_main", name="主线路", base_url="http://primary.local/v1")
        await _insert_provider(db, secrets, provider_id="prov_fb", name="备线路", base_url="http://backup.local/v1")
        await _configure_route(
            db,
            purpose="chat_main",
            provider_id="prov_main",
            model_id="main-m1",
            fallback_provider_id="prov_fb",
            fallback_model_id="fb-m1",
            params={"first_token_timeout_s": 0.12},
        )

        res = await llm_client.complete(
            purpose="chat_main",
            system_prompt="你是测试角色",
            messages=[{"role": "user", "content": "首字发出后慢流"}],
            manifest={},
        )
        assert counts == {"primary": 1, "fallback": 0}
        assert res.fallback_used is False
        assert res.content == expected

        trace = await inspector.get_trace(res.trace_id)
        assert trace is not None and trace["status"] == "ok"
        assert isinstance(trace["response_meta"].get("first_token_ms"), int)
        assert trace["response_meta"]["first_token_ms"] < trace["response_meta"]["latency_ms"]
    finally:
        await http_client.aclose()
        await db.close()


# ===========================================================================
# 6. `2A` No-Fallback Retry Once, Final Failure, Cancel, & 0-Retry Contrast
# ===========================================================================


@pytest.mark.asyncio
async def test_no_fallback_2a_retry_once_success_and_double_failure(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    mode = {"kind": "fail_once"}
    counts = {"primary": 0}

    async def _handler(request: httpx.Request) -> httpx.Response:
        counts["primary"] += 1
        if mode["kind"] == "fail_once":
            if counts["primary"] == 1:
                await asyncio.sleep(5.0)
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                content=_sse_openai_chat("无回退时重试一次成功！"),
            )
        if mode["kind"] == "fail_always":
            await asyncio.sleep(5.0)
            return httpx.Response(200, content=_sse_openai_chat("不应返回"))
        if mode["kind"] == "502":
            return httpx.Response(502, text="Bad Gateway")
        raise httpx.ReadTimeout("simulated httpx read timeout", request=request)

    settings, db, secrets, inspector, http_client, llm_client = await _setup_llm_env(
        tmp_path,
        _handler,
        primary_retry_backoff_s=0.02,
    )
    try:
        await _insert_provider(db, secrets, provider_id="prov_main", name="单线路", base_url="http://primary.local/v1")
        await _configure_route(
            db,
            purpose="chat_main",
            provider_id="prov_main",
            model_id="main-m1",
            params={"first_token_timeout_s": 0.12},
        )

        # A. Attempt 1 times out, attempt 2 succeeds -> primary=2, retries=1
        with caplog.at_level(logging.WARNING, logger="app.llm.client"):
            res = await llm_client.complete(
                purpose="chat_main",
                system_prompt="测试",
                messages=[{"role": "user", "content": "单线路重试一次成功"}],
                manifest={},
            )
        assert counts["primary"] == 2
        assert res.content == "无回退时重试一次成功！"
        assert any("first-token timeout without fallback" in rec.getMessage() for rec in caplog.records)
        ok_trace = await inspector.get_trace(res.trace_id)
        assert ok_trace is not None and ok_trace["status"] == "ok"
        assert ok_trace["response_meta"]["retries"] == 1
        assert isinstance(ok_trace["response_meta"].get("first_token_ms"), int)

        # B. Both attempts time out -> ERR_UPSTREAM_FIRST_TOKEN_TIMEOUT (504), primary=2, trace retries=1
        mode["kind"] = "fail_always"
        counts["primary"] = 0
        with pytest.raises(AppError) as err_ft:
            await llm_client.complete(
                purpose="chat_main",
                system_prompt="测试",
                messages=[{"role": "user", "content": "单线路两次都超时"}],
                manifest={},
            )
        assert counts["primary"] == 2
        assert err_ft.value.code == "ERR_UPSTREAM_FIRST_TOKEN_TIMEOUT"
        assert err_ft.value.status_code == 504
        assert err_ft.value.detail["timeout_stage"] == "first_token"
        assert err_ft.value.detail["error_type"] == "FirstTokenTimeout"
        assert err_ft.value.detail["first_token_timeout_s"] == pytest.approx(0.12)
        ft_trace = await inspector.get_trace(err_ft.value.detail["trace_id"])
        assert ft_trace is not None
        assert ft_trace["status"] == "error"
        assert ft_trace["response_meta"]["retries"] == 1
        assert ft_trace["response_meta"]["timeout_stage"] == "first_token"
        assert ft_trace["response_meta"]["first_token_timeout_s"] == pytest.approx(0.12)

        # C. Contrast: without fallback, HTTP 502 and httpx.ReadTimeout still do 0 retries (primary=1)
        for non_ft_kind, expected_code in (("502", "ERR_UPSTREAM_HTTP"), ("read_timeout", "ERR_UPSTREAM_NETWORK")):
            mode["kind"] = non_ft_kind
            counts["primary"] = 0
            with pytest.raises(AppError) as err_other:
                await llm_client.complete(
                    purpose="chat_main",
                    system_prompt="测试",
                    messages=[{"role": "user", "content": f"无回退对照 {non_ft_kind}"}],
                    manifest={},
                )
            assert err_other.value.code == expected_code
            assert counts["primary"] == 1
    finally:
        await http_client.aclose()
        await db.close()


@pytest.mark.asyncio
async def test_no_fallback_2a_cancel_during_wait_and_backoff_does_zero_retries(tmp_path: Path) -> None:
    counts = {"primary": 0}
    mode = {"kind": "hang_forever"}

    async def _handler(request: httpx.Request) -> httpx.Response:
        counts["primary"] += 1
        if mode["kind"] == "hang_forever":
            await asyncio.sleep(5.0)
        else:
            await asyncio.sleep(5.0)
        return httpx.Response(200, content=_sse_openai_chat("不应返回"))

    settings, db, secrets, inspector, http_client, llm_client = await _setup_llm_env(
        tmp_path,
        _handler,
        primary_retry_backoff_s=5.0,
    )
    try:
        await _insert_provider(db, secrets, provider_id="prov_main", name="单线路", base_url="http://primary.local/v1")

        # Case A: cancel_event fires while waiting for first token (before timeout expires) -> immediate abort, 0 retries
        await _configure_route(
            db,
            purpose="chat_main",
            provider_id="prov_main",
            model_id="main-m1",
            params={"first_token_timeout_s": 5.0},
        )
        wait_cancel = asyncio.Event()

        async def _cancel_wait_soon() -> None:
            await asyncio.sleep(0.05)
            wait_cancel.set()

        t_wait = asyncio.create_task(_cancel_wait_soon())
        t0 = time.monotonic()
        try:
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(
                    llm_client.complete(
                        purpose="chat_main",
                        system_prompt="测试",
                        messages=[{"role": "user", "content": "等待期间取消"}],
                        manifest={},
                        cancel_event=wait_cancel,
                    ),
                    timeout=1.5,
                )
        finally:
            await t_wait
        assert time.monotonic() - t0 < 0.8
        assert counts["primary"] == 1
        cur_task = asyncio.current_task()
        assert cur_task is not None and cur_task.cancelling() == 0
        latest_trace = await inspector.get_latest_chat_trace()
        assert latest_trace is not None and latest_trace["status"] == "aborted"

        # Case B: cancel_event fires during 2A retry backoff -> immediate abort, 0 retries
        counts["primary"] = 0
        await _configure_route(
            db,
            purpose="chat_main",
            provider_id="prov_main",
            model_id="main-m1",
            params={"first_token_timeout_s": 0.10},
        )
        backoff_cancel = asyncio.Event()

        async def _cancel_backoff_soon() -> None:
            await asyncio.sleep(0.16)
            backoff_cancel.set()

        t_backoff = asyncio.create_task(_cancel_backoff_soon())
        t1 = time.monotonic()
        try:
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(
                    llm_client.complete(
                        purpose="chat_main",
                        system_prompt="测试",
                        messages=[{"role": "user", "content": "退避期间取消"}],
                        manifest={},
                        cancel_event=backoff_cancel,
                    ),
                    timeout=1.5,
                )
        finally:
            await t_backoff
        assert time.monotonic() - t1 < 0.8
        assert counts["primary"] == 1
        latest_trace_2 = await inspector.get_latest_chat_trace()
        assert latest_trace_2 is not None and latest_trace_2["status"] == "aborted"
    finally:
        await http_client.aclose()
        await db.close()


# ===========================================================================
# 7. With Fallback: ReadTimeout / FirstTokenTimeout Skip Retry + E2E Orchestrator
# ===========================================================================


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout_kind", ["read_timeout", "connect_timeout"])
async def test_httpx_timeouts_with_fallback_switch_immediately_without_retry(
    tmp_path: Path,
    timeout_kind: str,
) -> None:
    counts = {"primary": 0, "fallback": 0}

    def _handler(request: httpx.Request) -> httpx.Response:
        if "primary.local" in str(request.url):
            counts["primary"] += 1
            if timeout_kind == "read_timeout":
                raise httpx.ReadTimeout("primary read timeout", request=request)
            raise httpx.ConnectTimeout("primary connect timeout", request=request)
        counts["fallback"] += 1
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=_sse_openai_chat("超时直切备用，拒绝双倍等待！"),
        )

    settings, db, secrets, inspector, http_client, llm_client = await _setup_llm_env(
        tmp_path,
        _handler,
        subdir=f"httpx_{timeout_kind}",
        primary_retry_backoff_s=1.0,
    )
    try:
        await _insert_provider(db, secrets, provider_id="prov_main", name="主线路", base_url="http://primary.local/v1")
        await _insert_provider(db, secrets, provider_id="prov_fb", name="备线路", base_url="http://backup.local/v1")
        await _configure_route(
            db,
            purpose="chat_main",
            provider_id="prov_main",
            model_id="main-m1",
            fallback_provider_id="prov_fb",
            fallback_model_id="fb-m1",
        )

        t0 = time.monotonic()
        res = await llm_client.complete(
            purpose="chat_main",
            system_prompt="测试",
            messages=[{"role": "user", "content": "超时直切验证"}],
            manifest={},
        )
        assert time.monotonic() - t0 < 0.5
        assert counts == {"primary": 1, "fallback": 1}
        assert res.fallback_used is True
        assert res.content == "超时直切备用，拒绝双倍等待！"
        assert res.fallback_from_trace_id is not None

        primary_trace = await inspector.get_trace(res.fallback_from_trace_id)
        assert primary_trace is not None
        assert primary_trace["response_meta"]["retries"] == 0
        assert primary_trace["response_meta"]["fallback_triggered"] is True
    finally:
        await http_client.aclose()
        await db.close()


@pytest.mark.asyncio
async def test_first_token_timeout_end_to_end_turn_orchestrator_draft_rotation(tmp_path: Path) -> None:
    counts = {"primary": 0, "fallback": 0}
    final_fallback_text = "主线路首字超时后，备用模型已经平滑接棒回复啦。"

    def _handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "primary.local" in url:
            counts["primary"] += 1
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                stream=_InfiniteHeartbeatStream(
                    [b": keep-alive\n\n", _sse_data({"choices": [{"delta": {}}]})],
                    interval_s=0.03,
                ),
            )
        if "backup.local" in url:
            counts["fallback"] += 1
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                content=_sse_openai_chat(final_fallback_text, thought="切换到备用线路继续回应。"),
            )
        raise AssertionError(f"Unexpected URL: {url}")

    active_snapshots_on_rotate: list[dict[str, Any]] = []
    replaced_draft_statuses: list[tuple[str, str]] = []
    env_holder: dict[str, Any] = {}

    def _on_ws_broadcast(event_type: str, payload: dict[str, Any]) -> None:
        if event_type == "chat.character_start" and payload.get("replaced_draft_id"):
            orch = env_holder.get("orchestrator")
            if orch is not None:
                active_snapshots_on_rotate.append(orch.get_active_generation("room:home_living"))
                old_id = str(payload["replaced_draft_id"])
                runs = orch._room_runs.get("room:home_living") or []
                if runs and old_id in runs[-1].drafts:
                    replaced_draft_statuses.append((old_id, str(runs[-1].drafts[old_id].status)))

    env = await _seed_orchestrator_env(
        tmp_path,
        _handler,
        subdir="e2e_ft_orch",
        primary_retry_backoff_s=1.0,
        on_ws_broadcast=_on_ws_broadcast,
    )
    env_holder.update(env)
    try:
        db: Database = env["db"]
        secrets: SecretManager = env["secrets"]
        inspector: WireInspector = env["inspector"]
        orchestrator: TurnOrchestrator = env["orchestrator"]
        ws_hub: _RecordingWSHub = env["ws_hub"]

        await _insert_provider(db, secrets, provider_id="prov_main", name="主对话线路", base_url="http://primary.local/v1")
        await _insert_provider(db, secrets, provider_id="prov_fb", name="备用对话线路", base_url="http://backup.local/v1")
        await _configure_route(
            db,
            purpose="chat_main",
            provider_id="prov_main",
            model_id="primary-chat-v1",
            fallback_provider_id="prov_fb",
            fallback_model_id="fallback-chat-v2",
            params={"first_token_timeout_s": 0.12},
        )

        events = await _collect_events(
            orchestrator.send_turn(
                channel="in_person",
                room_key="room:home_living",
                room_id="home_living",
                visible_char_ids=[CHAR_TEST_A],
                content="你好，今天过得怎么样？",
            )
        )

        # Strictly 0 primary retries before fallback
        assert counts == {"primary": 1, "fallback": 1}

        starts = [e for e in events if e.get("type") == "character_start"]
        dones = [e for e in events if e.get("type") == "character_done"]
        assert len(dones) == 1
        assert len(starts) == 2

        fb_start = starts[1]
        assert fb_start.get("fallback_used") is True
        assert fb_start.get("replaced_draft_id") == starts[0]["draft_id"]
        assert fb_start["draft_id"] != starts[0]["draft_id"]
        assert fb_start["fallback_from_model"] == "primary-chat-v1"
        assert fb_start["fallback_to_model"] == "fallback-chat-v2"

        # WS mirrored fallback_used & rotation cleanly, and old draft was marked stopped
        ws_fb_starts = [
            payload
            for ev_type, payload in ws_hub.events
            if ev_type == "chat.character_start" and payload.get("fallback_used") is True
        ]
        assert len(ws_fb_starts) == 1
        assert len(active_snapshots_on_rotate) == 1
        assert len(active_snapshots_on_rotate[0]["drafts"]) == 1
        assert replaced_draft_statuses == [(starts[0]["draft_id"], "stopped")]

        # Persisted timeline message & dual traces
        done_msg = dones[0]["message"]
        assert done_msg["content"] == final_fallback_text
        fb_trace_id = done_msg["trace_id"]
        assert fb_trace_id is not None
        fb_trace = await inspector.get_trace(fb_trace_id)
        assert fb_trace is not None and fb_trace["status"] == "ok"
        assert fb_trace["response_meta"]["fallback_used"] is True
        primary_trace_id = fb_trace["response_meta"]["fallback_from_trace_id"]
        primary_trace = await inspector.get_trace(primary_trace_id)
        assert primary_trace is not None and primary_trace["status"] == "error"
        assert primary_trace["response_meta"]["retries"] == 0
        assert primary_trace["response_meta"]["timeout_stage"] == "first_token"
        assert primary_trace["response_meta"]["fallback_triggered"] is True
    finally:
        await _close_orchestrator_env(env)


# ===========================================================================
# 8. Cross-Protocol Fallback Preserves `first_token_timeout_s` Without Leakage
# ===========================================================================


@pytest.mark.asyncio
async def test_cross_protocol_fallback_preserves_first_token_timeout_without_leaking(
    tmp_path: Path,
) -> None:
    captured_requests: list[tuple[str, dict[str, Any]]] = []
    mode = {"fallback_hangs": False}

    async def _handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        body = json.loads(request.content.decode("utf-8"))
        captured_requests.append((url, body))
        if "gemini.local" in url:
            await asyncio.sleep(5.0)
            return httpx.Response(200, content=b"")
        if "openai.local" in url:
            if mode["fallback_hangs"]:
                await asyncio.sleep(5.0)
                return httpx.Response(200, content=b"")
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                content=_sse_openai_chat("跨协议回退成功且无参数泄漏！"),
            )
        raise AssertionError(f"Unexpected URL: {url}")

    settings, db, secrets, inspector, http_client, llm_client = await _setup_llm_env(tmp_path, _handler)
    try:
        await _insert_provider(
            db,
            secrets,
            provider_id="prov_gem",
            name="Gemini 主线路",
            protocol="gemini_native",
            base_url="http://gemini.local/v1beta",
            models=["gemini-2.5-pro"],
        )
        await _insert_provider(
            db,
            secrets,
            provider_id="prov_oai",
            name="OpenAI 备用线路",
            protocol="openai_chat",
            base_url="http://openai.local/v1",
            models=["gpt-fallback"],
        )
        await _configure_route(
            db,
            purpose="chat_main",
            provider_id="prov_gem",
            model_id="gemini-2.5-pro",
            fallback_provider_id="prov_oai",
            fallback_model_id="gpt-fallback",
            params={"temperature": 0.65, "topK": 40, "first_token_timeout_s": 0.12},
        )

        # Case A: Primary hangs -> switches to OpenAI fallback; neither body leaks first_token_timeout_s; topK stripped
        res = await llm_client.complete(
            purpose="chat_main",
            system_prompt="测试跨协议",
            messages=[{"role": "user", "content": "跨协议首字超时"}],
            manifest={},
        )
        assert res.fallback_used is True
        assert res.content == "跨协议回退成功且无参数泄漏！"
        assert len(captured_requests) == 2
        gem_url, gem_body = captured_requests[0]
        oai_url, oai_body = captured_requests[1]
        assert "gemini.local" in gem_url and "openai.local" in oai_url
        assert "first_token_timeout_s" not in gem_body
        assert "first_token_timeout_s" not in oai_body
        assert oai_body.get("temperature") == pytest.approx(0.65)
        assert "topK" not in oai_body

        # Case B: Fallback ALSO hangs -> proves first_token_timeout_s=0.12 was preserved across protocols!
        mode["fallback_hangs"] = True
        captured_requests.clear()
        t0 = time.monotonic()
        with pytest.raises(AppError) as err_both:
            await llm_client.complete(
                purpose="chat_main",
                system_prompt="测试双端超时",
                messages=[{"role": "user", "content": "验证备用端同样受控"}],
                manifest={},
            )
        elapsed = time.monotonic() - t0
        assert elapsed < 0.8
        assert len(captured_requests) == 2
        assert err_both.value.code == "ERR_UPSTREAM_FIRST_TOKEN_TIMEOUT"
        assert err_both.value.status_code == 504
        assert err_both.value.detail["fallback_used"] is True
        assert err_both.value.detail["primary_error_code"] == "ERR_UPSTREAM_FIRST_TOKEN_TIMEOUT"
        assert err_both.value.detail["first_token_timeout_s"] == pytest.approx(0.12)
    finally:
        await http_client.aclose()
        await db.close()


# ===========================================================================
# 9. `PUT /api/model-routes` API Validation
# ===========================================================================


def test_route_params_validator_rejects_non_finite_floats() -> None:
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(AppError) as exc_info:
            _validate_and_normalize_route_params("chat_main", {"first_token_timeout_s": bad})
        assert exc_info.value.code == "ERR_VALIDATION"
        assert exc_info.value.status_code == 400
        assert exc_info.value.message == "首字生成超时需为 0（关闭）或 5~300 秒之间的数字"


@_SKIP_WITHOUT_FASTAPI
@pytest.mark.asyncio
async def test_put_model_routes_first_token_timeout_validation(tmp_path: Path) -> None:
    from app.api.providers import router as providers_router
    from app.auth.deps import get_container, require_auth

    settings = Settings(data_dir=tmp_path / "api_ft", admin_password=TEST_PASSWORD)
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    await run_migrations(db)
    secrets = SecretManager(settings.secret_path)

    container = AppContainer(settings=settings, db=db, secrets=secrets)
    app = FastAPI()

    @app.exception_handler(AppError)
    async def _handle_app_error(_req: Any, exc: AppError) -> Any:
        return JSONResponse(status_code=exc.status_code, content=exc.to_dict())

    app.include_router(providers_router)
    app.dependency_overrides[get_container] = lambda: container
    app.dependency_overrides[require_auth] = lambda: {"authenticated": True}

    try:
        await _insert_provider(
            db,
            secrets,
            provider_id="prov_main",
            name="主供应商",
            base_url="http://primary.local/v1",
            models=["main-pro"],
        )

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as api:
            # Valid values: 0, 5, 30, 300, 12.5, null
            for valid_val, expected_stored in (
                (0, 0),
                (5, 5),
                (30, 30),
                (300, 300),
                (12.5, 12.5),
                (None, None),
            ):
                resp = await api.put(
                    "/api/model-routes",
                    json={
                        "purpose": "chat_main",
                        "provider_id": "prov_main",
                        "model_id": "main-pro",
                        "params": {"temperature": 0.7, "first_token_timeout_s": valid_val},
                    },
                )
                assert resp.status_code == 200, f"Expected 200 for {valid_val!r}, got {resp.text}"
                cm = {r["purpose"]: r for r in resp.json()["routes"]}["chat_main"]
                assert cm["params"]["first_token_timeout_s"] == expected_stored

            # Invalid values: -5, 3, 4.9, 301, True, False, "abc", ""
            for invalid_val in (-5, 3, 4.9, 301, True, False, "abc", ""):
                resp = await api.put(
                    "/api/model-routes",
                    json={
                        "purpose": "chat_main",
                        "provider_id": "prov_main",
                        "model_id": "main-pro",
                        "params": {"first_token_timeout_s": invalid_val},
                    },
                )
                assert resp.status_code == 400, f"Expected 400 for {invalid_val!r}, got {resp.status_code}"
                err_body = resp.json()["error"]
                assert err_body["code"] == "ERR_VALIDATION"
                assert err_body["message"] == "首字生成超时需为 0（关闭）或 5~300 秒之间的数字"
    finally:
        await db.close()
