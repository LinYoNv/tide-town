"""Regression tests for Requirement 1B: Model Allocation Fallback & Full-Stage Stream Rotation.

Covers:
1. DB migration SCHEMA v7 -> v8 idempotency, 12-row preservation, fresh vs upgraded
   `PRAGMA table_info(model_routes)` parity, and FK `ON DELETE SET NULL` on fallback columns.
2. FastAPI `GET/PUT /api/model-routes` and `DELETE /api/providers/...` contracts
   (backward-compatible omission via `model_fields_set`, explicit clear, `embedding`/`rerank`
   400 guard, half-configured 400 guard, cross-provider key mismatch 400 guard, and cascade
   cleanup without orphaned `fallback_model_id`). Guarded with `@_SKIP_WITHOUT_FASTAPI`.
3. Retry -> fallback strategy in `LLMClient`:
   - Zero-regression 0-retry behavior when no fallback is configured (5xx / 429 / timeout).
   - Transient primary failures (HTTP 502, ConnectError, HTTP 200 pseudo-success) retry once
     on primary then switch to fallback (`primary=2, fallback=1, total=3`), and short-circuit
     if the primary retry succeeds (`primary=2, fallback=0`).
   - Bare HTTP 429, 401, and 403 strictly perform 0 primary retries and switch immediately
     to fallback (`primary=1, fallback=1, total=2`).
   - `utility_default` fallback inheritance for utility subtasks (`backstage`, `schedule_revisor`),
     explicit per-route override priority, `chat_main` non-inheritance, and `embedding`/`rerank`
     strict isolation.
   - Loop deduplication on resolved `(provider_id, resolved_key_id, model_id)` (including implicit
     `None` vs explicit default key group) plus distinct key-group allowance.
   - Cancellation (`cancel_event` / `CancelledError`) and `allow_fallback=False` never trigger fallback.
4. Full-stage 1B streaming reset rotation, ASCII pseudo-success micro-buffer, cross-protocol
   private-parameter stripping, and dual-trace linking with `timeline_messages.trace_id`:
   - Before-first-token failure, thought-only failure, and mid-content drop after partial Chinese
     text (`"你好，我正准备"`) all emit `LLMStreamChunk(kind="reset")` and rotate `draft_id`
     in `TurnOrchestrator` (old draft marked `stopped`, `get_active_generation()` returns only
     the new draft, SSE & WS emit `character_start(replaced_draft_id, fallback_used=True)` and
     complete replacement text without partial-text leakage).
   - HTTP 200 SSE emitting `ProviderAPIError: upstream failed` is intercepted during micro-buffering
     so zero error-text deltas reach SSE/WS.
   - Cross-protocol fallback (`gemini_native` -> `openai_chat` and `openai_responses` -> `gemini_native`)
     preserves common params and strips protocol-private keys.
   - Dual `llm_call_traces` records (`attempt_role="primary", fallback_triggered=True` linked to
     `attempt_role="fallback", fallback_used=True, fallback_from_trace_id=tr_primary`) and
     `timeline_messages.trace_id == tr_fallback`.

All external LLM HTTP upstreams use explicit `[STUB: HTTP upstream]` `httpx.MockTransport` doubles.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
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

from app.chat.air_coordinator import AirCoordinator
from app.chat.timeline_service import TimelineService
from app.chat.turn_orchestrator import TurnOrchestrator
from app.config import AppError, Settings
from app.db.crypto import SecretManager
from app.db.database import Database, utc_now_iso
from app.db.migrations import DEFAULT_MODEL_PURPOSES, SCHEMA_VERSION, run_migrations
from app.llm.client import DEFAULT_PRIMARY_RETRY_BACKOFF_S, LLMClient
from app.llm.decision_client import DecisionClient, DecisionQuestion
from app.llm.tunnel_compat import could_be_pseudo_success_prefix
from app.llm.wire_inspector import WireInspector
from app.prompt.composer import PromptComposer
from app.runtime import AppContainer
from app.world.rest_gate import RestGate

TEST_PASSWORD = "FallbackSuitePassword!2026"
CHAR_LINXI = "char_linxi_01"
CHAR_BAITAO = "char_baitao_02"


# ---------------------------------------------------------------------------
# Shared test doubles ([STUB: HTTP upstream]) & helpers
# ---------------------------------------------------------------------------


class _FailingAfterChunksStream(httpx.AsyncByteStream):
    """[STUB: HTTP upstream] Yields initial SSE byte chunks then raises a mid-stream network error."""

    def __init__(self, chunks: list[bytes], exc_factory: Callable[[], Exception]) -> None:
        self._chunks = chunks
        self._exc_factory = exc_factory

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self._chunks:
            yield chunk
        raise self._exc_factory()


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


def _make_sse_bytes(events: list[dict[str, Any] | str]) -> bytes:
    lines: list[str] = []
    for ev in events:
        if isinstance(ev, str):
            lines.append(ev)
        else:
            lines.append(f"data: {json.dumps(ev, ensure_ascii=False)}\n\n")
    return "".join(lines).encode("utf-8")


def _sse_openai_chat(content: str, *, thought: str | None = None) -> bytes:
    events: list[dict[str, Any] | str] = []
    if thought:
        events.append({"choices": [{"delta": {"reasoning_content": thought}}]})
    if content:
        events.append({"choices": [{"delta": {"content": content}}]})
    events.append(
        {
            "choices": [{"delta": {}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 24, "completion_tokens": 12, "total_tokens": 36},
        }
    )
    events.append("data: [DONE]\n\n")
    return _make_sse_bytes(events)


def _sse_gemini_native(content: str) -> bytes:
    payload = {
        "candidates": [{"content": {"role": "model", "parts": [{"text": content}]}}],
        "usageMetadata": {"promptTokenCount": 20, "candidatesTokenCount": 10, "totalTokenCount": 30},
    }
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")


async def _collect_events(stream: AsyncIterator[dict[str, Any]]) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    async for evt in stream:
        events.append(evt)
    return events


async def _table_info(db: Database, table_name: str) -> list[tuple[Any, ...]]:
    rows = await db.fetchall(f"PRAGMA table_info({table_name})")
    return [
        (int(r["cid"]), str(r["name"]), str(r["type"]), int(r["notnull"]), r["dflt_value"], int(r["pk"]))
        for r in rows
    ]


async def _setup_llm_env(
    tmp_path: Path,
    transport_handler: Callable[[httpx.Request], httpx.Response],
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
    api_key: str | None = "sk-test-key-0001",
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


async def _insert_provider_key(
    db: Database,
    secrets: SecretManager,
    *,
    key_id: str,
    provider_id: str,
    name: str,
    api_key: str = "sk-group-key-1111",
    models: list[str] | None = None,
    sort_order: int = 0,
    enabled: bool = True,
) -> None:
    now = utc_now_iso()
    await db.execute_write(
        """
        INSERT INTO provider_keys
          (id, provider_id, name, api_key_enc, models_json, sort_order, enabled, created_at, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            key_id,
            provider_id,
            name,
            secrets.encrypt(api_key),
            json.dumps(models or [], ensure_ascii=False),
            sort_order,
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
    provider_key_id: str | None = None,
    model_id: str | None = None,
    fallback_provider_id: str | None = None,
    fallback_provider_key_id: str | None = None,
    fallback_model_id: str | None = None,
    params: dict[str, Any] | None = None,
) -> None:
    await db.execute_write(
        """
        UPDATE model_routes
        SET provider_id = ?,
            provider_key_id = ?,
            model_id = ?,
            fallback_provider_id = ?,
            fallback_provider_key_id = ?,
            fallback_model_id = ?,
            params_json = ?,
            updated_at = ?
        WHERE purpose = ?
        """,
        (
            provider_id,
            provider_key_id,
            model_id,
            fallback_provider_id,
            fallback_provider_key_id,
            fallback_model_id,
            json.dumps(params or {}, ensure_ascii=False),
            utc_now_iso(),
            purpose,
        ),
    )


async def _seed_linxi_orchestrator_env(
    tmp_path: Path,
    transport_handler: Callable[[httpx.Request], httpx.Response],
    *,
    subdir: str = "orch",
    primary_retry_backoff_s: float = 0.0,
    on_ws_broadcast: Callable[[str, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Spin up real SQLite v8 + LLMClient + WireInspector + PromptComposer + TurnOrchestrator."""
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
    await db.set_config("user_persona", {"name": "林阳", "description": "潮汐小镇的房东"})
    await db.set_config("system_timezone", "Asia/Shanghai")

    now = utc_now_iso()
    async with db.write_transaction() as conn:
        await conn.execute(
            """
            INSERT INTO characters
              (id, name, aliases_json, short_bio, persona_text, sort_order, enabled, created_at, updated_at)
            VALUES (?, '林汐', '["小汐"]', '嘴硬心软的插画师室友', '<Role_Profile>你是林汐。</Role_Profile>', 0, 1, ?, ?)
            """,
            (CHAR_LINXI, now, now),
        )
        await conn.execute(
            """
            INSERT INTO character_states
              (character_id, room_id, activity_text, activity_basis, energy,
               mood_joy, mood_anger, mood_sorrow, mood_fear, mood_updated_at,
               sleep_state, busy_until, conditions_json, input_epoch, updated_at)
            VALUES (?, 'home_living', '在客厅画画', 'planned', 80,
                    6.0, 6.0, 6.0, 6.0, ?, 'awake', NULL, '[]', 1, ?)
            """,
            (CHAR_LINXI, now, now),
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
# 1. DB Migration (SCHEMA v7 -> v8) & FK ON DELETE SET NULL
# ===========================================================================


@pytest.mark.asyncio
async def test_db_v7_to_v8_idempotent_migration_and_fk_set_null(tmp_path: Path) -> None:
    assert SCHEMA_VERSION >= 8

    # A. Fresh v8 DB initialization + strict double-run idempotency
    fresh_db = Database(tmp_path / "fresh_v8.db")
    await fresh_db.connect()
    try:
        await run_migrations(fresh_db)
        await run_migrations(fresh_db)

        fresh_versions = {
            int(r["version"])
            for r in await fresh_db.fetchall("SELECT version FROM schema_migrations")
        }
        assert fresh_versions == set(range(1, SCHEMA_VERSION + 1))

        fresh_routes = await fresh_db.fetchall("SELECT purpose FROM model_routes")
        fresh_purposes = {str(r["purpose"]) for r in fresh_routes}
        expected_purposes = set(DEFAULT_MODEL_PURPOSES)
        assert len(fresh_routes) == len(DEFAULT_MODEL_PURPOSES)
        assert fresh_purposes == expected_purposes, (
            f"model_routes purposes diff: {fresh_purposes ^ expected_purposes}"
        )

        fresh_mr_info = await _table_info(fresh_db, "model_routes")
        fresh_col_names = [col[1] for col in fresh_mr_info]
        assert fresh_col_names == [
            "purpose",
            "provider_id",
            "provider_key_id",
            "model_id",
            "params_json",
            "updated_at",
            "fallback_provider_id",
            "fallback_provider_key_id",
            "fallback_model_id",
        ]
    finally:
        await fresh_db.close()

    # B. Realistic legacy v7 DB (without model_routes.fallback_* columns) -> v8 upgrade
    legacy_path = tmp_path / "legacy_v7.db"
    now = utc_now_iso()
    raw = sqlite3.connect(legacy_path)
    try:
        raw.executescript(
            f"""
            PRAGMA foreign_keys=ON;
            CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL);
            INSERT INTO schema_migrations VALUES
              (1, '{now}'), (2, '{now}'), (3, '{now}'),
              (4, '{now}'), (5, '{now}'), (6, '{now}'), (7, '{now}');

            CREATE TABLE providers (
              id                  TEXT PRIMARY KEY,
              name                TEXT NOT NULL,
              protocol            TEXT NOT NULL CHECK (protocol IN ('openai_chat', 'openai_responses', 'gemini_native')),
              base_url            TEXT NOT NULL,
              api_key_enc         TEXT,
              is_aether_tunnel    INTEGER NOT NULL DEFAULT 0,
              extra_headers_json  TEXT NOT NULL DEFAULT '{{}}',
              models_json         TEXT NOT NULL DEFAULT '[]',
              enabled             INTEGER NOT NULL DEFAULT 1,
              created_at          TEXT NOT NULL,
              updated_at          TEXT NOT NULL
            );

            CREATE TABLE provider_keys (
              id           TEXT PRIMARY KEY,
              provider_id  TEXT NOT NULL REFERENCES providers(id) ON DELETE CASCADE,
              name         TEXT NOT NULL,
              api_key_enc  TEXT,
              models_json  TEXT NOT NULL DEFAULT '[]',
              sort_order   INTEGER NOT NULL DEFAULT 0,
              enabled      INTEGER NOT NULL DEFAULT 1,
              created_at   TEXT NOT NULL,
              updated_at   TEXT NOT NULL
            );

            CREATE TABLE model_routes (
              purpose             TEXT PRIMARY KEY CHECK (purpose IN (
                                    'chat_main', 'utility_default',
                                    'air_judge_a', 'air_judge_b',
                                    'schedule_planner', 'schedule_revisor',
                                    'memory_summarizer', 'embedding', 'rerank',
                                    'persona_judge', 'backstage',
                                    'chat_image_prompt'
                                  )),
              provider_id         TEXT REFERENCES providers(id) ON DELETE SET NULL,
              provider_key_id     TEXT REFERENCES provider_keys(id) ON DELETE SET NULL,
              model_id            TEXT,
              params_json         TEXT NOT NULL DEFAULT '{{}}',
              updated_at          TEXT NOT NULL
            );

            INSERT INTO providers (id, name, protocol, base_url, models_json, enabled, created_at, updated_at)
            VALUES
              ('prov_primary', '主线路', 'openai_chat', 'http://primary.local/v1', '["main-m1"]', 1, '{now}', '{now}'),
              ('prov_backup', '备用线路', 'openai_chat', 'http://backup.local/v1', '["fb-m1"]', 1, '{now}', '{now}');

            INSERT INTO provider_keys (id, provider_id, name, models_json, sort_order, enabled, created_at, updated_at)
            VALUES
              ('pk_primary', 'prov_primary', '主分组', '["main-m1"]', 0, 1, '{now}', '{now}'),
              ('pk_backup', 'prov_backup', '备分组', '["fb-m1"]', 0, 1, '{now}', '{now}');

            INSERT INTO model_routes (purpose, provider_id, provider_key_id, model_id, params_json, updated_at)
            VALUES
              ('chat_main', 'prov_primary', 'pk_primary', 'main-m1', '{{"temperature": 0.7}}', '{now}'),
              ('utility_default', 'prov_primary', 'pk_primary', 'util-m1', '{{}}', '{now}');
            """
        )
        raw.commit()
    finally:
        raw.close()

    legacy_db = Database(legacy_path)
    await legacy_db.connect()
    try:
        await run_migrations(legacy_db)
        await run_migrations(legacy_db)  # strictly idempotent

        legacy_versions = {
            int(r["version"])
            for r in await legacy_db.fetchall("SELECT version FROM schema_migrations")
        }
        assert legacy_versions == set(range(1, SCHEMA_VERSION + 1))

        # 100% column parity between fresh v8 and upgraded v7 -> v8
        upgraded_mr_info = await _table_info(legacy_db, "model_routes")
        assert upgraded_mr_info == fresh_mr_info

        # All default routes preserved, existing chat_main preserved, new fallback_* default NULL
        all_routes = await legacy_db.fetchall("SELECT * FROM model_routes")
        assert len(all_routes) == len(DEFAULT_MODEL_PURPOSES)
        by_purpose = {str(r["purpose"]): r for r in all_routes}
        assert set(by_purpose.keys()) == expected_purposes
        cm = by_purpose["chat_main"]
        assert cm["provider_id"] == "prov_primary"
        assert cm["provider_key_id"] == "pk_primary"
        assert cm["model_id"] == "main-m1"
        assert cm["fallback_provider_id"] is None
        assert cm["fallback_provider_key_id"] is None
        assert cm["fallback_model_id"] is None

        # Verify DB-level FK ON DELETE SET NULL on ALTER-upgraded fallback columns
        await legacy_db.execute_write(
            """
            UPDATE model_routes
            SET fallback_provider_id = 'prov_backup',
                fallback_provider_key_id = 'pk_backup',
                fallback_model_id = 'fb-m1'
            WHERE purpose = 'chat_main'
            """
        )

        # 1) Deleting fallback provider_key nullifies fallback_provider_key_id only
        await legacy_db.execute_write("DELETE FROM provider_keys WHERE id = 'pk_backup'")
        after_key_del = await legacy_db.fetchone(
            "SELECT fallback_provider_id, fallback_provider_key_id, fallback_model_id FROM model_routes WHERE purpose = 'chat_main'"
        )
        assert after_key_del is not None
        assert after_key_del["fallback_provider_id"] == "prov_backup"
        assert after_key_del["fallback_provider_key_id"] is None
        assert after_key_del["fallback_model_id"] == "fb-m1"

        # 2) Deleting fallback provider nullifies fallback_provider_id via FK ON DELETE SET NULL
        await legacy_db.execute_write("DELETE FROM providers WHERE id = 'prov_backup'")
        after_prov_del = await legacy_db.fetchone(
            "SELECT fallback_provider_id, fallback_provider_key_id FROM model_routes WHERE purpose = 'chat_main'"
        )
        assert after_prov_del is not None
        assert after_prov_del["fallback_provider_id"] is None
        assert after_prov_del["fallback_provider_key_id"] is None
    finally:
        await legacy_db.close()


# ===========================================================================
# 2. Model Routes & Providers Deletion API Contract (FastAPI)
# ===========================================================================


def _build_providers_api_app(container: AppContainer) -> FastAPI:
    from app.api.providers import router as providers_router
    from app.auth.deps import require_auth

    app = FastAPI()
    app.state.container = container

    @app.exception_handler(AppError)
    async def _handle_app_error(_request: Any, exc: AppError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content=exc.to_dict())

    app.dependency_overrides[require_auth] = lambda: {"authenticated": True}
    app.include_router(providers_router)
    return app


@_SKIP_WITHOUT_FASTAPI
@pytest.mark.asyncio
async def test_model_routes_api_fallback_crud_backward_compat_and_validation(tmp_path: Path) -> None:
    from app.auth.service import AuthService

    settings = Settings(data_dir=tmp_path / "api_data", admin_password=TEST_PASSWORD)
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    await run_migrations(db)
    secrets = SecretManager(settings.secret_path)
    inspector = WireInspector(db, settings)
    llm_client = LLMClient(db, secrets, inspector, settings)
    auth_service = AuthService(db, settings)
    container = AppContainer(
        settings=settings,
        db=db,
        secrets=secrets,
        auth_service=auth_service,
        wire_inspector=inspector,
        llm_client=llm_client,
    )
    app = _build_providers_api_app(container)

    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as api:
            # Create two providers with key groups
            r_p1 = await api.post(
                "/api/providers",
                json={
                    "id": "prov_main",
                    "name": "主力中转",
                    "protocol": "openai_chat",
                    "base_url": "http://main.example.test/v1",
                    "key_groups": [
                        {"id": "pk_main_1", "name": "主力分组A", "api_key": "sk-main-1111", "models": ["main-pro"]},
                    ],
                },
            )
            assert r_p1.status_code == 201

            r_p2 = await api.post(
                "/api/providers",
                json={
                    "id": "prov_fb",
                    "name": "备用供应商",
                    "protocol": "openai_chat",
                    "base_url": "http://fb.example.test/v1",
                    "key_groups": [
                        {"id": "pk_fb_1", "name": "备用分组1", "api_key": "sk-fb-2222", "models": ["fb-pro", "fb-mini"]},
                        {"id": "pk_fb_2", "name": "备用分组2", "api_key": "sk-fb-3333", "models": ["fb-alt"]},
                    ],
                },
            )
            assert r_p2.status_code == 201

            # 1) GET /api/model-routes exposes all default routes with symmetric fallback fields
            r_get = await api.get("/api/model-routes")
            assert r_get.status_code == 200
            routes_initial = r_get.json()["routes"]
            assert len(routes_initial) == len(DEFAULT_MODEL_PURPOSES)
            for route in routes_initial:
                assert route["fallback_provider_id"] is None
                assert route["fallback_provider_key_id"] is None
                assert route["fallback_model_id"] is None
                assert route["fallback_provider_name"] is None
                assert route["fallback_provider_key_label"] is None

            # 2) PUT /api/model-routes writes primary + fallback fields cleanly
            r_put = await api.put(
                "/api/model-routes",
                json={
                    "routes": [
                        {
                            "purpose": "chat_main",
                            "provider_id": "prov_main",
                            "provider_key_id": "pk_main_1",
                            "model_id": "main-pro",
                            "fallback_provider_id": "prov_fb",
                            "fallback_provider_key_id": "pk_fb_1",
                            "fallback_model_id": "fb-pro",
                            "params": {"temperature": 0.7},
                        },
                        {
                            "purpose": "utility_default",
                            "provider_id": "prov_main",
                            "provider_key_id": "pk_main_1",
                            "model_id": "main-pro",
                            "fallback_provider_id": "prov_fb",
                            "fallback_provider_key_id": "pk_fb_2",
                            "fallback_model_id": "fb-mini",
                        },
                    ]
                },
            )
            assert r_put.status_code == 200
            by_purpose = {r["purpose"]: r for r in r_put.json()["routes"]}
            cm = by_purpose["chat_main"]
            assert cm["fallback_provider_id"] == "prov_fb"
            assert cm["fallback_provider_key_id"] == "pk_fb_1"
            assert cm["fallback_model_id"] == "fb-pro"
            assert cm["fallback_provider_name"] == "备用供应商"
            assert cm["fallback_provider_key_label"] == "备用分组1"
            assert cm["fallback_provider_key_name"] == "备用分组1"

            # 3) Legacy client omits fallback_* fields -> MUST NOT wipe existing DB fallback config!
            r_legacy = await api.put(
                "/api/model-routes",
                json={
                    "purpose": "chat_main",
                    "provider_id": "prov_main",
                    "provider_key_id": "pk_main_1",
                    "model_id": "main-pro",
                    "params": {"temperature": 0.55},
                },
            )
            assert r_legacy.status_code == 200
            cm_after_legacy = {r["purpose"]: r for r in r_legacy.json()["routes"]}["chat_main"]
            assert cm_after_legacy["params"]["temperature"] == 0.55
            assert cm_after_legacy["fallback_provider_id"] == "prov_fb"
            assert cm_after_legacy["fallback_provider_key_id"] == "pk_fb_1"
            assert cm_after_legacy["fallback_model_id"] == "fb-pro"

            # 4) Validation: embedding / rerank reject text fallback with HTTP 400
            for forbidden in ("embedding", "rerank"):
                r_forbid = await api.put(
                    "/api/model-routes",
                    json={
                        "purpose": forbidden,
                        "provider_id": "prov_main",
                        "model_id": "embed-v1",
                        "fallback_provider_id": "prov_fb",
                        "fallback_model_id": "fb-mini",
                    },
                )
                assert r_forbid.status_code == 400
                assert r_forbid.json()["error"]["code"] == "ERR_FALLBACK_NOT_SUPPORTED"

            # Explicit null on embedding/rerank is allowed
            r_embed_null = await api.put(
                "/api/model-routes",
                json={
                    "purpose": "embedding",
                    "provider_id": "prov_main",
                    "model_id": "embed-v1",
                    "fallback_provider_id": None,
                    "fallback_provider_key_id": None,
                    "fallback_model_id": None,
                },
            )
            assert r_embed_null.status_code == 200

            # 5) Validation: only provider without model (or vice versa) returns 400
            r_only_prov = await api.put(
                "/api/model-routes",
                json={
                    "purpose": "chat_main",
                    "provider_id": "prov_main",
                    "model_id": "main-pro",
                    "fallback_provider_id": "prov_fb",
                },
            )
            assert r_only_prov.status_code == 400
            assert r_only_prov.json()["error"]["code"] == "ERR_INVALID_FALLBACK_ROUTE"

            r_only_model = await api.put(
                "/api/model-routes",
                json={
                    "purpose": "chat_main",
                    "provider_id": "prov_main",
                    "model_id": "main-pro",
                    "fallback_model_id": "fb-pro",
                },
            )
            assert r_only_model.status_code == 400
            assert r_only_model.json()["error"]["code"] == "ERR_INVALID_FALLBACK_ROUTE"

            r_only_key = await api.put(
                "/api/model-routes",
                json={
                    "purpose": "chat_main",
                    "provider_id": "prov_main",
                    "model_id": "main-pro",
                    "fallback_provider_key_id": "pk_fb_1",
                },
            )
            assert r_only_key.status_code == 400
            assert r_only_key.json()["error"]["code"] == "ERR_INVALID_PROVIDER_KEY"

            r_missing_fb_prov = await api.put(
                "/api/model-routes",
                json={
                    "purpose": "chat_main",
                    "provider_id": "prov_main",
                    "model_id": "main-pro",
                    "fallback_provider_id": "prov_nonexistent",
                    "fallback_model_id": "fb-pro",
                },
            )
            assert r_missing_fb_prov.status_code == 400
            assert r_missing_fb_prov.json()["error"]["code"] == "ERR_PROVIDER_NOT_FOUND"

            r_mismatch_key = await api.put(
                "/api/model-routes",
                json={
                    "purpose": "chat_main",
                    "provider_id": "prov_main",
                    "model_id": "main-pro",
                    "fallback_provider_id": "prov_fb",
                    "fallback_provider_key_id": "pk_main_1",
                    "fallback_model_id": "fb-pro",
                },
            )
            assert r_mismatch_key.status_code == 400
            assert r_mismatch_key.json()["error"]["code"] == "ERR_PROVIDER_KEY_MISMATCH"

            # 6) Explicit null / empty string clears fallback columns
            r_clear = await api.put(
                "/api/model-routes",
                json={
                    "purpose": "chat_main",
                    "provider_id": "prov_main",
                    "provider_key_id": "pk_main_1",
                    "model_id": "main-pro",
                    "fallback_provider_id": None,
                    "fallback_provider_key_id": None,
                    "fallback_model_id": "",
                },
            )
            assert r_clear.status_code == 200
            cm_cleared = {r["purpose"]: r for r in r_clear.json()["routes"]}["chat_main"]
            assert cm_cleared["fallback_provider_id"] is None
            assert cm_cleared["fallback_provider_key_id"] is None
            assert cm_cleared["fallback_model_id"] is None

            # Re-bind chat_main fallback to test key deletion & provider deletion cleanup
            r_rebind = await api.put(
                "/api/model-routes",
                json={
                    "purpose": "chat_main",
                    "provider_id": "prov_main",
                    "provider_key_id": "pk_main_1",
                    "model_id": "main-pro",
                    "fallback_provider_id": "prov_fb",
                    "fallback_provider_key_id": "pk_fb_1",
                    "fallback_model_id": "fb-pro",
                },
            )
            assert r_rebind.status_code == 200

            # 7) Deleting fallback key nullifies fallback_provider_key_id cleanly
            r_del_key = await api.delete("/api/providers/prov_fb/keys/pk_fb_1")
            assert r_del_key.status_code == 200
            routes_after_key = {r["purpose"]: r for r in (await api.get("/api/model-routes")).json()["routes"]}
            assert routes_after_key["chat_main"]["fallback_provider_id"] == "prov_fb"
            assert routes_after_key["chat_main"]["fallback_provider_key_id"] is None
            assert routes_after_key["chat_main"]["fallback_model_id"] == "fb-pro"

            # 8) Deleting fallback provider clears all 3 fallback columns (no orphaned fallback_model_id)
            r_del_prov = await api.delete("/api/providers/prov_fb")
            assert r_del_prov.status_code == 200
            routes_after_prov = {r["purpose"]: r for r in (await api.get("/api/model-routes")).json()["routes"]}
            for p_name in ("chat_main", "utility_default"):
                assert routes_after_prov[p_name]["fallback_provider_id"] is None
                assert routes_after_prov[p_name]["fallback_provider_key_id"] is None
                assert routes_after_prov[p_name]["fallback_model_id"] is None
    finally:
        await db.close()


# ===========================================================================
# 3. Retry -> Fallback Strategy, Inheritance, Loop Deduplication & Cancel
# ===========================================================================


@pytest.mark.asyncio
async def test_no_fallback_configured_preserves_zero_regression_behavior(tmp_path: Path) -> None:
    mode = {"kind": "502"}
    calls: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        if mode["kind"] == "502":
            return httpx.Response(502, text="Bad Gateway")
        if mode["kind"] == "429":
            return httpx.Response(
                429,
                json={"error": {"status": "RESOURCE_EXHAUSTED", "message": "rate limited"}},
            )
        raise httpx.ReadTimeout("simulated timeout", request=request)

    settings, db, secrets, inspector, http_client, llm_client = await _setup_llm_env(
        tmp_path,
        _handler,
        primary_retry_backoff_s=DEFAULT_PRIMARY_RETRY_BACKOFF_S,
    )
    try:
        assert llm_client.primary_retry_backoff_s == pytest.approx(0.6)
        await _insert_provider(
            db,
            secrets,
            provider_id="prov_main",
            name="主力线路",
            base_url="http://primary.local/v1",
            models=["main-m1"],
        )
        await _configure_route(db, purpose="chat_main", provider_id="prov_main", model_id="main-m1")

        # 502 -> 0 retries
        mode["kind"] = "502"
        calls.clear()
        with pytest.raises(AppError) as err_502:
            await llm_client.complete(
                purpose="chat_main",
                system_prompt="你是林汐",
                messages=[{"role": "user", "content": "你好"}],
                manifest={},
                character_id=CHAR_LINXI,
            )
        assert err_502.value.code == "ERR_UPSTREAM_HTTP"
        assert len(calls) == 1

        # bare 429 -> 0 retries
        mode["kind"] = "429"
        calls.clear()
        with pytest.raises(AppError) as err_429:
            await llm_client.complete(
                purpose="chat_main",
                system_prompt="你是林汐",
                messages=[{"role": "user", "content": "你好"}],
                manifest={},
                character_id=CHAR_LINXI,
            )
        assert err_429.value.code == "ERR_UPSTREAM_RATE_LIMITED"
        assert err_429.value.status_code == 429
        assert len(calls) == 1

        # timeout -> 0 retries
        mode["kind"] = "timeout"
        calls.clear()
        with pytest.raises(AppError) as err_to:
            await llm_client.complete(
                purpose="chat_main",
                system_prompt="你是林汐",
                messages=[{"role": "user", "content": "你好"}],
                manifest={},
                character_id=CHAR_LINXI,
            )
        assert err_to.value.code == "ERR_UPSTREAM_NETWORK"
        assert len(calls) == 1
    finally:
        await http_client.aclose()
        await db.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_mode", ["http_502", "connect_error", "pseudo_success"])
async def test_primary_transient_errors_retry_once_then_switch_to_fallback(
    tmp_path: Path,
    failure_mode: str,
) -> None:
    counts = {"primary": 0, "fallback": 0}

    def _handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "primary.local" in url:
            counts["primary"] += 1
            if failure_mode == "http_502":
                return httpx.Response(502, text="Upstream 502 Bad Gateway")
            if failure_mode == "connect_error":
                raise httpx.ConnectError("primary connect error", request=request)
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                content=_sse_openai_chat("ProviderAPIError: upstream failed"),
            )
        if "backup.local" in url:
            counts["fallback"] += 1
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                content=_sse_openai_chat("回退模型已经稳稳接住啦！"),
            )
        raise AssertionError(f"Unexpected request URL: {url}")

    settings, db, secrets, inspector, http_client, llm_client = await _setup_llm_env(
        tmp_path,
        _handler,
        subdir=f"transient_{failure_mode}",
    )
    try:
        await _insert_provider(
            db,
            secrets,
            provider_id="prov_main",
            name="主线路",
            base_url="http://primary.local/v1",
            models=["main-m1"],
        )
        await _insert_provider(
            db,
            secrets,
            provider_id="prov_fb",
            name="备用线路",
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
        )

        res = await llm_client.complete(
            purpose="chat_main",
            system_prompt="你是林汐",
            messages=[{"role": "user", "content": "林阳问晚饭吃什么"}],
            manifest={"case": failure_mode},
            character_id=CHAR_LINXI,
        )

        # Strictly: primary tried twice (1 initial + 1 retry), then fallback tried once -> total 3
        assert counts["primary"] == 2
        assert counts["fallback"] == 1
        assert counts["primary"] + counts["fallback"] == 3

        assert res.content == "回退模型已经稳稳接住啦！"
        assert res.provider_id == "prov_fb"
        assert res.model_id == "fb-m1"
        assert res.fallback_used is True
        assert res.primary_model_id == "main-m1"
        assert res.fallback_from_trace_id is not None

        # Verify dual traces linked cleanly
        primary_trace = await inspector.get_trace(res.fallback_from_trace_id)
        fallback_trace = await inspector.get_trace(res.trace_id)
        assert primary_trace is not None and fallback_trace is not None
        assert primary_trace["status"] == "error"
        assert primary_trace["response_meta"]["attempt_role"] == "primary"
        assert primary_trace["response_meta"]["fallback_triggered"] is True
        assert primary_trace["response_meta"]["retries"] == 1
        assert fallback_trace["status"] == "ok"
        assert fallback_trace["response_meta"]["attempt_role"] == "fallback"
        assert fallback_trace["response_meta"]["fallback_used"] is True
        assert fallback_trace["response_meta"]["fallback_from_trace_id"] == primary_trace["id"]
    finally:
        await http_client.aclose()
        await db.close()


@pytest.mark.asyncio
async def test_primary_retry_success_does_not_hit_fallback(tmp_path: Path) -> None:
    counts = {"primary": 0, "fallback": 0}

    def _handler(request: httpx.Request) -> httpx.Response:
        if "primary.local" in str(request.url):
            counts["primary"] += 1
            if counts["primary"] == 1:
                return httpx.Response(502, text="transient glitch")
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                content=_sse_openai_chat("原路重试一次就恢复正常啦！"),
            )
        counts["fallback"] += 1
        return httpx.Response(500, text="should not be called")

    settings, db, secrets, inspector, http_client, llm_client = await _setup_llm_env(tmp_path, _handler)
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
        res = await llm_client.complete(
            purpose="chat_main",
            system_prompt="你是林汐",
            messages=[{"role": "user", "content": "测试重试"}],
            manifest={},
            character_id=CHAR_LINXI,
        )
        assert counts == {"primary": 2, "fallback": 0}
        assert res.content == "原路重试一次就恢复正常啦！"
        assert res.fallback_used is False
        assert res.model_id == "main-m1"
    finally:
        await http_client.aclose()
        await db.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [429, 401, 403])
async def test_bare_429_and_401_403_skip_primary_retry_and_switch_immediately(
    tmp_path: Path,
    status_code: int,
) -> None:
    counts = {"primary": 0, "fallback": 0}

    def _handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "primary.local" in url:
            counts["primary"] += 1
            if status_code == 429:
                return httpx.Response(
                    429,
                    json={"error": {"status": "RESOURCE_EXHAUSTED", "message": "quota hit"}},
                )
            return httpx.Response(status_code, json={"error": {"message": f"HTTP {status_code} rejected"}})
        if "backup.local" in url:
            counts["fallback"] += 1
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                content=_sse_openai_chat(f"HTTP {status_code} 秒切回退成功！"),
            )
        raise AssertionError(f"Unexpected URL: {url}")

    settings, db, secrets, inspector, http_client, llm_client = await _setup_llm_env(
        tmp_path,
        _handler,
        subdir=f"instant_{status_code}",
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

        res = await llm_client.complete(
            purpose="chat_main",
            system_prompt="你是白桃",
            messages=[{"role": "user", "content": "泡茶了吗"}],
            manifest={"status": status_code},
            character_id=CHAR_BAITAO,
        )

        # Strictly 0 same-endpoint retries: primary=1, fallback=1, total=2
        assert counts["primary"] == 1
        assert counts["fallback"] == 1
        assert counts["primary"] + counts["fallback"] == 2
        assert res.fallback_used is True
        assert res.model_id == "fb-m1"
        assert res.content == f"HTTP {status_code} 秒切回退成功！"

        assert res.fallback_from_trace_id is not None
        primary_trace = await inspector.get_trace(res.fallback_from_trace_id)
        assert primary_trace is not None
        assert primary_trace["status"] == "error"
        assert primary_trace["response_meta"]["retries"] == 0
        assert primary_trace["response_meta"]["attempt_role"] == "primary"
        assert primary_trace["response_meta"]["fallback_triggered"] is True
        if status_code == 429:
            assert primary_trace["response_meta"]["is_bare_429"] is True
    finally:
        await http_client.aclose()
        await db.close()


@pytest.mark.asyncio
async def test_utility_default_fallback_inheritance_override_and_isolation(tmp_path: Path) -> None:
    hit_urls: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        hit_urls.append(url)
        if "util-primary.local" in url:
            return httpx.Response(429, json={"error": {"status": "RESOURCE_EXHAUSTED"}})
        if "util-fb.local" in url:
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                content=_sse_openai_chat("继承的小功能回退模型成功回复"),
            )
        if "own-fb.local" in url:
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                content=_sse_openai_chat("子任务专属回退模型优先接管"),
            )
        raise AssertionError(f"Unexpected URL: {url}")

    settings, db, secrets, inspector, http_client, llm_client = await _setup_llm_env(tmp_path, _handler)
    try:
        await _insert_provider(db, secrets, provider_id="prov_main", name="主对话线路", base_url="http://main.local/v1")
        await _insert_provider(db, secrets, provider_id="prov_util", name="小功能主力", base_url="http://util-primary.local/v1")
        await _insert_provider(db, secrets, provider_id="prov_util_fb", name="小功能统一回退", base_url="http://util-fb.local/v1")
        await _insert_provider(db, secrets, provider_id="prov_own_fb", name="子任务专属回退", base_url="http://own-fb.local/v1")
        await _insert_provider(
            db,
            secrets,
            provider_id="prov_disabled_fb",
            name="已禁用回退",
            base_url="http://disabled.local/v1",
            enabled=False,
        )

        await _configure_route(db, purpose="chat_main", provider_id="prov_main", model_id="main-m1")
        await _configure_route(
            db,
            purpose="utility_default",
            provider_id="prov_util",
            model_id="util-m1",
            fallback_provider_id="prov_util_fb",
            fallback_model_id="util-fb-m1",
        )
        await _configure_route(
            db,
            purpose="backstage",
            provider_id="prov_util",
            model_id="util-m1",
        )
        await _configure_route(
            db,
            purpose="schedule_revisor",
            provider_id="prov_util",
            model_id="util-m1",
        )
        # Even if DB rows for embedding/rerank were manually populated, resolver must isolate them
        await _configure_route(
            db,
            purpose="embedding",
            provider_id="prov_util",
            model_id="embed-m1",
            fallback_provider_id="prov_util_fb",
            fallback_model_id="util-fb-m1",
        )
        await _configure_route(
            db,
            purpose="rerank",
            provider_id="prov_util",
            model_id="rerank-m1",
            fallback_provider_id="prov_util_fb",
            fallback_model_id="util-fb-m1",
        )

        # 1) chat_main does NOT inherit utility_default fallback
        assert await llm_client.resolve_fallback_route("chat_main") is None

        # 2) embedding & rerank NEVER resolve a text fallback
        assert await llm_client.resolve_fallback_route("embedding") is None
        assert await llm_client.resolve_fallback_route("rerank") is None

        # 3) backstage & schedule_revisor inherit utility_default.fallback_* when own fallback is unset
        fb_backstage = await llm_client.resolve_fallback_route("backstage")
        fb_revisor = await llm_client.resolve_fallback_route("schedule_revisor")
        assert fb_backstage is not None and fb_backstage.provider["id"] == "prov_util_fb" and fb_backstage.model_id == "util-fb-m1"
        assert fb_revisor is not None and fb_revisor.provider["id"] == "prov_util_fb" and fb_revisor.model_id == "util-fb-m1"

        res_bs = await llm_client.complete(
            purpose="backstage",
            system_prompt="幕后小剧场",
            messages=[{"role": "user", "content": "生成幕后片段"}],
            manifest={},
        )
        assert res_bs.fallback_used is True
        assert res_bs.provider_id == "prov_util_fb"
        assert res_bs.content == "继承的小功能回退模型成功回复"

        # 4) Subtask with explicit own fallback takes priority over utility_default.fallback_*
        await _configure_route(
            db,
            purpose="schedule_revisor",
            provider_id="prov_util",
            model_id="util-m1",
            fallback_provider_id="prov_own_fb",
            fallback_model_id="revisor-own-fb",
        )
        fb_revisor_own = await llm_client.resolve_fallback_route("schedule_revisor")
        assert fb_revisor_own is not None
        assert fb_revisor_own.provider["id"] == "prov_own_fb"
        assert fb_revisor_own.model_id == "revisor-own-fb"

        hit_urls.clear()
        res_rev = await llm_client.complete(
            purpose="schedule_revisor",
            system_prompt="日程修订",
            messages=[{"role": "user", "content": "修订日程"}],
            manifest={},
        )
        assert res_rev.fallback_used is True
        assert res_rev.provider_id == "prov_own_fb"
        assert res_rev.content == "子任务专属回退模型优先接管"

        # 5) Disabled fallback provider is safely skipped
        await _configure_route(
            db,
            purpose="chat_main",
            provider_id="prov_main",
            model_id="main-m1",
            fallback_provider_id="prov_disabled_fb",
            fallback_model_id="disabled-m1",
        )
        assert await llm_client.resolve_fallback_route("chat_main") is None
    finally:
        await http_client.aclose()
        await db.close()


@pytest.mark.asyncio
async def test_fallback_loop_deduplication_with_implicit_and_explicit_default_key(tmp_path: Path) -> None:
    auth_headers_seen: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        auth = request.headers.get("Authorization", "")
        auth_headers_seen.append(auth)
        if "sk-key-default" in auth:
            return httpx.Response(429, json={"error": {"status": "RESOURCE_EXHAUSTED"}})
        if "sk-key-alt" in auth:
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                content=_sse_openai_chat("同供应商不同 Key 分组回退成功！"),
            )
        raise AssertionError(f"Unexpected auth header: {auth}")

    settings, db, secrets, inspector, http_client, llm_client = await _setup_llm_env(tmp_path, _handler)
    try:
        await _insert_provider(
            db,
            secrets,
            provider_id="prov_loop",
            name="多分组中转",
            base_url="http://loop.local/v1",
            api_key="sk-key-default",
            models=["shared-model"],
        )
        await _insert_provider_key(
            db,
            secrets,
            key_id="pk_default",
            provider_id="prov_loop",
            name="默认分组",
            api_key="sk-key-default",
            models=["shared-model"],
            sort_order=0,
        )
        await _insert_provider_key(
            db,
            secrets,
            key_id="pk_alt",
            provider_id="prov_loop",
            name="备用分组",
            api_key="sk-key-alt",
            models=["shared-model"],
            sort_order=1,
        )

        # Case A: primary key_id=None (resolves to pk_default), fallback explicitly sets pk_default -> SAME triple -> skip!
        await _configure_route(
            db,
            purpose="chat_main",
            provider_id="prov_loop",
            provider_key_id=None,
            model_id="shared-model",
            fallback_provider_id="prov_loop",
            fallback_provider_key_id="pk_default",
            fallback_model_id="shared-model",
        )
        assert await llm_client.resolve_fallback_route("chat_main") is None

        auth_headers_seen.clear()
        with pytest.raises(AppError) as err_loop:
            await llm_client.complete(
                purpose="chat_main",
                system_prompt="你是星野",
                messages=[{"role": "user", "content": "防环路测试"}],
                manifest={},
            )
        assert err_loop.value.code == "ERR_UPSTREAM_RATE_LIMITED"
        assert len(auth_headers_seen) == 1  # Strictly skipped self-loop fallback

        # Case B: reverse — primary explicit pk_default, fallback None (resolves to pk_default) -> SAME triple -> skip!
        await _configure_route(
            db,
            purpose="chat_main",
            provider_id="prov_loop",
            provider_key_id="pk_default",
            model_id="shared-model",
            fallback_provider_id="prov_loop",
            fallback_provider_key_id=None,
            fallback_model_id="shared-model",
        )
        assert await llm_client.resolve_fallback_route("chat_main") is None

        # Case C: same provider & model, DIFFERENT key group (pk_default -> pk_alt) -> valid fallback!
        await _configure_route(
            db,
            purpose="chat_main",
            provider_id="prov_loop",
            provider_key_id=None,
            model_id="shared-model",
            fallback_provider_id="prov_loop",
            fallback_provider_key_id="pk_alt",
            fallback_model_id="shared-model",
        )
        fb_alt = await llm_client.resolve_fallback_route("chat_main")
        assert fb_alt is not None and fb_alt.provider_key_id == "pk_alt"

        auth_headers_seen.clear()
        res_alt = await llm_client.complete(
            purpose="chat_main",
            system_prompt="你是星野",
            messages=[{"role": "user", "content": "不同 Key 分组回退"}],
            manifest={},
        )
        assert res_alt.fallback_used is True
        assert res_alt.provider_key_id == "pk_alt"
        assert res_alt.content == "同供应商不同 Key 分组回退成功！"
        assert len(auth_headers_seen) == 2
        assert "sk-key-default" in auth_headers_seen[0]
        assert "sk-key-alt" in auth_headers_seen[1]
    finally:
        await http_client.aclose()
        await db.close()


@pytest.mark.asyncio
async def test_cancel_event_cancelled_error_and_allow_fallback_false_never_fallback(tmp_path: Path) -> None:
    counts = {"primary": 0, "fallback": 0}
    mode = {"kind": "mid_stream"}

    def _handler(request: httpx.Request) -> httpx.Response:
        if "primary.local" in str(request.url):
            counts["primary"] += 1
            if mode["kind"] == "mid_stream":
                chunks = [
                    _make_sse_bytes([{"choices": [{"delta": {"content": "前半句"}}]}]),
                    _make_sse_bytes([{"choices": [{"delta": {"content": "后半句"}}]}]),
                ]

                class _TwoChunkStream(httpx.AsyncByteStream):
                    async def __aiter__(self) -> AsyncIterator[bytes]:
                        for c in chunks:
                            yield c

                return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, stream=_TwoChunkStream())
            if mode["kind"] == "502":
                return httpx.Response(502, text="502 during backoff cancel test")
            return httpx.Response(429, json={"error": {"status": "RESOURCE_EXHAUSTED"}})
        counts["fallback"] += 1
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=_sse_openai_chat("绝不应触发此回退"),
        )

    settings, db, secrets, inspector, http_client, llm_client = await _setup_llm_env(
        tmp_path,
        _handler,
        primary_retry_backoff_s=5.0,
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

        # A. Pre-set cancel_event before dispatch -> CancelledError, 0 calls
        pre_cancel = asyncio.Event()
        pre_cancel.set()
        with pytest.raises(asyncio.CancelledError):
            await llm_client.complete(
                purpose="chat_main",
                system_prompt="你是林汐",
                messages=[{"role": "user", "content": "预取消"}],
                manifest={},
                cancel_event=pre_cancel,
            )
        assert counts == {"primary": 0, "fallback": 0}

        # B. Cancel mid-stream on primary -> CancelledError, 0 fallback calls, aborted trace
        mode["kind"] = "mid_stream"
        mid_cancel = asyncio.Event()
        with pytest.raises(asyncio.CancelledError):
            async for chunk in llm_client.stream_chat(
                purpose="chat_main",
                system_prompt="你是林汐",
                messages=[{"role": "user", "content": "中途取消"}],
                manifest={},
                cancel_event=mid_cancel,
            ):
                if chunk.kind == "content":
                    mid_cancel.set()
        assert counts == {"primary": 1, "fallback": 0}
        latest_trace = await inspector.get_latest_chat_trace()
        assert latest_trace is not None and latest_trace["status"] == "aborted"

        # C. Cancel during primary retry backoff -> wakes immediately, 0 fallback calls
        counts["primary"] = 0
        counts["fallback"] = 0
        mode["kind"] = "502"
        backoff_cancel = asyncio.Event()

        async def _trigger_cancel_soon() -> None:
            await asyncio.sleep(0.05)
            backoff_cancel.set()

        cancel_task = asyncio.create_task(_trigger_cancel_soon())
        try:
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(
                    llm_client.complete(
                        purpose="chat_main",
                        system_prompt="你是林汐",
                        messages=[{"role": "user", "content": "退避中取消"}],
                        manifest={},
                        cancel_event=backoff_cancel,
                    ),
                    timeout=1.5,
                )
        finally:
            await cancel_task
        assert counts == {"primary": 1, "fallback": 0}

        # D. allow_fallback=False suppresses fallback even when configured
        counts["primary"] = 0
        counts["fallback"] = 0
        mode["kind"] = "429"
        with pytest.raises(AppError) as err_no_fb:
            await llm_client.complete(
                purpose="chat_main",
                system_prompt="你是林汐",
                messages=[{"role": "user", "content": "禁用回退"}],
                manifest={},
                allow_fallback=False,
            )
        assert err_no_fb.value.code == "ERR_UPSTREAM_RATE_LIMITED"
        assert counts == {"primary": 1, "fallback": 0}
    finally:
        await http_client.aclose()
        await db.close()


# ===========================================================================
# 4. 1B Full-Stage Stream Rotation, Micro-Buffer, Cross-Protocol & Dual Trace
# ===========================================================================


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["before_first_token", "thought_only", "mid_content"])
async def test_streaming_reset_and_orchestrator_draft_rotation_all_three_stages(
    tmp_path: Path,
    stage: str,
) -> None:
    counts = {"primary": 0, "fallback": 0}
    partial_text = "你好，我正准备"
    final_fallback_text = f"（{stage}回退完整回复）刚倒好温水，林阳快坐下歇会儿吧。"
    final_fallback_thought = "换到备用线路后重新整理语气。"

    def _handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "primary.local" in url:
            counts["primary"] += 1
            if stage == "before_first_token":
                return httpx.Response(
                    429,
                    json={"error": {"status": "RESOURCE_EXHAUSTED", "message": "primary overloaded"}},
                )
            if stage == "thought_only":
                thought_chunks = [
                    _make_sse_bytes([{"choices": [{"delta": {"reasoning_content": "先想一下林阳刚说的话……"}}]}]),
                ]
                return httpx.Response(
                    200,
                    headers={"Content-Type": "text/event-stream"},
                    stream=_FailingAfterChunksStream(
                        thought_chunks,
                        lambda: httpx.ReadError("stream dropped during thought", request=request),
                    ),
                )
            # mid_content: emits partial Chinese content (0ms latency) then drops mid-stream
            partial_chunks = [
                _make_sse_bytes([{"choices": [{"delta": {"content": partial_text}}]}]),
            ]
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                stream=_FailingAfterChunksStream(
                    partial_chunks,
                    lambda: httpx.ReadError("stream dropped mid-content", request=request),
                ),
            )

        if "backup.local" in url:
            counts["fallback"] += 1
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                content=_sse_openai_chat(final_fallback_text, thought=final_fallback_thought),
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

    env = await _seed_linxi_orchestrator_env(
        tmp_path,
        _handler,
        subdir=f"stage_{stage}",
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
        )

        events = await _collect_events(
            orchestrator.send_turn(
                channel="in_person",
                room_key="room:home_living",
                room_id="home_living",
                visible_char_ids=[CHAR_LINXI],
                content="林汐，今天画完草稿了吗？",
            )
        )

        # Verify request counts match policy
        if stage == "before_first_token":
            assert counts == {"primary": 1, "fallback": 1}
        else:
            assert counts == {"primary": 2, "fallback": 1}

        # Verify SSE character_start rotation & fallback_used metadata
        starts = [e for e in events if e.get("type") == "character_start"]
        dones = [e for e in events if e.get("type") == "character_done"]
        assert len(dones) == 1
        assert len(starts) >= 2

        fb_starts = [s for s in starts if s.get("fallback_used") is True]
        assert len(fb_starts) == 1
        fb_start = fb_starts[0]
        assert fb_start.get("replaced_draft_id")
        assert fb_start["draft_id"] != fb_start["replaced_draft_id"]
        assert fb_start["fallback_from_model"] == "primary-chat-v1"
        assert fb_start["fallback_to_model"] == "fallback-chat-v2"

        # Every consecutive start rotated from the immediately preceding draft_id
        for idx in range(1, len(starts)):
            assert starts[idx]["replaced_draft_id"] == starts[idx - 1]["draft_id"]
            assert starts[idx]["draft_id"] != starts[idx - 1]["draft_id"]

        # Mid-content stage specifically proves partial Chinese content WAS streamed on old draft before rotation
        if stage == "mid_content":
            old_content_deltas = [
                e for e in events
                if e.get("type") == "content_delta" and e.get("draft_id") == starts[0]["draft_id"]
            ]
            assert any(partial_text in str(e.get("delta") or "") for e in old_content_deltas)

        # During rotation, get_active_generation() strictly exposed ONLY 1 streaming draft (old draft marked stopped!)
        assert len(active_snapshots_on_rotate) >= 1
        assert len(replaced_draft_statuses) >= 1
        assert all(st == "stopped" for _old_id, st in replaced_draft_statuses)
        last_rot_snap = active_snapshots_on_rotate[-1]
        assert last_rot_snap["active"] is True
        assert len(last_rot_snap["drafts"]) == 1
        assert last_rot_snap["drafts"][0]["draft_id"] == fb_start["draft_id"]
        assert last_rot_snap["drafts"][0]["status"] == "streaming"

        # Verify WS broadcasts mirror rotated character_start and character_done
        ws_starts = [p for t, p in ws_hub.events if t == "chat.character_start"]
        ws_fb_starts = [p for p in ws_starts if p.get("fallback_used") is True]
        assert len(ws_fb_starts) == 1
        assert ws_fb_starts[0]["draft_id"] == fb_start["draft_id"]
        assert ws_fb_starts[0]["replaced_draft_id"] == fb_start["replaced_draft_id"]
        assert ws_fb_starts[0]["fallback_from_model"] == "primary-chat-v1"
        assert ws_fb_starts[0]["fallback_to_model"] == "fallback-chat-v2"

        ws_dones = [p for t, p in ws_hub.events if t == "chat.character_done"]
        assert len(ws_dones) == 1
        assert ws_dones[0]["draft_id"] == fb_start["draft_id"]
        assert ws_dones[0]["fallback_used"] is True
        assert ws_dones[0]["fallback_from_model"] == "primary-chat-v1"
        assert ws_dones[0]["fallback_to_model"] == "fallback-chat-v2"

        # Verify final SSE done & persisted timeline_messages contain ONLY the clean fallback reply (zero partial leak)
        done_evt = dones[0]
        assert done_evt["draft_id"] == fb_start["draft_id"]
        assert done_evt["fallback_used"] is True
        assert done_evt["content"] == final_fallback_text
        assert done_evt["thought_content"] == final_fallback_thought
        assert partial_text not in done_evt["content"]

        # Verify dual traces in SQLite + timeline_messages.trace_id == tr_fallback
        traces = await inspector.list_traces(limit=10)
        chat_traces = [t for t in traces if t["purpose"] == "chat_main"]
        assert len(chat_traces) == 2

        tr_fallback = next(t for t in chat_traces if t["response_meta"].get("attempt_role") == "fallback")
        tr_primary = next(t for t in chat_traces if t["response_meta"].get("attempt_role") == "primary")

        assert tr_primary["status"] == "error"
        assert tr_primary["model_id"] == "primary-chat-v1"
        assert tr_primary["response_meta"]["fallback_triggered"] is True
        assert tr_primary["response_meta"]["fallback_target"]["model_id"] == "fallback-chat-v2"

        assert tr_fallback["status"] == "ok"
        assert tr_fallback["model_id"] == "fallback-chat-v2"
        assert tr_fallback["response_meta"]["fallback_used"] is True
        assert tr_fallback["response_meta"]["fallback_from_trace_id"] == tr_primary["id"]
        assert tr_fallback["response_meta"]["primary_model_id"] == "primary-chat-v1"

        assert done_evt["trace_id"] == tr_fallback["id"]
        ai_msg = await db.fetchone(
            "SELECT id, content, thought_content, trace_id FROM timeline_messages WHERE id = ?",
            (done_evt["message_id"],),
        )
        assert ai_msg is not None
        assert ai_msg["content"] == final_fallback_text
        assert ai_msg["thought_content"] == final_fallback_thought
        assert ai_msg["trace_id"] == tr_fallback["id"]
    finally:
        await _close_orchestrator_env(env)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("case_id", "pseudo_chunks", "forbidden_pieces"),
    [
        (
            "provider_api_error",
            ["ProviderAPI", "Error: upstream failed"],
            ("ProviderAPI", "upstream failed"),
        ),
        (
            "pretty_json_error",
            ["{\n", '  "error": {"message": "bad"}\n', "}"],
            ("{", '"error"', "bad"),
        ),
    ],
)
async def test_http_200_ascii_pseudo_success_microbuffer_intercepts_before_frontend_delta(
    tmp_path: Path,
    case_id: str,
    pseudo_chunks: list[str],
    forbidden_pieces: tuple[str, ...],
) -> None:
    # Pure prefix classifier assertions: Chinese replies get 0ms immediate flush; ASCII / pretty JSON error prefixes buffer
    assert could_be_pseudo_success_prefix("你好呀，刚泡好热茶") is False
    assert could_be_pseudo_success_prefix("「今晚吃什么？」") is False
    assert could_be_pseudo_success_prefix("ProviderAPIError: ") is True
    assert could_be_pseudo_success_prefix('{"error": {"message":') is True
    assert could_be_pseudo_success_prefix("{\n") is True
    assert could_be_pseudo_success_prefix('{\n  "error": {"message": "bad"}\n') is True
    assert could_be_pseudo_success_prefix('{\n  "name": "林汐"\n') is False
    assert could_be_pseudo_success_prefix("<html><head>") is True

    counts = {"primary": 0, "fallback": 0}
    fallback_reply = "刚才中转抽风了一下，现在完全正常啦！"

    def _handler(request: httpx.Request) -> httpx.Response:
        if "primary.local" in str(request.url):
            counts["primary"] += 1
            # Streamed piece-by-piece HTTP 200 pseudo-success error
            sse_events: list[dict[str, Any] | str] = [
                {"choices": [{"delta": {"content": chunk}}]} for chunk in pseudo_chunks
            ]
            sse_events.append("data: [DONE]\n\n")
            body = _make_sse_bytes(sse_events)
            return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=body)
        if "backup.local" in str(request.url):
            counts["fallback"] += 1
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                content=_sse_openai_chat(fallback_reply),
            )
        raise AssertionError(f"Unexpected URL: {request.url}")

    env = await _seed_linxi_orchestrator_env(tmp_path, _handler, subdir=f"microbuf_{case_id}")
    try:
        db: Database = env["db"]
        secrets: SecretManager = env["secrets"]
        orchestrator: TurnOrchestrator = env["orchestrator"]
        ws_hub: _RecordingWSHub = env["ws_hub"]

        await _insert_provider(db, secrets, provider_id="prov_main", name="主线路", base_url="http://primary.local/v1")
        await _insert_provider(db, secrets, provider_id="prov_fb", name="备线路", base_url="http://backup.local/v1")
        await _configure_route(
            db,
            purpose="chat_main",
            provider_id="prov_main",
            model_id="primary-m1",
            fallback_provider_id="prov_fb",
            fallback_model_id="fallback-m2",
        )

        events = await _collect_events(
            orchestrator.send_turn(
                channel="in_person",
                room_key="room:home_living",
                room_id="home_living",
                visible_char_ids=[CHAR_LINXI],
                content="林汐，听得到吗？",
            )
        )

        assert counts == {"primary": 2, "fallback": 1}

        # Frontend SSE & WS deltas MUST NEVER receive any piece of the pseudo-success error text!
        sse_deltas = [str(e.get("delta") or "") for e in events if e.get("type") == "content_delta"]
        ws_deltas = [str(p.get("delta") or "") for t, p in ws_hub.events if t == "chat.delta"]
        all_delta_text = "".join(sse_deltas + ws_deltas)
        for piece in forbidden_pieces:
            assert piece not in all_delta_text
        assert fallback_reply in "".join(sse_deltas)

        done_evt = next(e for e in events if e.get("type") == "character_done")
        assert done_evt["fallback_used"] is True
        assert done_evt["content"] == fallback_reply
        # All emitted content_deltas must belong solely to the final fallback draft (zero primary draft leaks)
        primary_draft_deltas = [
            e for e in events
            if e.get("type") == "content_delta" and e.get("draft_id") != done_evt["draft_id"]
        ]
        assert primary_draft_deltas == []
    finally:
        await _close_orchestrator_env(env)


@pytest.mark.asyncio
async def test_cross_protocol_fallback_strips_protocol_private_params(tmp_path: Path) -> None:
    captured_requests: list[tuple[str, dict[str, Any]]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        body = json.loads(request.content.decode("utf-8"))
        captured_requests.append((url, body))

        if "gemini-primary.local" in url:
            return httpx.Response(429, json={"error": {"status": "RESOURCE_EXHAUSTED"}})
        if "oai-backup.local" in url:
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                content=_sse_openai_chat("跨协议 OpenAI 回退成功！"),
            )
        if "responses-primary.local" in url:
            return httpx.Response(429, json={"error": {"status": "RESOURCE_EXHAUSTED"}})
        if "gemini-backup.local" in url:
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                content=_sse_gemini_native("跨协议 Gemini 回退成功！"),
            )
        raise AssertionError(f"Unexpected URL: {url}")

    settings, db, secrets, inspector, http_client, llm_client = await _setup_llm_env(tmp_path, _handler)
    try:
        # Direction 1: gemini_native -> openai_chat
        await _insert_provider(
            db,
            secrets,
            provider_id="prov_gem_main",
            name="Gemini 主线路",
            protocol="gemini_native",
            base_url="http://gemini-primary.local/v1beta",
            api_key="goog-primary-key",
        )
        await _insert_provider(
            db,
            secrets,
            provider_id="prov_oai_fb",
            name="OpenAI 备线路",
            protocol="openai_chat",
            base_url="http://oai-backup.local/v1",
            api_key="sk-oai-fb-key",
        )
        await _configure_route(
            db,
            purpose="chat_main",
            provider_id="prov_gem_main",
            model_id="gemini-2.5-pro",
            fallback_provider_id="prov_oai_fb",
            fallback_model_id="gpt-fallback-chat",
            params={
                "temperature": 0.72,
                "top_p": 0.9,
                "max_tokens": 512,
                "stop": ["END_TURN"],
                "generationConfig": {"thinkingConfig": {"thinkingBudget": 1024}},
                "safetySettings": [{"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"}],
                "reasoning": {"effort": "high"},
            },
        )

        res1 = await llm_client.complete(
            purpose="chat_main",
            system_prompt="你是林汐",
            messages=[{"role": "user", "content": "跨协议测试1"}],
            manifest={},
        )
        assert res1.fallback_used is True
        assert res1.content == "跨协议 OpenAI 回退成功！"
        assert len(captured_requests) == 2

        fb_url_1, fb_body_1 = captured_requests[1]
        assert "oai-backup.local/v1/chat/completions" in fb_url_1
        assert fb_body_1["model"] == "gpt-fallback-chat"
        assert fb_body_1["temperature"] == pytest.approx(0.72)
        assert fb_body_1["top_p"] == pytest.approx(0.9)
        assert fb_body_1["max_tokens"] == 512
        assert fb_body_1["stop"] == ["END_TURN"]
        # Protocol-private keys strictly stripped
        assert "generationConfig" not in fb_body_1
        assert "safetySettings" not in fb_body_1
        assert "reasoning" not in fb_body_1

        # Direction 2: openai_responses -> gemini_native
        captured_requests.clear()
        await _insert_provider(
            db,
            secrets,
            provider_id="prov_resp_main",
            name="Responses 主线路",
            protocol="openai_responses",
            base_url="http://responses-primary.local/v1",
            api_key="sk-resp-key",
        )
        await _insert_provider(
            db,
            secrets,
            provider_id="prov_gem_fb",
            name="Gemini 备线路",
            protocol="gemini_native",
            base_url="http://gemini-backup.local/v1beta",
            api_key="goog-fb-key",
        )
        await _configure_route(
            db,
            purpose="utility_default",
            provider_id="prov_resp_main",
            model_id="gpt-5-mini",
            fallback_provider_id="prov_gem_fb",
            fallback_model_id="gemini-2.5-flash",
            params={
                "temperature": 0.45,
                "max_tokens": 256,
                "reasoning": {"effort": "medium"},
                "store": False,
            },
        )

        res2 = await llm_client.complete(
            purpose="utility_default",
            system_prompt="你是小功能模型",
            messages=[{"role": "user", "content": "跨协议测试2"}],
            manifest={},
        )
        assert res2.fallback_used is True
        assert res2.content == "跨协议 Gemini 回退成功！"
        assert len(captured_requests) == 2

        fb_url_2, fb_body_2 = captured_requests[1]
        assert "gemini-backup.local/v1beta/models/gemini-2.5-flash:streamGenerateContent" in fb_url_2
        assert fb_body_2["generationConfig"]["temperature"] == pytest.approx(0.45)
        assert fb_body_2["generationConfig"]["maxOutputTokens"] == 256
        assert "reasoning" not in fb_body_2
        assert "store" not in fb_body_2
    finally:
        await http_client.aclose()
        await db.close()


@pytest.mark.asyncio
async def test_stream_chat_reset_chunk_metadata_and_double_failure_dual_traces(tmp_path: Path) -> None:
    mode = {"scenario": "recover"}

    def _handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "primary.local" in url:
            if mode["scenario"] == "recover":
                partial = [_make_sse_bytes([{"choices": [{"delta": {"content": "你好，我正准备"}}]}])]
                return httpx.Response(
                    200,
                    headers={"Content-Type": "text/event-stream"},
                    stream=_FailingAfterChunksStream(
                        partial,
                        lambda: httpx.ReadError("mid-stream disconnect", request=request),
                    ),
                )
            return httpx.Response(429, json={"error": {"status": "RESOURCE_EXHAUSTED"}})
        if "backup.local" in url:
            if mode["scenario"] == "recover":
                return httpx.Response(
                    200,
                    headers={"Content-Type": "text/event-stream"},
                    content=_sse_openai_chat("备用线路完整接续！"),
                )
            return httpx.Response(503, text="Fallback also unavailable")
        raise AssertionError(f"Unexpected URL: {url}")

    settings, db, secrets, inspector, http_client, llm_client = await _setup_llm_env(tmp_path, _handler)
    try:
        await _insert_provider(db, secrets, provider_id="prov_main", name="主线路A", base_url="http://primary.local/v1")
        await _insert_provider(db, secrets, provider_id="prov_fb", name="备线路B", base_url="http://backup.local/v1")
        await _configure_route(
            db,
            purpose="chat_main",
            provider_id="prov_main",
            model_id="main-m1",
            fallback_provider_id="prov_fb",
            fallback_model_id="fb-m2",
        )

        # A. Direct stream_chat chunk contract: primary retry reset -> fallback switch reset -> content -> done
        chunks = []
        async for ch in llm_client.stream_chat(
            purpose="chat_main",
            system_prompt="你是星野",
            messages=[{"role": "user", "content": "测试流式 reset"}],
            manifest={},
            character_id=CHAR_LINXI,
        ):
            chunks.append(ch)

        reset_chunks = [c for c in chunks if c.kind == "reset"]
        assert len(reset_chunks) == 2
        # First reset: primary mid-stream retry
        assert reset_chunks[0].meta["fallback_used"] is False
        assert reset_chunks[0].meta["from_model"] == "main-m1"
        assert reset_chunks[0].meta["to_model"] == "main-m1"
        # Second reset: switching to fallback model
        fb_reset = reset_chunks[1]
        assert fb_reset.meta["fallback_used"] is True
        assert fb_reset.meta["from_model"] == "main-m1"
        assert fb_reset.meta["to_model"] == "fb-m2"
        assert fb_reset.meta["from_provider_name"] == "主线路A"
        assert fb_reset.meta["to_provider_name"] == "备线路B"
        assert fb_reset.meta["primary_error_code"] == "ERR_UPSTREAM_NETWORK"
        assert fb_reset.meta.get("primary_trace_id")

        done_chunk = next(c for c in chunks if c.kind == "done")
        assert done_chunk.result is not None
        assert done_chunk.result.fallback_used is True
        assert done_chunk.result.content == "备用线路完整接续！"
        assert done_chunk.result.fallback_from_trace_id == fb_reset.meta["primary_trace_id"]

        # B. Double failure (primary 429 + fallback 503): both traces recorded & linked, AppError enriched
        mode["scenario"] = "double_fail"
        with pytest.raises(AppError) as err_both:
            await llm_client.complete(
                purpose="chat_main",
                system_prompt="你是星野",
                messages=[{"role": "user", "content": "双路都挂"}],
                manifest={},
                character_id=CHAR_LINXI,
            )
        assert err_both.value.code == "ERR_UPSTREAM_HTTP"
        assert err_both.value.detail["fallback_used"] is True
        assert err_both.value.detail["primary_error_code"] == "ERR_UPSTREAM_RATE_LIMITED"
        assert err_both.value.detail["primary_error_status"] == 429
        tr_primary_id = err_both.value.detail["fallback_from_trace_id"]
        assert tr_primary_id

        latest_two = await inspector.list_traces(limit=2)
        assert len(latest_two) == 2
        fb_err_trace, pri_err_trace = latest_two[0], latest_two[1]
        assert pri_err_trace["id"] == tr_primary_id
        assert pri_err_trace["status"] == "error"
        assert pri_err_trace["response_meta"]["attempt_role"] == "primary"
        assert pri_err_trace["response_meta"]["fallback_triggered"] is True
        assert fb_err_trace["status"] == "error"
        assert fb_err_trace["response_meta"]["attempt_role"] == "fallback"
        assert fb_err_trace["response_meta"]["fallback_used"] is True
        assert fb_err_trace["response_meta"]["fallback_from_trace_id"] == tr_primary_id
    finally:
        await http_client.aclose()
        await db.close()


@_SKIP_WITHOUT_FASTAPI
@pytest.mark.asyncio
async def test_decision_route_api_fallback_validation_and_failover(tmp_path: Path) -> None:
    """air_judge_a/b accept decision-only fallback routes and fail over across decision protocols."""
    from app.auth.service import AuthService

    calls: list[str] = []

    def _decision_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        calls.append(url)
        if url.endswith("/systemone"):
            return httpx.Response(502, json={"error": {"message": "primary systemone unavailable"}})
        if url.endswith("/v1beta/decisions"):
            return httpx.Response(
                200,
                json={
                    "answers": {
                        "primary_speaker": {
                            "type": "choice",
                            "choice": "c0",
                            "probabilities": {"c0": 0.92, "c1": 0.08},
                            "confidence": 0.92,
                        },
                        "allow_followup": {"type": "noul", "noul": 0.75},
                    },
                    "usage": {"initialInputTokens": 30, "totalInputTokens": 30},
                },
            )
        return httpx.Response(404, text=f"unexpected {url}")

    settings = Settings(data_dir=tmp_path / "decision_fb_data", admin_password=TEST_PASSWORD)
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    await run_migrations(db)
    secrets = SecretManager(settings.secret_path)
    inspector = WireInspector(db, settings)
    http_client = httpx.AsyncClient(transport=httpx.MockTransport(_decision_handler))
    decision_client = DecisionClient(
        db=db,
        settings=settings,
        secrets=secrets,
        wire_inspector=inspector,
        http_client=http_client,
    )
    llm_client = LLMClient(db, secrets, inspector, settings)
    auth_service = AuthService(db, settings)
    container = AppContainer(
        settings=settings,
        db=db,
        secrets=secrets,
        auth_service=auth_service,
        wire_inspector=inspector,
        llm_client=llm_client,
        decision_client=decision_client,
    )
    app = _build_providers_api_app(container)

    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as api:
            for pid, protocol, base_url in (
                ("prov_chat", "openai_chat", "http://chat.example.test/v1"),
                ("prov_sys1", "decision_systemone", "http://sys1.example.test/v1"),
                ("prov_dgem", "decision_gemini", "http://dgem.example.test/v1beta"),
            ):
                r_create = await api.post(
                    "/api/providers",
                    json={
                        "id": pid,
                        "name": pid,
                        "protocol": protocol,
                        "base_url": base_url,
                        "api_key": f"sk-{pid}-key",
                    },
                )
                assert r_create.status_code == 201, r_create.text

            # Reject ordinary chat provider as fallback for air_judge_a
            r_bad_fb = await api.put(
                "/api/model-routes",
                json={
                    "purpose": "air_judge_a",
                    "provider_id": "prov_sys1",
                    "model_id": "jev-latest",
                    "fallback_provider_id": "prov_chat",
                    "fallback_model_id": "gpt-4o-mini",
                },
            )
            assert r_bad_fb.status_code == 400
            assert r_bad_fb.json()["error"]["code"] == "ERR_PROTOCOL_PURPOSE_MISMATCH"

            # Accept cross-protocol decision primary + fallback
            r_ok_fb = await api.put(
                "/api/model-routes",
                json={
                    "purpose": "air_judge_a",
                    "provider_id": "prov_sys1",
                    "model_id": "jev-latest",
                    "fallback_provider_id": "prov_dgem",
                    "fallback_model_id": "gemini-decision-2",
                },
            )
            assert r_ok_fb.status_code == 200, r_ok_fb.text
            air_a = {r["purpose"]: r for r in r_ok_fb.json()["routes"]}["air_judge_a"]
            assert air_a["provider_id"] == "prov_sys1"
            assert air_a["fallback_provider_id"] == "prov_dgem"
            assert air_a["fallback_model_id"] == "gemini-decision-2"

        # Execute real DecisionClient.decide() -> primary 502 fails over to fallback Gemini Decisions
        res = await decision_client.decide(
            purpose="air_judge_a",
            state="房间里有两位室友，用户刚刚打了招呼。",
            questions={
                "primary_speaker": DecisionQuestion(
                    type="choice",
                    instructions="选择第一位回复的室友",
                    criteria={"c0": "室友A", "c1": "室友B"},
                ),
                "allow_followup": DecisionQuestion(
                    type="noul",
                    instructions="是否需要另一位接话",
                ),
            },
        )
        assert res.provider_id == "prov_dgem"
        assert res.protocol == "decision_gemini"
        assert res.model_id == "gemini-decision-2"
        assert res.answers["primary_speaker"].choice == "c0"
        assert res.answers["allow_followup"].noul == pytest.approx(0.75)
        assert len(calls) == 2
        assert calls[0].endswith("/systemone")
        assert calls[1].endswith("/v1beta/decisions")

        traces = await inspector.list_traces(limit=2)
        assert len(traces) == 2
        fb_trace, pri_trace = traces[0], traces[1]
        assert pri_trace["status"] == "error"
        assert pri_trace["response_meta"]["attempt_role"] == "primary"
        assert fb_trace["status"] == "ok"
        assert fb_trace["response_meta"]["attempt_role"] == "fallback"
        assert fb_trace["response_meta"]["fallback_used"] is True
        assert fb_trace["response_meta"]["fallback_from_trace_id"] == pri_trace["id"]
    finally:
        await http_client.aclose()
        await db.close()
