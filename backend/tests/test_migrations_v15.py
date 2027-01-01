"""Tests for Schema v15 migration, route_registry, decision_default providers API,
/api/traces mode/purpose_group filters, and /api/system/llm-stats by_mode/aborted_count.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx
from fastapi import FastAPI
from fastapi.responses import JSONResponse

from app.api.prompt import router as prompt_router
from app.api.providers import (
    MODEL_ROUTE_PURPOSES,
    TESTABLE_ROUTE_PURPOSES as API_TESTABLE_ROUTE_PURPOSES,
    router as providers_router,
)
from app.api.system import router as system_router
from app.auth.deps import get_container, require_auth
from app.config import AppError, Settings
from app.db.crypto import SecretManager
from app.db.database import Database, utc_now_iso
from app.db.migrations import (
    DEFAULT_MODEL_PURPOSES as MIGRATIONS_DEFAULT_MODEL_PURPOSES,
    SCHEMA_VERSION,
    _rebuild_v15_tables,
    run_migrations,
)
from app.llm.client import LLMClient, _DECISION_ONLY_PURPOSES
from app.llm.decision_client import (
    DECISION_PURPOSES as CLIENT_DECISION_PURPOSES,
    DecisionClient,
    DecisionQuestion,
)
from app.llm.route_registry import (
    ALL_MODEL_PURPOSES,
    DECISION_PURPOSES,
    DEFAULT_MODEL_PURPOSES,
    MODEL_ROUTE_PURPOSE_META,
    TESTABLE_ROUTE_PURPOSES,
    UTILITY_TEXT_PURPOSES,
)
from app.llm.wire_inspector import WireInspector
from app.runtime import AppContainer


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _downgrade_to_v14_purpose_checks(db: Database) -> None:
    """Downgrade `model_routes` & `llm_call_traces` DDL back to legacy v14 hardcoded CHECKs."""
    async with db._write_lock:
        await db.conn.execute("PRAGMA foreign_keys = OFF")
        await db.conn.execute("DROP TABLE IF EXISTS model_routes")
        await db.conn.execute(
            """
            CREATE TABLE model_routes (
              purpose                   TEXT PRIMARY KEY CHECK (purpose IN (
                                          'chat_main', 'utility_default',
                                          'air_judge_a', 'air_judge_b',
                                          'schedule_planner', 'schedule_revisor',
                                          'memory_summarizer', 'embedding', 'rerank',
                                          'persona_judge', 'backstage',
                                          'chat_image_prompt'
                                        )),
              provider_id               TEXT REFERENCES providers(id) ON DELETE SET NULL,
              provider_key_id           TEXT REFERENCES provider_keys(id) ON DELETE SET NULL,
              model_id                  TEXT,
              params_json               TEXT NOT NULL DEFAULT '{}',
              updated_at                TEXT NOT NULL,
              fallback_provider_id      TEXT REFERENCES providers(id) ON DELETE SET NULL,
              fallback_provider_key_id  TEXT REFERENCES provider_keys(id) ON DELETE SET NULL,
              fallback_model_id         TEXT
            )
            """
        )
        await db.conn.execute("DROP TABLE IF EXISTS llm_call_traces")
        await db.conn.execute(
            """
            CREATE TABLE llm_call_traces (
              id                  TEXT PRIMARY KEY,
              purpose             TEXT NOT NULL CHECK (purpose IN (
                                    'chat_main', 'utility_default',
                                    'air_judge_a', 'air_judge_b',
                                    'schedule_planner', 'schedule_revisor',
                                    'memory_summarizer', 'embedding', 'rerank',
                                    'persona_judge', 'backstage',
                                    'chat_image_prompt'
                                  )),
              character_id        TEXT,
              provider_id         TEXT,
              model_id            TEXT,
              manifest_json       TEXT NOT NULL,
              wire_request_json   TEXT NOT NULL,
              wire_response_meta  TEXT NOT NULL DEFAULT '{}',
              status              TEXT NOT NULL CHECK (status IN ('ok', 'error', 'aborted')),
              created_at          TEXT NOT NULL
            )
            """
        )
        await db.conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_traces_created ON llm_call_traces(created_at DESC)"
        )
        await db.conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_traces_purpose_created ON llm_call_traces(purpose, created_at DESC)"
        )
        await db.conn.execute("DELETE FROM schema_migrations WHERE version >= 15")
        await db.conn.commit()
        await db.conn.execute("PRAGMA foreign_keys = ON")


async def _make_test_app(
    tmp_path: Path,
    *,
    http_client: httpx.AsyncClient | None = None,
) -> tuple[FastAPI, AppContainer, Database, SecretManager]:
    settings = Settings(data_dir=tmp_path)
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    await run_migrations(db)
    secrets = SecretManager(settings.secret_path)
    wi = WireInspector(db, settings)
    llm_client = LLMClient(db, secrets, wi, settings, http_client=http_client)
    decision_client = DecisionClient(
        db,
        settings,
        secrets=secrets,
        wire_inspector=wi,
        http_client=http_client,
    )
    container = AppContainer(
        settings=settings,
        db=db,
        secrets=secrets,
        wire_inspector=wi,
        llm_client=llm_client,
        decision_client=decision_client,
    )
    app = FastAPI()
    app.state.container = container

    @app.exception_handler(AppError)
    async def _handle_app_error(_req: Any, exc: AppError) -> Any:
        return JSONResponse(status_code=exc.status_code, content=exc.to_dict())

    app.include_router(providers_router)
    app.include_router(prompt_router)
    app.include_router(system_router)
    app.dependency_overrides[get_container] = lambda: container
    app.dependency_overrides[require_auth] = lambda: {"authenticated": True}
    return app, container, db, secrets


# ---------------------------------------------------------------------------
# 1. Route Registry Single Source of Truth
# ---------------------------------------------------------------------------


def test_route_registry_single_source_of_truth() -> None:
    assert DECISION_PURPOSES == frozenset({"decision_default", "air_judge_a", "air_judge_b"})
    assert UTILITY_TEXT_PURPOSES == frozenset(
        {
            "utility_default",
            "schedule_planner",
            "schedule_revisor",
            "memory_summarizer",
            "persona_judge",
            "backstage",
            "chat_image_prompt",
            "chat_assist",
        }
    )
    assert TESTABLE_ROUTE_PURPOSES == frozenset(
        {"decision_default", "air_judge_a", "air_judge_b", "embedding", "rerank"}
    )
    assert ALL_MODEL_PURPOSES == DEFAULT_MODEL_PURPOSES
    assert len(ALL_MODEL_PURPOSES) == 14
    assert set(MODEL_ROUTE_PURPOSE_META.keys()) == set(ALL_MODEL_PURPOSES)

    # All downstream consumers stay synchronized with route_registry
    assert MIGRATIONS_DEFAULT_MODEL_PURPOSES == DEFAULT_MODEL_PURPOSES
    assert CLIENT_DECISION_PURPOSES == DECISION_PURPOSES
    assert _DECISION_ONLY_PURPOSES == DECISION_PURPOSES
    assert MODEL_ROUTE_PURPOSES == ALL_MODEL_PURPOSES
    assert set(API_TESTABLE_ROUTE_PURPOSES) == TESTABLE_ROUTE_PURPOSES

    # Metadata contract checks
    assert MODEL_ROUTE_PURPOSE_META["decision_default"]["label"] == "默认决策模型"
    assert MODEL_ROUTE_PURPOSE_META["decision_default"]["category"] == "decision"
    assert MODEL_ROUTE_PURPOSE_META["decision_default"]["supports_fallback"] is True
    assert MODEL_ROUTE_PURPOSE_META["decision_default"]["testable"] is True
    assert MODEL_ROUTE_PURPOSE_META["air_judge_a"]["inherits_from"] == "decision_default"
    assert MODEL_ROUTE_PURPOSE_META["air_judge_b"]["inherits_from"] == "decision_default"
    assert "不含睡前日记" in MODEL_ROUTE_PURPOSE_META["memory_summarizer"]["description"]
    assert "决策模型" in MODEL_ROUTE_PURPOSE_META["persona_judge"]["description"]


# ---------------------------------------------------------------------------
# 2. Schema v15 Cold Start & v14 -> v15 Lossless Idempotent Migration
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_v15_cold_start_relaxed_checks_and_defaults(tmp_path: Path) -> None:
    assert SCHEMA_VERSION == 17
    db = Database(tmp_path / "cold_v15.db")
    await db.connect()
    try:
        await run_migrations(db)
        await run_migrations(db)  # strictly idempotent

        versions = {int(r["version"]) for r in await db.fetchall("SELECT version FROM schema_migrations")}
        assert versions == set(range(1, SCHEMA_VERSION + 1))

        routes = await db.fetchall("SELECT purpose FROM model_routes")
        assert {r["purpose"] for r in routes} == set(DEFAULT_MODEL_PURPOSES)
        assert "decision_default" in {r["purpose"] for r in routes}

        mr_ddl = (
            await db.fetchone("SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'model_routes'")
        )["sql"]
        lt_ddl = (
            await db.fetchone("SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'llm_call_traces'")
        )["sql"]
        assert "LENGTH(TRIM(purpose)) > 0" in mr_ddl
        assert "purpose IN (" not in mr_ddl
        assert "LENGTH(TRIM(purpose)) > 0" in lt_ddl
        assert "purpose IN (" not in lt_ddl

        idx_names = {
            r["name"]
            for r in await db.fetchall(
                "SELECT name FROM sqlite_master WHERE type = 'index' AND tbl_name = 'llm_call_traces'"
            )
        }
        assert {"idx_traces_created", "idx_traces_purpose_created"}.issubset(idx_names)

        # Empty/whitespace purpose is still rejected by CHECK constraint
        now = utc_now_iso()
        with pytest.raises(sqlite3.IntegrityError):
            await db.execute_write(
                "INSERT INTO model_routes (purpose, updated_at) VALUES ('   ', ?)",
                (now,),
            )
        with pytest.raises(sqlite3.IntegrityError):
            await db.execute_write(
                """
                INSERT INTO llm_call_traces
                  (id, purpose, manifest_json, wire_request_json, wire_response_meta, status, created_at)
                VALUES ('tr_blank', '  ', '{}', '{}', '{}', 'ok', ?)
                """,
                (now,),
            )

        # decision_default trace inserts cleanly
        await db.execute_write(
            """
            INSERT INTO llm_call_traces
              (id, purpose, manifest_json, wire_request_json, wire_response_meta, status, created_at)
            VALUES ('tr_dec_ok', 'decision_default', '{"mode":"decision"}', '{}', '{}', 'ok', ?)
            """,
            (now,),
        )
        assert await db.fetchone("SELECT id FROM llm_call_traces WHERE id = 'tr_dec_ok'") is not None
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_v14_to_v15_migration_rebuilds_tables_and_backfills_from_air_judge_a(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "upgrade_v14_a.db")
    await db.connect()
    try:
        await run_migrations(db)
        await _downgrade_to_v14_purpose_checks(db)
        now = utc_now_iso()

        # Seed providers, keys, legacy model_routes (with air_judge_a + air_judge_b + fallback), and traces
        await db.execute_write(
            """
            INSERT INTO providers (id, name, protocol, base_url, enabled, created_at, updated_at)
            VALUES
              ('prov_sys1', 'SysOne', 'decision_systemone', 'https://sys1.example.test/v1', 1, ?, ?),
              ('prov_dgem', 'GemDec', 'decision_gemini', 'https://gem.example.test/v1beta', 1, ?, ?),
              ('prov_chat', 'Chat', 'openai_chat', 'https://chat.example.test/v1', 1, ?, ?)
            """,
            (now, now, now, now, now, now),
        )
        await db.execute_write(
            """
            INSERT INTO provider_keys (id, provider_id, name, sort_order, enabled, created_at, updated_at)
            VALUES
              ('pk_sys1', 'prov_sys1', 'Key 1', 0, 1, ?, ?),
              ('pk_dgem', 'prov_dgem', 'Key 2', 0, 1, ?, ?)
            """,
            (now, now, now, now),
        )
        await db.execute_write(
            """
            INSERT INTO model_routes
              (purpose, provider_id, provider_key_id, model_id,
               fallback_provider_id, fallback_provider_key_id, fallback_model_id,
               params_json, updated_at)
            VALUES
              ('chat_main', 'prov_chat', NULL, 'gpt-main', NULL, NULL, NULL, '{"temperature":0.7}', ?),
              ('air_judge_a', 'prov_sys1', 'pk_sys1', 'jev-latest', 'prov_dgem', 'pk_dgem', 'gemini-decision-2', '{"timeout_s":5}', ?),
              ('air_judge_b', 'prov_dgem', 'pk_dgem', 'gemini-decision-2', NULL, NULL, NULL, '{}', ?)
            """,
            (now, now, now),
        )
        await db.execute_write(
            """
            INSERT INTO llm_call_traces
              (id, purpose, character_id, provider_id, model_id,
               manifest_json, wire_request_json, wire_response_meta, status, created_at)
            VALUES
              ('tr_legacy_1', 'air_judge_a', NULL, 'prov_sys1', 'jev-latest', '{"mode":"decision"}', '{}', '{"latency_ms":420}', 'ok', ?),
              ('tr_legacy_2', 'chat_main', 'char_a', 'prov_chat', 'gpt-main', '{}', '{}', '{"latency_ms":1200}', 'ok', ?)
            """,
            (now, now),
        )

        # Pre-migration: legacy v14 CHECK rejects decision_default
        with pytest.raises(sqlite3.IntegrityError):
            await db.execute_write(
                "INSERT INTO model_routes (purpose, updated_at) VALUES ('decision_default', ?)",
                (now,),
            )

        # Upgrade v14 -> v15 twice (lossless & idempotent)
        await run_migrations(db)
        await run_migrations(db)

        fk_on = await db.fetchone("PRAGMA foreign_keys")
        assert fk_on is not None and int(fk_on[0]) == 1
        assert await db.fetchall("PRAGMA foreign_key_check") == []

        # Backfilled decision_default copied from air_judge_a (including fallback & params)
        dd = await db.fetchone("SELECT * FROM model_routes WHERE purpose = 'decision_default'")
        assert dd is not None
        assert dd["provider_id"] == "prov_sys1"
        assert dd["provider_key_id"] == "pk_sys1"
        assert dd["model_id"] == "jev-latest"
        assert dd["fallback_provider_id"] == "prov_dgem"
        assert dd["fallback_provider_key_id"] == "pk_dgem"
        assert dd["fallback_model_id"] == "gemini-decision-2"
        assert json.loads(dd["params_json"]) == {"timeout_s": 5}

        # Original air_judge_a / air_judge_b / chat_main & traces preserved untouched
        aj_a = await db.fetchone("SELECT provider_id, model_id FROM model_routes WHERE purpose = 'air_judge_a'")
        aj_b = await db.fetchone("SELECT provider_id, model_id FROM model_routes WHERE purpose = 'air_judge_b'")
        assert (aj_a["provider_id"], aj_a["model_id"]) == ("prov_sys1", "jev-latest")
        assert (aj_b["provider_id"], aj_b["model_id"]) == ("prov_dgem", "gemini-decision-2")

        traces = await db.fetchall("SELECT id FROM llm_call_traces ORDER BY id")
        assert [r["id"] for r in traces] == ["tr_legacy_1", "tr_legacy_2"]

        # Anti-resurrection: clearing decision_default after v15 does NOT re-backfill on next restart
        await db.execute_write(
            """
            UPDATE model_routes
            SET provider_id = NULL, provider_key_id = NULL, model_id = NULL,
                fallback_provider_id = NULL, fallback_provider_key_id = NULL, fallback_model_id = NULL
            WHERE purpose = 'decision_default'
            """
        )
        await run_migrations(db)
        dd_after = await db.fetchone("SELECT provider_id, model_id FROM model_routes WHERE purpose = 'decision_default'")
        assert dd_after is not None and dd_after["provider_id"] is None and dd_after["model_id"] is None
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_v14_to_v15_backfill_skips_disabled_or_invalid_a_and_uses_b(tmp_path: Path) -> None:
    db = Database(tmp_path / "upgrade_v14_b.db")
    await db.connect()
    try:
        await run_migrations(db)
        await _downgrade_to_v14_purpose_checks(db)
        now = utc_now_iso()

        await db.execute_write(
            """
            INSERT INTO providers (id, name, protocol, base_url, enabled, created_at, updated_at)
            VALUES
              ('prov_dis', 'Disabled SysOne', 'decision_systemone', 'https://dis.example.test/v1', 0, ?, ?),
              ('prov_resp', 'Generic Responses', 'openai_responses', 'https://resp.example.test/v1', 1, ?, ?)
            """,
            (now, now, now, now),
        )
        await db.execute_write(
            """
            INSERT INTO model_routes
              (purpose, provider_id, model_id, params_json, updated_at)
            VALUES
              ('air_judge_a', 'prov_dis', 'jev-latest', '{}', ?),
              ('air_judge_b', 'prov_resp', 'gemini-decision-2', '{"timeout_s":4}', ?)
            """,
            (now, now),
        )

        await run_migrations(db)
        dd = await db.fetchone("SELECT provider_id, model_id, params_json FROM model_routes WHERE purpose = 'decision_default'")
        assert dd is not None
        assert dd["provider_id"] == "prov_resp"
        assert dd["model_id"] == "gemini-decision-2"
        assert json.loads(dd["params_json"]) == {"timeout_s": 4}
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_v15_table_rebuild_cancellation_restores_fk(tmp_path: Path) -> None:
    db = Database(tmp_path / "cancel_v15.db")
    await db.connect()
    try:
        await run_migrations(db)
        await _downgrade_to_v14_purpose_checks(db)
        now = utc_now_iso()
        await db.execute_write(
            "INSERT INTO model_routes (purpose, params_json, updated_at) VALUES ('chat_main', '{}', ?)",
            (now,),
        )

        class _CancelConn:
            def __init__(self, real: Any) -> None:
                self._real = real
                self.triggered = False

            @property
            def in_transaction(self) -> bool:
                return bool(self._real.in_transaction)

            async def rollback(self) -> Any:
                return await self._real.rollback()

            def execute(self, sql: str, *args: Any, **kwargs: Any) -> Any:
                if not self.triggered and "RENAME TO model_routes" in sql:
                    self.triggered = True

                    async def _fail() -> Any:
                        await self._real.execute(sql, *args, **kwargs)
                        raise asyncio.CancelledError("injected v15 cancel")

                    return _fail()
                return self._real.execute(sql, *args, **kwargs)

        fault = _CancelConn(db.conn)
        with pytest.raises(asyncio.CancelledError):
            await _rebuild_v15_tables(fault)
        assert fault.triggered is True
        assert db.conn.in_transaction is False
        fk_row = await db.fetchone("PRAGMA foreign_keys")
        assert fk_row is not None and int(fk_row[0]) == 1

        # Recovery succeeds cleanly
        await run_migrations(db)
        assert await db.fetchall("PRAGMA foreign_key_check") == []
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 3. Providers API: decision_default, timeout_s 1..30s, effective_decision_protocol, reset_circuit
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_providers_api_decision_default_timeout_metadata_and_circuit_reset(
    tmp_path: Path,
) -> None:
    app, container, db, _ = await _make_test_app(tmp_path)
    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as api:
            # Create providers: dedicated decision, generic with decision model, plain chat
            r1 = await api.post(
                "/api/providers",
                json={
                    "id": "prov_gem_dec",
                    "name": "GemDec",
                    "protocol": "decision_gemini",
                    "base_url": "https://gem-dec.example.test/v1beta/openai",
                    "api_key": "AIzaFakeDecKey01",
                    "models": ["gemini-decision-2"],
                },
            )
            assert r1.status_code == 201, r1.text
            assert r1.json()["effective_decision_protocol"] == "decision_gemini"

            r2 = await api.post(
                "/api/providers",
                json={
                    "id": "prov_resp_mix",
                    "name": "Responses Mixed",
                    "protocol": "openai_responses",
                    "base_url": "https://mix.example.test/v1",
                    "api_key": "sk-mix-key-02",
                    "models": ["gpt-main", "jev-latest"],
                },
            )
            assert r2.status_code == 201
            assert r2.json()["effective_decision_protocol"] == "decision_systemone"

            r3 = await api.post(
                "/api/providers",
                json={
                    "id": "prov_chat_plain",
                    "name": "Plain Chat",
                    "protocol": "openai_chat",
                    "base_url": "https://plain.example.test/v1",
                    "api_key": "sk-plain-key-03",
                    "models": ["gpt-4o"],
                },
            )
            assert r3.status_code == 201
            assert r3.json()["effective_decision_protocol"] is None

            # Validate timeout_s 1..30 on decision_default
            for bad_ts in (0, 0.5, -2, 30.1, 60, True, False, "abc"):
                r_bad = await api.put(
                    "/api/model-routes",
                    json={
                        "purpose": "decision_default",
                        "provider_id": "prov_gem_dec",
                        "model_id": "gemini-decision-2",
                        "params": {"timeout_s": bad_ts},
                    },
                )
                assert r_bad.status_code == 400, (bad_ts, r_bad.text)
                assert r_bad.json()["error"]["code"] == "ERR_VALIDATION"

            # Trip circuit breaker on prov_gem_dec, then save decision_default route -> must reset circuit!
            dc: DecisionClient = container.decision_client
            for _ in range(3):
                dc._record_circuit_failure("prov_gem_dec", "gemini-decision-2", reason="test")
            assert dc._check_circuit_open("prov_gem_dec", "gemini-decision-2") is not None

            r_save = await api.put(
                "/api/model-routes",
                json={
                    "purpose": "decision_default",
                    "provider_id": "prov_gem_dec",
                    "model_id": "gemini-decision-2",
                    "fallback_provider_id": "prov_resp_mix",
                    "fallback_model_id": "jev-latest",
                    "params": {"timeout_s": 8.0},
                },
            )
            assert r_save.status_code == 200, r_save.text
            assert dc._check_circuit_open("prov_gem_dec", "gemini-decision-2") is None

            routes_map = {r["purpose"]: r for r in r_save.json()["routes"]}
            assert routes_map["decision_default"]["params"]["timeout_s"] == 8
            assert routes_map["decision_default"]["effective_decision_protocol"] == "decision_gemini"
            assert routes_map["decision_default"]["inherited"] is False
            assert routes_map["decision_default"]["resolved_from_purpose"] == "decision_default"
            # Unconfigured air_judge_a / air_judge_b reflect inherited decision_default metadata
            assert routes_map["air_judge_a"]["effective_decision_protocol"] == "decision_gemini"
            assert routes_map["air_judge_a"]["inherited"] is True
            assert routes_map["air_judge_a"]["resolved_from_purpose"] == "decision_default"
            assert routes_map["air_judge_b"]["inherited"] is True
            # memory_summarizer updated description
            assert "不含睡前日记" in routes_map["memory_summarizer"]["description"]

            # Updating provider also resets its circuit
            for _ in range(3):
                dc._record_circuit_failure("prov_gem_dec", "gemini-decision-2", reason="test2")
            assert dc._check_circuit_open("prov_gem_dec", "gemini-decision-2") is not None
            r_upd = await api.put("/api/providers/prov_gem_dec", json={"name": "GemDec Updated"})
            assert r_upd.status_code == 200
            assert dc._check_circuit_open("prov_gem_dec", "gemini-decision-2") is None

            # POST /api/model-routes/decision_default/test hits normalized /v1beta/decisions (stripped /openai!)
            with respx.mock(assert_all_called=True) as mock_http:
                mock_http.post("https://gem-dec.example.test/v1beta/decisions").mock(
                    return_value=httpx.Response(
                        200,
                        json={
                            "answers": {
                                "check_choice": {"choice": "yes", "probabilities": {"yes": 0.96, "no": 0.04}},
                                "check_noul": {"noul": 0.91},
                            },
                            "usage": {"total_input_tokens": 50, "total_output_tokens": 0},
                        },
                    )
                )
                r_test = await api.post("/api/model-routes/decision_default/test")
            assert r_test.status_code == 200, r_test.text
            tb = r_test.json()
            assert tb["ok"] is True
            assert tb["purpose"] == "decision_default"
            assert tb["protocol"] == "decision_gemini"
            assert tb["endpoint_url"] == "https://gem-dec.example.test/v1beta/decisions"
            assert tb["inherited"] is False
            assert tb["resolved_from_purpose"] == "decision_default"

            # Empty-body POST /api/model-routes/air_judge_a/test mirrors inheritance from decision_default!
            with respx.mock(assert_all_called=True) as mock_http:
                mock_http.post("https://gem-dec.example.test/v1beta/decisions").mock(
                    return_value=httpx.Response(
                        200,
                        json={
                            "answers": {
                                "check_choice": {"choice": "yes", "probabilities": {"yes": 0.94, "no": 0.06}},
                                "check_noul": {"noul": 0.89},
                            },
                            "usage": {"total_input_tokens": 48, "total_output_tokens": 0},
                        },
                    )
                )
                r_inh_a = await api.post("/api/model-routes/air_judge_a/test", json={})
            assert r_inh_a.status_code == 200, r_inh_a.text
            tb_a = r_inh_a.json()
            assert tb_a["ok"] is True
            assert tb_a["purpose"] == "air_judge_a"
            assert tb_a["provider_id"] == "prov_gem_dec"
            assert tb_a["model_id"] == "gemini-decision-2"
            assert tb_a["inherited"] is True
            assert tb_a["resolved_from_purpose"] == "decision_default"

            # Legacy compatibility: clear decision_default, set only air_judge_b -> empty-body test on
            # decision_default inherits air_judge_b, while air_judge_a does NOT cross-inherit air_judge_b!
            await api.put(
                "/api/model-routes",
                json={
                    "routes": [
                        {
                            "purpose": "decision_default",
                            "provider_id": None,
                            "model_id": None,
                            "fallback_provider_id": None,
                            "fallback_model_id": None,
                        },
                        {
                            "purpose": "air_judge_b",
                            "provider_id": "prov_resp_mix",
                            "model_id": "jev-latest",
                        },
                    ]
                },
            )
            with respx.mock(assert_all_called=True) as mock_http:
                mock_http.post("https://mix.example.test/v1/systemone").mock(
                    return_value=httpx.Response(
                        200,
                        json={
                            "answers": {
                                "check_choice": {"choice": "yes", "probabilities": {"yes": 0.91, "no": 0.09}},
                                "check_noul": {"noul": 0.84},
                            },
                            "usage": {"input_tokens": 42, "output_tokens": 0},
                        },
                    )
                )
                r_dd_leg = await api.post("/api/model-routes/decision_default/test", json={})
            assert r_dd_leg.status_code == 200, r_dd_leg.text
            tb_dd_leg = r_dd_leg.json()
            assert tb_dd_leg["ok"] is True
            assert tb_dd_leg["provider_id"] == "prov_resp_mix"
            assert tb_dd_leg["model_id"] == "jev-latest"
            assert tb_dd_leg["inherited"] is True
            assert tb_dd_leg["resolved_from_purpose"] == "air_judge_b"

            r_a_still_uncfg = await api.post("/api/model-routes/air_judge_a/test", json={})
            assert r_a_still_uncfg.status_code == 200
            assert r_a_still_uncfg.json()["ok"] is False
            assert r_a_still_uncfg.json()["inherited"] is False

            # Restore decision_default before apply-utility-default assertion
            await api.put(
                "/api/model-routes",
                json={
                    "purpose": "decision_default",
                    "provider_id": "prov_gem_dec",
                    "model_id": "gemini-decision-2",
                },
            )

            # apply-utility-default MUST skip decision_default
            await api.put(
                "/api/model-routes",
                json={"purpose": "utility_default", "provider_id": "prov_chat_plain", "model_id": "gpt-4o"},
            )
            r_apply = await api.post("/api/model-routes/apply-utility-default")
            assert r_apply.status_code == 200
            apply_data = r_apply.json()
            assert "decision_default" not in apply_data["applied_purposes"]
            assert "decision_default" in apply_data["skipped_purposes"]
            after_map = {r["purpose"]: r for r in apply_data["routes"]}
            assert after_map["decision_default"]["provider_id"] == "prov_gem_dec"
    finally:
        await container.decision_client.aclose()
        await db.close()


# ---------------------------------------------------------------------------
# 4. GET /api/traces mode & purpose_group filtering + GET /api/system/llm-stats by_mode & aborted_count
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_traces_mode_purpose_group_filters_and_llm_stats_by_mode_aborted(
    tmp_path: Path,
) -> None:
    app, container, db, _ = await _make_test_app(tmp_path)
    try:
        now_utc = datetime.now(timezone.utc)
        ts = (now_utc - timedelta(minutes=10)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")

        seed_rows = [
            # 1) Chat main OK with 80% KV cache hit (1000 prompt, 800 cached, 1200ms)
            (
                "tr_chat_1",
                "chat_main",
                "char_a",
                json.dumps({"channel": "in_person"}),
                json.dumps(
                    {
                        "latency_ms": 1200,
                        "usage": {
                            "prompt_tokens": 1000,
                            "completion_tokens": 120,
                            "prompt_tokens_details": {"cached_tokens": 800},
                        },
                    }
                ),
                "ok",
            ),
            # 2) Chat main ABORTED with huge latency -> counted in aborted_count, EXCLUDED from avg_latency_ms!
            (
                "tr_chat_abort",
                "chat_main",
                "char_a",
                json.dumps({"channel": "in_person"}),
                json.dumps({"latency_ms": 9900, "reason": "cancelled"}),
                "aborted",
            ),
            # 3) Decision default (persona_judge task) OK with 0 cached tokens, 600ms
            (
                "tr_dec_pj",
                "decision_default",
                "char_a",
                json.dumps({"mode": "decision", "task": "persona_judge"}),
                json.dumps(
                    {
                        "latency_ms": 600,
                        "usage": {"input_tokens": 4000, "output_tokens": 0, "total_tokens": 4000},
                    }
                ),
                "ok",
            ),
            # 4) Air judge A ABORTED (hedge loser) -> aborted_count=1, excluded from decision avg_latency_ms
            (
                "tr_air_abort",
                "air_judge_a",
                None,
                json.dumps({"mode": "decision", "task": "air_initial"}),
                json.dumps({"latency_ms": 4800, "reason": "cancelled"}),
                "aborted",
            ),
            # 5) Air judge B OK -> 400ms
            (
                "tr_air_b_ok",
                "air_judge_b",
                None,
                json.dumps({"mode": "decision", "task": "air_initial"}),
                json.dumps(
                    {
                        "latency_ms": 400,
                        "usage": {"input_tokens": 500, "output_tokens": 0, "total_tokens": 500},
                    }
                ),
                "ok",
            ),
            # 6) Schedule planner OK (chat/utility mode, 800ms, 500 prompt, 100 cached)
            (
                "tr_sched",
                "schedule_planner",
                "char_b",
                json.dumps({"task": "daily_schedule"}),
                json.dumps(
                    {
                        "latency_ms": 800,
                        "usage": {
                            "prompt_tokens": 500,
                            "completion_tokens": 80,
                            "cached_tokens": 100,
                        },
                    }
                ),
                "ok",
            ),
            # 7) Memory summarizer OK (malformed manifest_json -> must NOT crash json_valid queries!)
            (
                "tr_mem_badjson",
                "memory_summarizer",
                "char_b",
                "{not-valid-json",
                json.dumps({"latency_ms": 500, "usage": {"prompt_tokens": 500, "completion_tokens": 50}}),
                "ok",
            ),
            # 8) Embedding retrieval OK (150ms, 3000 prompt, 0 cached)
            (
                "tr_emb",
                "embedding",
                "char_a",
                json.dumps({"mode": "retrieval"}),
                json.dumps({"latency_ms": 150, "usage": {"prompt_tokens": 3000, "completion_tokens": 0}}),
                "ok",
            ),
            # 9) Legacy text persona_judge ERROR (300ms)
            (
                "tr_pj_text",
                "persona_judge",
                "char_a",
                json.dumps({"task": "persona_judge"}),
                json.dumps({"latency_ms": 300}),
                "error",
            ),
        ]
        async with db.write_transaction() as conn:
            for tid, purpose, cid, manifest_json, meta_json, status in seed_rows:
                await conn.execute(
                    """
                    INSERT INTO llm_call_traces
                      (id, purpose, character_id, manifest_json, wire_request_json, wire_response_meta, status, created_at)
                    VALUES (?, ?, ?, ?, '{}', ?, ?, ?)
                    """,
                    (tid, purpose, cid, manifest_json, meta_json, status, ts),
                )

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as api:
            # --- /api/traces filtering ---
            def _ids(resp: httpx.Response) -> set[str]:
                assert resp.status_code == 200, resp.text
                data = resp.json()
                assert data["total"] == len(data["traces"])
                return {t["id"] for t in data["traces"]}

            assert _ids(await api.get("/api/traces?mode=decision")) == {
                "tr_dec_pj",
                "tr_air_abort",
                "tr_air_b_ok",
            }
            assert _ids(await api.get("/api/traces?purpose_group=decision")) == {
                "tr_dec_pj",
                "tr_air_abort",
                "tr_air_b_ok",
            }
            assert _ids(await api.get("/api/traces?purpose_group=air_judge")) == {
                "tr_air_abort",
                "tr_air_b_ok",
            }
            assert _ids(await api.get("/api/traces?purpose_group=proactive")) == {
                "tr_dec_pj",
                "tr_pj_text",
            }
            assert _ids(await api.get("/api/traces?purpose_group=schedule")) == {"tr_sched"}
            assert _ids(await api.get("/api/traces?purpose_group=memory")) == {"tr_mem_badjson"}
            assert _ids(await api.get("/api/traces?purpose_group=retrieval")) == {"tr_emb"}
            assert _ids(await api.get("/api/traces?purpose_group=chat_main")) == {
                "tr_chat_1",
                "tr_chat_abort",
            }
            assert _ids(await api.get("/api/traces?mode=decision&character_id=char_a")) == {
                "tr_dec_pj"
            }

            # --- /api/system/llm-stats aggregation ---
            r_stats = await api.get("/api/system/llm-stats?hours=24")
            assert r_stats.status_code == 200, r_stats.text
            stats = r_stats.json()

            # Check by_mode buckets
            by_mode = stats["by_mode"]
            assert set(by_mode.keys()) == {"chat", "decision", "retrieval"}

            # chat mode: tr_chat_1(1200ms ok, 1000p/800c), tr_chat_abort(aborted, excluded from avg!),
            #            tr_sched(800ms ok, 500p/100c), tr_mem_badjson(500ms ok, 500p/0c), tr_pj_text(300ms error)
            chat_b = by_mode["chat"]
            assert chat_b["call_count"] == 5
            assert chat_b["error_count"] == 1
            assert chat_b["aborted_count"] == 1
            assert chat_b["avg_latency_ms"] == round((1200 + 800 + 500 + 300) / 4, 1)
            assert chat_b["prompt_tokens"] == 2000
            assert chat_b["cached_tokens"] == 900
            assert chat_b["cache_hit_ratio"] == round(900 / 2000, 4)

            # decision mode: tr_dec_pj(600ms ok, 4000p), tr_air_abort(aborted, excluded!), tr_air_b_ok(400ms ok, 500p)
            dec_b = by_mode["decision"]
            assert dec_b["call_count"] == 3
            assert dec_b["error_count"] == 0
            assert dec_b["aborted_count"] == 1
            assert dec_b["avg_latency_ms"] == round((600 + 400) / 2, 1)
            assert dec_b["prompt_tokens"] == 4500
            assert dec_b["cached_tokens"] == 0

            # retrieval mode: tr_emb(150ms ok, 3000p)
            ret_b = by_mode["retrieval"]
            assert ret_b["call_count"] == 1
            assert ret_b["error_count"] == 0
            assert ret_b["aborted_count"] == 0
            assert ret_b["avg_latency_ms"] == 150.0
            assert ret_b["prompt_tokens"] == 3000

            # total bucket: aborted_count=2, avg_latency excludes both aborted rows,
            # cache_hit_ratio MUST equal chat_b["cache_hit_ratio"] (NOT diluted by 4500+3000 non-chat tokens!)
            tot = stats["total"]
            assert tot["call_count"] == 9
            assert tot["error_count"] == 1
            assert tot["aborted_count"] == 2
            assert tot["avg_latency_ms"] == round((1200 + 600 + 400 + 800 + 500 + 150 + 300) / 7, 1)
            assert tot["cache_hit_ratio"] == chat_b["cache_hit_ratio"]
            assert tot["cache_hit_ratio"] == 0.45

            # Per-route chat_main also excludes aborted latency!
            routes_by_name = {r["route_name"]: r for r in stats["routes"]}
            assert routes_by_name["chat_main"]["aborted_count"] == 1
            assert routes_by_name["chat_main"]["avg_latency_ms"] == 1200.0
            assert routes_by_name["air_judge_a"]["aborted_count"] == 1
            assert routes_by_name["air_judge_a"]["avg_latency_ms"] == 0.0
    finally:
        await container.decision_client.aclose()
        await db.close()


# ---------------------------------------------------------------------------
# 5. Codex Review Regression Tests: P2-6 (FK OFF cancel), P2-3 (Trace Groups), P2-10 (API Lazy DI)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p2_6_v15_rebuild_cancel_on_pragma_fk_off_restores_fk(tmp_path: Path) -> None:
    """Cancellation arriving right after `PRAGMA foreign_keys = OFF` executes MUST still restore FK=ON."""
    db = Database(tmp_path / "cancel_fk_off_v15.db")
    await db.connect()
    try:
        await run_migrations(db)
        await _downgrade_to_v14_purpose_checks(db)

        class _CancelAfterFkOffConn:
            def __init__(self, real: Any) -> None:
                self._real = real
                self.triggered = False

            @property
            def in_transaction(self) -> bool:
                return bool(self._real.in_transaction)

            async def rollback(self) -> Any:
                return await self._real.rollback()

            def execute(self, sql: str, *args: Any, **kwargs: Any) -> Any:
                if not self.triggered and sql.strip().upper() == "PRAGMA FOREIGN_KEYS = OFF":
                    self.triggered = True

                    async def _exec_then_cancel() -> Any:
                        await self._real.execute(sql, *args, **kwargs)
                        raise asyncio.CancelledError("injected cancel right after PRAGMA foreign_keys = OFF")

                    return _exec_then_cancel()
                return self._real.execute(sql, *args, **kwargs)

        fault = _CancelAfterFkOffConn(db.conn)
        with pytest.raises(asyncio.CancelledError):
            await _rebuild_v15_tables(fault)
        assert fault.triggered is True
        fk_row = await db.fetchone("PRAGMA foreign_keys")
        assert fk_row is not None and int(fk_row[0]) == 1

        # Subsequent migration still upgrades cleanly
        await run_migrations(db)
        assert await db.fetchall("PRAGMA foreign_key_check") == []
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_p2_3_traces_purpose_group_includes_proactive_batch_pre_gate_and_schedule_revisor_gate15(
    tmp_path: Path,
) -> None:
    app, container, db, _ = await _make_test_app(tmp_path)
    try:
        ts = utc_now_iso()
        rows = [
            (
                "tr_pro_batch",
                "decision_default",
                "char_a",
                json.dumps({"mode": "decision", "task": "proactive_batch_pre_gate"}),
                json.dumps({"latency_ms": 210}),
                "ok",
            ),
            (
                "tr_sched_g15",
                "decision_default",
                "char_a",
                json.dumps({"mode": "decision", "task": "schedule_revisor_gate15"}),
                json.dumps({"latency_ms": 180}),
                "ok",
            ),
            (
                "tr_other_dec",
                "decision_default",
                "char_a",
                json.dumps({"mode": "decision", "task": "post_turn_bundle"}),
                json.dumps({"latency_ms": 160}),
                "ok",
            ),
        ]
        async with db.write_transaction() as conn:
            for tid, purpose, cid, manifest_json, meta_json, status in rows:
                await conn.execute(
                    """
                    INSERT INTO llm_call_traces
                      (id, purpose, character_id, manifest_json, wire_request_json, wire_response_meta, status, created_at)
                    VALUES (?, ?, ?, ?, '{}', ?, ?, ?)
                    """,
                    (tid, purpose, cid, manifest_json, meta_json, status, ts),
                )

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as api:
            r_pro = await api.get("/api/traces?purpose_group=proactive")
            assert r_pro.status_code == 200, r_pro.text
            assert {t["id"] for t in r_pro.json()["traces"]} == {"tr_pro_batch"}

            r_sched = await api.get("/api/traces?purpose_group=schedule")
            assert r_sched.status_code == 200, r_sched.text
            assert {t["id"] for t in r_sched.json()["traces"]} == {"tr_sched_g15"}
    finally:
        await container.decision_client.aclose()
        await db.close()


@pytest.mark.asyncio
async def test_p2_10_api_lazy_fallback_constructors_inject_decision_client(tmp_path: Path) -> None:
    """All 5 API lazy fallback service constructors MUST propagate `container.decision_client`."""
    from types import SimpleNamespace

    from app.api.chat import _get_orchestrator
    from app.api.proactive import _get_proactive_engine
    from app.api.schedule import _get_background_life, _get_schedule_service
    from app.api.tv import _get_tv_service
    from app.chat.timeline_service import TimelineService
    from app.realtime.ws_hub import WSHub
    from app.world.calendar_context import CalendarContextService
    from app.world.rest_gate import RestGate
    from app.world.state_service import StateService
    from app.world.transit_service import CharacterTransitService

    app, container, db, _ = await _make_test_app(tmp_path)
    try:
        container.ws_hub = WSHub()
        container.timeline_service = TimelineService(db=db, settings=container.settings)
        container.calendar_context = CalendarContextService(db=db, settings=container.settings)
        container.state_service = StateService(db=db, settings=container.settings)
        container.rest_gate = RestGate(db=db, settings=container.settings)
        container.transit_service = CharacterTransitService(db=db, ws_hub=container.ws_hub)

        # Ensure all lazy target slots start unset
        container.turn_orchestrator = None
        container.proactive_engine = None
        container.schedule_service = None
        container.background_life = None
        container.tv_service = None

        fake_request = SimpleNamespace(app=app)
        dc = container.decision_client
        assert dc is not None

        orch = _get_orchestrator(fake_request)  # type: ignore[arg-type]
        assert orch.decision_client is dc

        pro_engine = _get_proactive_engine(fake_request)  # type: ignore[arg-type]
        assert pro_engine.decision_client is dc
        assert pro_engine.persona_judge.decision_client is dc

        sched_svc = _get_schedule_service(fake_request)  # type: ignore[arg-type]
        assert sched_svc.decision_client is dc

        bg_life = _get_background_life(fake_request)  # type: ignore[arg-type]
        assert bg_life.decision_client is dc

        tv_svc = _get_tv_service(fake_request)  # type: ignore[arg-type]
        assert tv_svc.decision_client is dc
    finally:
        await container.decision_client.aclose()
        await db.close()
