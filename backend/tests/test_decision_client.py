"""Unit & integration tests for Schema v14 lossless migration and DecisionClient.

Note on HTTP transport: upstream decision endpoints are stubbed via `httpx.MockTransport`
(`[STUB]`) because external paid decision APIs cannot be called in local unit tests.
SQLite schema migration, AES-GCM key encryption/decryption, route resolution, and
`llm_call_traces` persistence run against real local SQLite databases.
"""

from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
import time
from pathlib import Path
from typing import Any

from urllib.parse import quote

import httpx
import pytest

from app.config import AppError, Settings
from app.db.crypto import SecretManager
from app.db.database import Database, utc_now_iso
from app.db.migrations import SCHEMA_VERSION, _rebuild_providers_for_v14, run_migrations
from app.llm.client import LLMClient, redact_url_secrets
from app.llm.decision_client import (
    DECISION_POOL_CONNECT_ERROR_RECYCLE_THRESHOLD,
    DECISION_PROTOCOLS,
    DECISION_PURPOSES,
    DEFAULT_DECISION_TIMEOUT_S,
    GEMINI_DECISION_MODEL_RE,
    SYSTEMONE_DECISION_MODEL_RE,
    DecisionAnswer,
    DecisionClient,
    DecisionQuestion,
    DecisionResult,
    _redact_diagnostic_text,
    build_decision_endpoint_url,
    infer_decision_protocol_for_model,
    is_decision_compatible_provider_model,
    parse_decision_response,
)
from app.llm.wire_inspector import WireInspector


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _setup_db_and_secrets(tmp_path: Path) -> tuple[Database, Settings, SecretManager]:
    settings = Settings(data_dir=tmp_path)
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    await run_migrations(db)
    secrets = SecretManager(settings.secret_path)
    return db, settings, secrets


async def _insert_provider(
    db: Database,
    secrets: SecretManager,
    *,
    provider_id: str,
    name: str,
    protocol: str,
    base_url: str,
    api_key: str | None = "sk-test-decision-token-001",
    key_id: str | None = None,
    models: list[str] | None = None,
    extra_headers: dict[str, str] | None = None,
    enabled: int = 1,
) -> str:
    now = utc_now_iso()
    enc = secrets.encrypt(api_key) if api_key else None
    models_json = json.dumps(models or ["model-test"], ensure_ascii=False)
    headers_json = json.dumps(extra_headers or {}, ensure_ascii=False)
    await db.execute_write(
        """
        INSERT INTO providers
          (id, name, protocol, base_url, api_key_enc, is_aether_tunnel,
           extra_headers_json, models_json, enabled, created_at, updated_at)
        VALUES (?, ?, ?, ?, ?, 0, ?, ?, ?, ?, ?)
        """,
        (provider_id, name, protocol, base_url, enc, headers_json, models_json, enabled, now, now),
    )
    eff_key_id = key_id or f"pkey_{provider_id}"
    await db.execute_write(
        """
        INSERT INTO provider_keys
          (id, provider_id, name, api_key_enc, models_json, sort_order, enabled, created_at, updated_at)
        VALUES (?, ?, 'Default Key', ?, ?, 0, 1, ?, ?)
        """,
        (eff_key_id, provider_id, enc, models_json, now, now),
    )
    return eff_key_id


async def _set_route(
    db: Database,
    *,
    purpose: str,
    provider_id: str | None,
    model_id: str | None,
    provider_key_id: str | None = None,
    fallback_provider_id: str | None = None,
    fallback_provider_key_id: str | None = None,
    fallback_model_id: str | None = None,
    params: dict[str, Any] | None = None,
) -> None:
    now = utc_now_iso()
    await db.execute_write(
        """
        INSERT INTO model_routes
          (purpose, provider_id, provider_key_id, model_id,
           fallback_provider_id, fallback_provider_key_id, fallback_model_id,
           params_json, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(purpose) DO UPDATE SET
          provider_id = excluded.provider_id,
          provider_key_id = excluded.provider_key_id,
          model_id = excluded.model_id,
          fallback_provider_id = excluded.fallback_provider_id,
          fallback_provider_key_id = excluded.fallback_provider_key_id,
          fallback_model_id = excluded.fallback_model_id,
          params_json = excluded.params_json,
          updated_at = excluded.updated_at
        """,
        (
            purpose,
            provider_id,
            provider_key_id,
            model_id,
            fallback_provider_id,
            fallback_provider_key_id,
            fallback_model_id,
            json.dumps(params or {}, ensure_ascii=False),
            now,
        ),
    )


# ---------------------------------------------------------------------------
# 1. Schema v13 -> v14 Lossless & Idempotent Migration
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_v13_to_v14_lossless_idempotent_migration(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy_v13.db"
    db = Database(db_path)
    await db.connect()
    try:
        # First create full schema, then downgrade `providers` table DDL to v13 (5 protocols)
        # and remove v14 marker to simulate a real v13 production database.
        await run_migrations(db)
        now = utc_now_iso()

        async with db._write_lock:
            await db.conn.execute("PRAGMA foreign_keys = OFF")
            await db.conn.execute("DROP TABLE providers")
            await db.conn.execute(
                """
                CREATE TABLE providers (
                  id                  TEXT PRIMARY KEY,
                  name                TEXT NOT NULL,
                  protocol            TEXT NOT NULL CHECK (protocol IN (
                                        'openai_chat','openai_responses','gemini_native',
                                        'openai_embeddings','openai_rerank'
                                      )),
                  base_url            TEXT NOT NULL,
                  api_key_enc         TEXT,
                  is_aether_tunnel    INTEGER NOT NULL DEFAULT 0,
                  extra_headers_json  TEXT NOT NULL DEFAULT '{}',
                  models_json         TEXT NOT NULL DEFAULT '[]',
                  enabled             INTEGER NOT NULL DEFAULT 1,
                  created_at          TEXT NOT NULL,
                  updated_at          TEXT NOT NULL
                )
                """
            )
            await db.conn.execute("DELETE FROM schema_migrations WHERE version >= 14")
            await db.conn.commit()
            await db.conn.execute("PRAGMA foreign_keys = ON")

        # Seed realistic v13 providers + provider_keys + model_routes (primary & fallback)
        await db.execute_write(
            """
            INSERT INTO providers
              (id, name, protocol, base_url, api_key_enc, is_aether_tunnel,
               extra_headers_json, models_json, enabled, created_at, updated_at)
            VALUES
              ('prov_chat', 'Chat Prov', 'openai_chat', 'https://chat.example.test/v1', NULL, 0, '{}', '["m-chat"]', 1, ?, ?),
              ('prov_emb', 'Emb Prov', 'openai_embeddings', 'https://emb.example.test/v1', NULL, 0, '{}', '["m-emb"]', 1, ?, ?)
            """,
            (now, now, now, now),
        )
        await db.execute_write(
            """
            INSERT INTO provider_keys
              (id, provider_id, name, api_key_enc, models_json, sort_order, enabled, created_at, updated_at)
            VALUES
              ('pk_chat_1', 'prov_chat', 'Primary Key', NULL, '["m-chat"]', 0, 1, ?, ?),
              ('pk_emb_1', 'prov_emb', 'Emb Key', NULL, '["m-emb"]', 0, 1, ?, ?)
            """,
            (now, now, now, now),
        )
        await _set_route(
            db,
            purpose="chat_main",
            provider_id="prov_chat",
            provider_key_id="pk_chat_1",
            model_id="m-chat",
            fallback_provider_id="prov_chat",
            fallback_provider_key_id="pk_chat_1",
            fallback_model_id="m-chat-backup",
        )
        await _set_route(
            db,
            purpose="embedding",
            provider_id="prov_emb",
            provider_key_id="pk_emb_1",
            model_id="m-emb",
        )

        # Pre-migration check: legacy v13 CHECK constraint must reject decision protocols
        with pytest.raises(sqlite3.IntegrityError):
            await db.execute_write(
                """
                INSERT INTO providers
                  (id, name, protocol, base_url, created_at, updated_at)
                VALUES ('prov_dec_pre', 'Pre', 'decision_systemone', 'https://dec.example.test', ?, ?)
                """,
                (now, now),
            )

        # Run v13 -> v14 migration twice (must be lossless and idempotent)
        await run_migrations(db)
        await run_migrations(db)

        assert SCHEMA_VERSION == 16
        versions = {int(r["version"]) for r in await db.fetchall("SELECT version FROM schema_migrations")}
        assert versions == set(range(1, SCHEMA_VERSION + 1))

        # Foreign keys must be ON and have zero violations
        fk_enabled_row = await db.fetchone("PRAGMA foreign_keys")
        assert fk_enabled_row is not None and int(fk_enabled_row[0]) == 1
        fk_violations = await db.fetchall("PRAGMA foreign_key_check")
        assert fk_violations == []

        # Legacy providers, provider_keys, and model_routes preserved with zero loss
        provs = {r["id"]: r["protocol"] for r in await db.fetchall("SELECT id, protocol FROM providers")}
        assert provs == {"prov_chat": "openai_chat", "prov_emb": "openai_embeddings"}

        pkeys = {r["id"]: r["provider_id"] for r in await db.fetchall("SELECT id, provider_id FROM provider_keys")}
        assert pkeys == {"pk_chat_1": "prov_chat", "pk_emb_1": "prov_emb"}

        chat_route = await db.fetchone(
            "SELECT provider_id, provider_key_id, model_id, fallback_provider_id, fallback_model_id "
            "FROM model_routes WHERE purpose = 'chat_main'"
        )
        assert chat_route is not None
        assert chat_route["provider_id"] == "prov_chat"
        assert chat_route["provider_key_id"] == "pk_chat_1"
        assert chat_route["fallback_provider_id"] == "prov_chat"
        assert chat_route["fallback_model_id"] == "m-chat-backup"

        # New decision protocols must now insert cleanly
        await db.execute_write(
            """
            INSERT INTO providers (id, name, protocol, base_url, created_at, updated_at)
            VALUES
              ('prov_sys1', 'SysOne', 'decision_systemone', 'https://sys1.example.test/v1', ?, ?),
              ('prov_dgem', 'GemDec', 'decision_gemini', 'https://gem.example.test', ?, ?)
            """,
            (now, now, now, now),
        )
        all_protocols = {r["protocol"] for r in await db.fetchall("SELECT protocol FROM providers")}
        assert {"decision_systemone", "decision_gemini"}.issubset(all_protocols)
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_v10_direct_to_v14_lossless_migration(tmp_path: Path) -> None:
    """Legacy 3-protocol v10 `providers` table upgrades cleanly to 7-protocol v14 in one pass."""
    db_path = tmp_path / "legacy_v10.db"
    db = Database(db_path)
    await db.connect()
    try:
        await run_migrations(db)
        now = utc_now_iso()
        async with db._write_lock:
            await db.conn.execute("PRAGMA foreign_keys = OFF")
            await db.conn.execute("DROP TABLE providers")
            await db.conn.execute(
                """
                CREATE TABLE providers (
                  id                  TEXT PRIMARY KEY,
                  name                TEXT NOT NULL,
                  protocol            TEXT NOT NULL CHECK (protocol IN (
                                        'openai_chat','openai_responses','gemini_native'
                                      )),
                  base_url            TEXT NOT NULL,
                  api_key_enc         TEXT,
                  is_aether_tunnel    INTEGER NOT NULL DEFAULT 0,
                  extra_headers_json  TEXT NOT NULL DEFAULT '{}',
                  models_json         TEXT NOT NULL DEFAULT '[]',
                  enabled             INTEGER NOT NULL DEFAULT 1,
                  created_at          TEXT NOT NULL,
                  updated_at          TEXT NOT NULL
                )
                """
            )
            await db.conn.execute("DELETE FROM schema_migrations WHERE version >= 11")
            await db.conn.commit()
            await db.conn.execute("PRAGMA foreign_keys = ON")

        await db.execute_write(
            """
            INSERT INTO providers (id, name, protocol, base_url, created_at, updated_at)
            VALUES ('p_legacy', 'Legacy', 'openai_chat', 'https://legacy.example.test/v1', ?, ?)
            """,
            (now, now),
        )
        await db.execute_write(
            """
            INSERT INTO provider_keys (id, provider_id, name, created_at, updated_at)
            VALUES ('pk_legacy', 'p_legacy', 'Default', ?, ?)
            """,
            (now, now),
        )

        await run_migrations(db)
        assert await db.fetchall("PRAGMA foreign_key_check") == []
        assert len(await db.fetchall("SELECT id FROM provider_keys WHERE id = 'pk_legacy'")) == 1
        await db.execute_write(
            """
            INSERT INTO providers (id, name, protocol, base_url, created_at, updated_at)
            VALUES ('p_gem_dec', 'GemDec', 'decision_gemini', 'https://gem.example.test', ?, ?)
            """,
            (now, now),
        )
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 2. Endpoint URL Normalization & Anti-Duplication
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("protocol", "base_url", "expected"),
    [
        # decision_systemone
        ("decision_systemone", "https://api.example.test", "https://api.example.test/systemone"),
        ("decision_systemone", "https://api.example.test/", "https://api.example.test/systemone"),
        ("decision_systemone", "https://api.example.test/v1", "https://api.example.test/v1/systemone"),
        ("decision_systemone", "https://api.example.test/v1/", "https://api.example.test/v1/systemone"),
        ("decision_systemone", "https://api.example.test/systemone", "https://api.example.test/systemone"),
        ("decision_systemone", "https://api.example.test/systemone/", "https://api.example.test/systemone"),
        ("decision_systemone", "https://api.example.test/v1/systemone", "https://api.example.test/v1/systemone"),
        ("decision_systemone", "https://api.example.test/v1/systemone/", "https://api.example.test/v1/systemone"),
        (
            "decision_systemone",
            "https://api.example.test/v1?route=a",
            "https://api.example.test/v1/systemone?route=a",
        ),
        # decision_gemini
        (
            "decision_gemini",
            "https://generativelanguage.googleapis.com",
            "https://generativelanguage.googleapis.com/v1beta/decisions",
        ),
        (
            "decision_gemini",
            "https://generativelanguage.googleapis.com/",
            "https://generativelanguage.googleapis.com/v1beta/decisions",
        ),
        (
            "decision_gemini",
            "https://generativelanguage.googleapis.com/v1beta",
            "https://generativelanguage.googleapis.com/v1beta/decisions",
        ),
        (
            "decision_gemini",
            "https://generativelanguage.googleapis.com/v1beta/",
            "https://generativelanguage.googleapis.com/v1beta/decisions",
        ),
        (
            "decision_gemini",
            "https://generativelanguage.googleapis.com/v1beta/decisions",
            "https://generativelanguage.googleapis.com/v1beta/decisions",
        ),
        (
            "decision_gemini",
            "https://generativelanguage.googleapis.com/v1beta/decisions/",
            "https://generativelanguage.googleapis.com/v1beta/decisions",
        ),
        (
            "decision_gemini",
            "https://generativelanguage.googleapis.com/v1beta/decisions:create",
            "https://generativelanguage.googleapis.com/v1beta/decisions:create",
        ),
        (
            "decision_gemini",
            "https://proxy.example.test/gemini",
            "https://proxy.example.test/gemini/v1beta/decisions",
        ),
        (
            "decision_gemini",
            "https://proxy.example.test/gemini/v1beta",
            "https://proxy.example.test/gemini/v1beta/decisions",
        ),
        (
            "decision_gemini",
            "https://generativelanguage.googleapis.com/v1beta/models",
            "https://generativelanguage.googleapis.com/v1beta/decisions",
        ),
        # P2-03: /v1 and /v1/ upgrade to /v1beta/decisions, while explicit /decisions is preserved
        (
            "decision_gemini",
            "https://generativelanguage.googleapis.com/v1",
            "https://generativelanguage.googleapis.com/v1beta/decisions",
        ),
        (
            "decision_gemini",
            "https://generativelanguage.googleapis.com/v1/",
            "https://generativelanguage.googleapis.com/v1beta/decisions",
        ),
        (
            "decision_gemini",
            "https://generativelanguage.googleapis.com/v1/models",
            "https://generativelanguage.googleapis.com/v1beta/decisions",
        ),
        (
            "decision_gemini",
            "https://proxy.example.test/gemini/v1",
            "https://proxy.example.test/gemini/v1beta/decisions",
        ),
        (
            "decision_gemini",
            "https://generativelanguage.googleapis.com/v1/decisions",
            "https://generativelanguage.googleapis.com/v1/decisions",
        ),
    ],
)
def test_build_decision_endpoint_url(protocol: str, base_url: str, expected: str) -> None:
    url = build_decision_endpoint_url(protocol, base_url)
    assert url == expected
    assert "/v1beta/v1beta" not in url
    assert "/systemone/systemone" not in url
    assert "/decisions/decisions" not in url


def test_build_decision_endpoint_url_rejects_invalid_inputs() -> None:
    with pytest.raises(AppError) as exc_proto:
        build_decision_endpoint_url("openai_chat", "https://api.example.test/v1")
    assert exc_proto.value.code == "ERR_UNSUPPORTED_PROTOCOL"

    with pytest.raises(AppError) as exc_empty:
        build_decision_endpoint_url("decision_systemone", "   ")
    assert exc_empty.value.code == "ERR_INVALID_DECISION_REQUEST"


# ---------------------------------------------------------------------------
# 3. Response Parsing & Strict Range Validation
# ---------------------------------------------------------------------------


def test_parse_decision_response_systemone_and_gemini_variants() -> None:
    expected = {
        "q_noul": DecisionQuestion(type="noul", instructions="Should reply?"),
        "q_choice": DecisionQuestion(type="choice", instructions="Who?", criteria={"a": "A", "b": "B"}),
        "q_score": DecisionQuestion(type="score", instructions="Rate relevance"),
    }

    # Gemini Decisions format (omits `type`, uses `usageMetadata`)
    raw_gemini = {
        "answers": {
            "q_noul": {"noul": 1.0000001, "confidence": -1e-8},  # tiny epsilon clamped cleanly
            "q_choice": {"choice": "a", "probabilities": [0.85, 0.15], "confidence": 0.85},
            "q_score": {"score": 4.25},
        },
        "usageMetadata": {
            "promptTokenCount": 145,
            "candidatesTokenCount": 0,
            "totalTokenCount": 145,
        },
    }
    answers, usage = parse_decision_response(raw_gemini, expected)
    assert answers["q_noul"] == DecisionAnswer(type="noul", noul=1.0, confidence=0.0)
    assert answers["q_choice"] == DecisionAnswer(
        type="choice", choice="a", probabilities=[0.85, 0.15], confidence=0.85
    )
    assert answers["q_score"] == DecisionAnswer(type="score", score=4.25)
    assert usage["input_tokens"] == 145
    assert usage["output_tokens"] == 0
    assert usage["total_tokens"] == 145


@pytest.mark.parametrize(
    "bad_payload",
    [
        "not-a-dict",
        {},
        {"answers": []},
        {"answers": {}},
        {"error": {"message": "upstream failure"}},
        {"answers": {"other_q": {"type": "noul", "noul": 0.5}}},
        {"answers": {"q1": "not-an-object"}},
        {"answers": {"q1": {"type": "noul", "noul": 1.5}}},
        {"answers": {"q1": {"type": "noul", "noul": -0.2}}},
        {"answers": {"q1": {"type": "noul", "noul": True}}},
        {"answers": {"q1": {"type": "noul", "noul": float("nan")}}},
        {"answers": {"q1": {"type": "noul"}}},
    ],
)
def test_parse_decision_response_rejects_malformed_payloads(bad_payload: Any) -> None:
    expected = {"q1": DecisionQuestion(type="noul", instructions="Check")}
    with pytest.raises(AppError) as exc:
        parse_decision_response(bad_payload, expected)
    assert exc.value.code == "ERR_DECISION_PARSE_ERROR"


# ---------------------------------------------------------------------------
# 4. SystemOne / Jev Wire Request & Trace Redaction [STUB HTTP]
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_decide_systemone_request_parse_and_trace_redaction(tmp_path: Path) -> None:
    db, settings, secrets = await _setup_db_and_secrets(tmp_path)
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(
            {
                "method": request.method,
                "url": str(request.url),
                "headers": dict(request.headers),
                "body": json.loads(request.content.decode("utf-8")),
            }
        )
        return httpx.Response(
            200,
            json={
                "model": "jev-latest",
                "answers": {
                    "primary_speaker": {
                        "type": "choice",
                        "choice": "char_alpha",
                        "probabilities": {"char_alpha": 0.88, "char_beta": 0.12},
                        "confidence": 0.88,
                    },
                    "allow_followup": {
                        "type": "noul",
                        "noul": 0.74,
                        "confidence": 0.74,
                    },
                },
                "usage": {"input_tokens": 182, "output_tokens": 0},
            },
        )

    transport = httpx.MockTransport(handler)  # [STUB] external decision HTTP endpoint
    async with httpx.AsyncClient(transport=transport) as stub_http:
        try:
            key_id = await _insert_provider(
                db,
                secrets,
                provider_id="prov_sys1",
                name="SystemOne Stub",
                protocol="decision_systemone",
                base_url="https://sys1.example.test/v1",
                api_key="sk-test-secret-sys1-xyz",
                models=["jev-latest"],
                extra_headers={"X-Custom-Header": "decision-v1"},
            )
            await _set_route(
                db,
                purpose="air_judge_a",
                provider_id="prov_sys1",
                provider_key_id=key_id,
                model_id="jev-latest",
            )

            wi = WireInspector(db, settings)
            client = DecisionClient(db, settings, wire_inspector=wi, http_client=stub_http)
            raw_state = "  Room: Living Room\nUser: Hey everyone!  "
            result = await client.decide(
                purpose="air_judge_a",
                state=raw_state,
                questions={
                    "primary_speaker": DecisionQuestion(
                        type="choice",
                        instructions="Pick primary speaker",
                        criteria={"char_alpha": "Alpha", "char_beta": "Beta"},
                    ),
                    "allow_followup": DecisionQuestion(
                        type="noul",
                        instructions="Will a companion naturally chime in?",
                    ),
                },
                manifest={"room_id": "room_living"},
            )

            assert isinstance(result, DecisionResult)
            assert result.provider_id == "prov_sys1"
            assert result.model_id == "jev-latest"
            assert result.protocol == "decision_systemone"
            assert result.trace_id.startswith("tr_")
            assert result.usage["input_tokens"] == 182
            assert result.usage["output_tokens"] == 0
            assert result.answers["primary_speaker"].choice == "char_alpha"
            assert result.answers["primary_speaker"].probabilities == {"char_alpha": 0.88, "char_beta": 0.12}
            assert result.answers["allow_followup"].noul == pytest.approx(0.74)

            assert len(captured) == 1
            req = captured[0]
            assert req["method"] == "POST"
            assert req["url"] == "https://sys1.example.test/v1/systemone"
            assert req["headers"]["authorization"] == "Bearer sk-test-secret-sys1-xyz"
            assert req["headers"]["x-custom-header"] == "decision-v1"
            assert req["body"]["model"] == "jev-latest"
            assert req["body"]["state"] == raw_state  # verbatim, never stripped
            assert "input" not in req["body"]
            assert "criteria" not in req["body"]["questions"]["allow_followup"]

            trace = await wi.get_trace(result.trace_id)
            assert trace is not None
            assert trace["status"] == "ok"
            assert trace["purpose"] == "air_judge_a"
            assert trace["wire_request"]["headers"]["Authorization"] == "[REDACTED]"
            assert "sk-test-secret-sys1-xyz" not in json.dumps(trace)
        finally:
            await db.close()


# ---------------------------------------------------------------------------
# 5. Gemini Decisions Wire Request & Usage Parsing [STUB HTTP]
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_decide_gemini_request_and_response(tmp_path: Path) -> None:
    db, settings, secrets = await _setup_db_and_secrets(tmp_path)
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(
            {
                "url": str(request.url),
                "headers": dict(request.headers),
                "body": json.loads(request.content.decode("utf-8")),
            }
        )
        return httpx.Response(
            200,
            json={
                "answers": {
                    "should_followup": {"noul": 0.81, "confidence": 0.81},
                    "next_speaker": {
                        "choice": "char_beta",
                        "probabilities": {"char_beta": 0.79, "STOP": 0.21},
                    },
                },
                "usage": {"initialInputTokens": 210, "totalInputTokens": 255},
            },
        )

    transport = httpx.MockTransport(handler)  # [STUB] external Gemini Decisions endpoint
    async with httpx.AsyncClient(transport=transport) as stub_http:
        try:
            key_id = await _insert_provider(
                db,
                secrets,
                provider_id="prov_gem_dec",
                name="Gemini Decisions Stub",
                protocol="decision_gemini",
                base_url="https://gem-dec.example.test/v1beta",
                api_key="AIzaTestFakeGeminiKey000",
                models=["models/gemini-2.5-decider"],
            )
            await _set_route(
                db,
                purpose="air_judge_b",
                provider_id="prov_gem_dec",
                provider_key_id=key_id,
                model_id="models/gemini-2.5-decider",
            )

            client = DecisionClient(db, settings, http_client=stub_http)
            result = await client.decide(
                purpose="air_judge_b",
                state="Alpha just joked about coffee.",
                questions={
                    "should_followup": DecisionQuestion(type="noul", instructions="Follow up?"),
                    "next_speaker": {
                        "type": "choice",
                        "instructions": "Who speaks next?",
                        "criteria": {"char_beta": "Beta", "STOP": "Stop"},
                    },
                },
            )

            assert result.protocol == "decision_gemini"
            assert result.answers["should_followup"].type == "noul"
            assert result.answers["should_followup"].noul == pytest.approx(0.81)
            assert result.answers["next_speaker"].type == "choice"
            assert result.answers["next_speaker"].choice == "char_beta"
            assert result.usage == {
                "input_tokens": 255,
                "output_tokens": 0,
                "total_tokens": 255,
            }
            assert "initialInputTokens" not in result.usage
            assert "totalInputTokens" not in result.usage

            assert len(captured) == 1
            req = captured[0]
            assert req["url"] == "https://gem-dec.example.test/v1beta/decisions"
            assert req["headers"]["x-goog-api-key"] == "AIzaTestFakeGeminiKey000"
            assert "authorization" not in req["headers"]
            assert req["body"]["model"] == "gemini-2.5-decider"
            assert req["body"]["input"] == "Alpha just joked about coffee."
            assert "state" not in req["body"]

            trace = await client.wire_inspector.get_trace(result.trace_id)
            assert trace is not None
            assert trace["wire_request"]["headers"]["x-goog-api-key"] == "[REDACTED]"
            assert "AIzaTestFakeGeminiKey000" not in json.dumps(trace)
        finally:
            await db.close()


# ---------------------------------------------------------------------------
# 6. Protocol Isolation (Reject Chat Protocol, Never Fall Back to utility_default)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_resolve_decision_route_rejects_chat_protocol_and_never_falls_back_to_utility_default(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    db, settings, secrets = await _setup_db_and_secrets(tmp_path)
    called_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal called_count
        called_count += 1
        return httpx.Response(200, json={})

    transport = httpx.MockTransport(handler)  # [STUB]
    async with httpx.AsyncClient(transport=transport) as stub_http:
        try:
            chat_key = await _insert_provider(
                db,
                secrets,
                provider_id="prov_chat_only",
                name="Regular Chat",
                protocol="openai_chat",
                base_url="https://chat.example.test/v1",
                models=["gpt-chat-test"],
            )
            dec_key = await _insert_provider(
                db,
                secrets,
                provider_id="prov_dec_disabled",
                name="Disabled Decision",
                protocol="decision_systemone",
                base_url="https://disabled.example.test/v1",
                models=["jev-latest"],
                enabled=0,
            )
            valid_dec_key = await _insert_provider(
                db,
                secrets,
                provider_id="prov_dec_valid",
                name="Valid Decision",
                protocol="decision_systemone",
                base_url="https://valid.example.test/v1",
                models=["jev-latest"],
                enabled=1,
            )

            # Even if utility_default has a valid provider, air_judge_* MUST NOT inherit it.
            await _set_route(
                db,
                purpose="utility_default",
                provider_id="prov_dec_valid",
                provider_key_id=valid_dec_key,
                model_id="jev-latest",
            )
            # air_judge_a bound to regular openai_chat -> must return None with INFO log
            await _set_route(
                db,
                purpose="air_judge_a",
                provider_id="prov_chat_only",
                provider_key_id=chat_key,
                model_id="gpt-chat-test",
            )
            # air_judge_b unconfigured -> must return None (no utility_default fallback)
            await _set_route(db, purpose="air_judge_b", provider_id=None, model_id=None)

            client = DecisionClient(db, settings, http_client=stub_http)
            with caplog.at_level(logging.INFO, logger="app.llm.decision_client"):
                route_a = await client.resolve_decision_route("air_judge_a")
                route_b = await client.resolve_decision_route("air_judge_b")

            assert route_a is None
            assert route_b is None
            assert any("non-decision protocol" in rec.message for rec in caplog.records)
            assert any("unconfigured" in rec.message for rec in caplog.records)

            # Disabled decision provider must also return None
            await _set_route(
                db,
                purpose="air_judge_a",
                provider_id="prov_dec_disabled",
                provider_key_id=dec_key,
                model_id="jev-latest",
            )
            assert await client.resolve_decision_route("air_judge_a") is None

            # decide() must raise ERR_DECISION_ROUTE_UNCONFIGURED without sending HTTP
            with pytest.raises(AppError) as exc:
                await client.decide(
                    purpose="air_judge_a",
                    state="Test state",
                    questions={"q1": DecisionQuestion(type="noul", instructions="Test?")},
                )
            assert exc.value.code == "ERR_DECISION_ROUTE_UNCONFIGURED"
            assert called_count == 0
        finally:
            await db.close()


# ---------------------------------------------------------------------------
# 7. Primary 503 -> Fallback Auto-Switch & 4xx No-Retry Policy [STUB HTTP]
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_decide_fallback_on_503_and_no_retry_on_401(tmp_path: Path) -> None:
    db, settings, secrets = await _setup_db_and_secrets(tmp_path)
    primary_status = 503
    urls_called: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url_str = str(request.url)
        urls_called.append(url_str)
        if "primary.example.test" in url_str:
            return httpx.Response(primary_status, json={"error": {"message": f"HTTP {primary_status} error"}})
        return httpx.Response(
            200,
            json={
                "answers": {"q_yes": {"noul": 0.91}},
                "usage": {"initialInputTokens": 80, "totalInputTokens": 90},
            },
        )

    transport = httpx.MockTransport(handler)  # [STUB]
    async with httpx.AsyncClient(transport=transport) as stub_http:
        try:
            k1 = await _insert_provider(
                db,
                secrets,
                provider_id="prov_primary",
                name="Primary SysOne",
                protocol="decision_systemone",
                base_url="https://primary.example.test/v1",
                models=["jev-primary"],
            )
            k2 = await _insert_provider(
                db,
                secrets,
                provider_id="prov_fallback",
                name="Fallback GemDec",
                protocol="decision_gemini",
                base_url="https://fallback.example.test",
                models=["gemini-dec-fb"],
            )
            await _set_route(
                db,
                purpose="air_judge_a",
                provider_id="prov_primary",
                provider_key_id=k1,
                model_id="jev-primary",
                fallback_provider_id="prov_fallback",
                fallback_provider_key_id=k2,
                fallback_model_id="gemini-dec-fb",
            )

            wi = WireInspector(db, settings)
            client = DecisionClient(db, settings, wire_inspector=wi, http_client=stub_http)

            # Case A: 503 on primary -> switches once to fallback and succeeds
            res = await client.decide(
                purpose="air_judge_a",
                state="Test state",
                questions={"q_yes": DecisionQuestion(type="noul", instructions="Proceed?")},
            )
            assert res.provider_id == "prov_fallback"
            assert res.model_id == "gemini-dec-fb"
            assert res.protocol == "decision_gemini"
            assert res.answers["q_yes"].noul == pytest.approx(0.91)
            assert urls_called == [
                "https://primary.example.test/v1/systemone",
                "https://fallback.example.test/v1beta/decisions",
            ]

            traces = await wi.list_traces(purpose="air_judge_a", limit=10)
            assert len(traces) == 2
            statuses = {t["provider_id"]: t["status"] for t in traces}
            assert statuses == {"prov_primary": "error", "prov_fallback": "ok"}
            fb_trace = next(t for t in traces if t["provider_id"] == "prov_fallback")
            assert fb_trace["response_meta"]["fallback_used"] is True

            # Case B: 401 on primary -> MUST NOT fall back
            urls_called.clear()
            primary_status = 401
            with pytest.raises(AppError) as exc_401:
                await client.decide(
                    purpose="air_judge_a",
                    state="Test state",
                    questions={"q_yes": DecisionQuestion(type="noul", instructions="Proceed?")},
                )
            assert exc_401.value.code == "ERR_DECISION_UPSTREAM_HTTP"
            assert exc_401.value.status_code == 401
            assert urls_called == ["https://primary.example.test/v1/systemone"]

            # Case B2: allow_fallback=False prevents fallback even on 503
            urls_called.clear()
            primary_status = 503
            with pytest.raises(AppError) as exc_no_fb:
                await client.decide(
                    purpose="air_judge_a",
                    state="Test state",
                    questions={"q_yes": DecisionQuestion(type="noul", instructions="Proceed?")},
                    allow_fallback=False,
                )
            assert exc_no_fb.value.code == "ERR_DECISION_UPSTREAM_HTTP"
            assert urls_called == ["https://primary.example.test/v1/systemone"]

            # Case C: non-decision fallback protocol is ignored at route resolution
            chat_k = await _insert_provider(
                db,
                secrets,
                provider_id="prov_chat_fb",
                name="Chat FB",
                protocol="openai_chat",
                base_url="https://chat-fb.example.test/v1",
                models=["chat-m"],
            )
            await _set_route(
                db,
                purpose="air_judge_a",
                provider_id="prov_primary",
                provider_key_id=k1,
                model_id="jev-primary",
                fallback_provider_id="prov_chat_fb",
                fallback_provider_key_id=chat_k,
                fallback_model_id="chat-m",
            )
            resolved = await client.resolve_decision_route("air_judge_a")
            assert resolved is not None
            assert resolved["fallback"] is None
        finally:
            await db.close()


# ---------------------------------------------------------------------------
# 8. Cooperative cancel_event Cancellation [STUB HTTP]
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_decide_cancel_event_aborts_immediately_and_records_trace(tmp_path: Path) -> None:
    db, settings, secrets = await _setup_db_and_secrets(tmp_path)
    request_started = asyncio.Event()
    calls = 0

    async def slow_handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        request_started.set()
        await asyncio.sleep(5.0)
        return httpx.Response(200, json={"answers": {"q1": {"type": "noul", "noul": 0.5}}})

    transport = httpx.MockTransport(slow_handler)  # [STUB]
    async with httpx.AsyncClient(transport=transport) as stub_http:
        try:
            k1 = await _insert_provider(
                db,
                secrets,
                provider_id="prov_slow",
                name="Slow Decision",
                protocol="decision_systemone",
                base_url="https://slow.example.test/v1",
                models=["jev-slow"],
            )
            await _set_route(
                db,
                purpose="air_judge_a",
                provider_id="prov_slow",
                provider_key_id=k1,
                model_id="jev-slow",
            )

            wi = WireInspector(db, settings)
            client = DecisionClient(db, settings, wire_inspector=wi, http_client=stub_http)

            # Pre-set cancel_event: cancels before issuing any HTTP call
            preset_cancel = asyncio.Event()
            preset_cancel.set()
            with pytest.raises(asyncio.CancelledError):
                await client.decide(
                    purpose="air_judge_a",
                    state="State",
                    questions={"q1": DecisionQuestion(type="noul", instructions="Go?")},
                    cancel_event=preset_cancel,
                )
            assert calls == 0

            # In-flight cancel_event: aborts within milliseconds and writes aborted trace
            live_cancel = asyncio.Event()

            async def trigger_cancel() -> None:
                await request_started.wait()
                await asyncio.sleep(0.03)
                live_cancel.set()

            trigger_task = asyncio.create_task(trigger_cancel())
            t0 = time.monotonic()
            with pytest.raises(asyncio.CancelledError):
                await client.decide(
                    purpose="air_judge_a",
                    state="State",
                    questions={"q1": DecisionQuestion(type="noul", instructions="Go?")},
                    timeout_s=5.0,
                    cancel_event=live_cancel,
                )
            elapsed = time.monotonic() - t0
            await trigger_task

            assert calls == 1
            assert elapsed < 1.0
            traces = await wi.list_traces(purpose="air_judge_a", limit=5)
            assert len(traces) == 1
            assert traces[0]["status"] == "aborted"
        finally:
            await db.close()


# ---------------------------------------------------------------------------
# 9. PoolTimeout Single-Retry Pool Self-Healing & aclose() [STUB HTTP]
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_owned_pool_recycles_once_on_pool_timeout(tmp_path: Path) -> None:
    db, settings, secrets = await _setup_db_and_secrets(tmp_path)
    created_clients: list[httpx.AsyncClient] = []

    def factory() -> httpx.AsyncClient:
        idx = len(created_clients)
        if idx == 0:
            def fail_pool(_req: httpx.Request) -> httpx.Response:
                raise httpx.PoolTimeout("pool exhausted [STUB]")

            client_obj = httpx.AsyncClient(transport=httpx.MockTransport(fail_pool))
        else:
            def ok_handler(_req: httpx.Request) -> httpx.Response:
                return httpx.Response(
                    200,
                    json={"answers": {"q1": {"type": "noul", "noul": 0.66}}, "usage": {"input_tokens": 12, "output_tokens": 0}},
                )

            client_obj = httpx.AsyncClient(transport=httpx.MockTransport(ok_handler))
        created_clients.append(client_obj)
        return client_obj

    client = DecisionClient(db, settings, http_client_factory=factory)
    try:
        k1 = await _insert_provider(
            db,
            secrets,
            provider_id="prov_pool",
            name="Pool Test",
            protocol="decision_systemone",
            base_url="https://pool.example.test/v1",
            models=["jev-pool"],
        )
        await _set_route(
            db,
            purpose="air_judge_a",
            provider_id="prov_pool",
            provider_key_id=k1,
            model_id="jev-pool",
        )

        res = await client.decide(
            purpose="air_judge_a",
            state="State",
            questions={"q1": DecisionQuestion(type="noul", instructions="Check")},
        )
        assert res.answers["q1"].noul == pytest.approx(0.66)
        assert len(created_clients) == 2
        assert created_clients[0].is_closed is True
        assert created_clients[1].is_closed is False
    finally:
        await client.aclose()
        assert created_clients[-1].is_closed is True
        await db.close()


# ---------------------------------------------------------------------------
# 10. test_decision Connectivity Probe (Success, 401, 404, Non-Decision) [STUB HTTP]
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_test_decision_success_and_error_structures(tmp_path: Path) -> None:
    db, settings, secrets = await _setup_db_and_secrets(tmp_path)
    mode_status = 200

    def handler(request: httpx.Request) -> httpx.Response:
        if mode_status != 200:
            return httpx.Response(mode_status, json={"error": {"message": f"upstream {mode_status}"}})
        return httpx.Response(
            200,
            json={
                "answers": {
                    "check_choice": {
                        "type": "choice",
                        "choice": "yes",
                        "probabilities": {"yes": 0.92, "no": 0.08},
                        "confidence": 0.92,
                    },
                    "check_noul": {
                        "type": "noul",
                        "noul": 0.95,
                        "confidence": 0.95,
                    },
                },
                "usage": {"input_tokens": 42, "output_tokens": 0},
            },
        )

    transport = httpx.MockTransport(handler)  # [STUB]
    async with httpx.AsyncClient(transport=transport) as stub_http:
        try:
            sys_key = await _insert_provider(
                db,
                secrets,
                provider_id="prov_test_sys",
                name="SysOne Test",
                protocol="decision_systemone",
                base_url="https://probe.example.test/v1?api_key=secret-query-token",
                models=["jev-latest"],
            )
            await _insert_provider(
                db,
                secrets,
                provider_id="prov_test_chat",
                name="Chat Prov",
                protocol="openai_chat",
                base_url="https://chat.example.test/v1",
                models=["gpt-chat"],
            )

            wi = WireInspector(db, settings)
            client = DecisionClient(db, settings, wire_inspector=wi, http_client=stub_http)

            # 1) Success case
            ok_res = await client.test_decision(
                provider_id="prov_test_sys",
                model_id="jev-latest",
                provider_key_id=sys_key,
            )
            assert ok_res["ok"] is True
            assert ok_res["mode"] == "decision"
            assert ok_res["protocol"] == "decision_systemone"
            assert ok_res["provider_id"] == "prov_test_sys"
            assert ok_res["key_id"] == sys_key
            assert ok_res["model_id"] == "jev-latest"
            assert ok_res["status_code"] == 200
            assert ok_res["latency_ms"] >= 0
            assert ok_res["reply_preview"] == "choice=yes (p=0.92), noul=0.95"
            assert ok_res["error"] is None
            assert ok_res["message"] and "已连通" in ok_res["message"]
            assert ok_res["endpoint_url"] == "https://probe.example.test/v1/systemone?api_key=[REDACTED]"
            assert "secret-query-token" not in str(ok_res["endpoint_url"])
            # Connectivity probe must be trace-free
            assert await wi.list_traces(limit=10) == []

            # 2) Upstream HTTP 401 failure
            mode_status = 401
            res_401 = await client.test_decision(
                provider_id="prov_test_sys",
                model_id="jev-latest",
            )
            assert res_401["ok"] is False
            assert res_401["mode"] == "decision"
            assert res_401["protocol"] == "decision_systemone"
            assert res_401["status_code"] == 401
            assert res_401["reply_preview"] is None
            assert res_401["error"] and "401" in res_401["error"]

            # 3) Upstream HTTP 404 failure
            mode_status = 404
            res_404 = await client.test_decision(
                provider_id="prov_test_sys",
                model_id="jev-missing",
            )
            assert res_404["ok"] is False
            assert res_404["status_code"] == 404
            assert res_404["error"] and "404" in res_404["error"]

            # 4) Missing provider
            res_missing = await client.test_decision(
                provider_id="prov_nonexistent",
                model_id="jev-latest",
            )
            assert res_missing["ok"] is False
            assert res_missing["mode"] == "decision"
            assert res_missing["status_code"] == 404
            assert res_missing["error"]

            # 5) Non-decision protocol rejected before HTTP
            res_chat = await client.test_decision(
                provider_id="prov_test_chat",
                model_id="gpt-chat",
            )
            assert res_chat["ok"] is False
            assert res_chat["protocol"] == "openai_chat"
            assert res_chat["status_code"] is None
            assert res_chat["error"] and "不支持决策连通测试" in res_chat["error"]

            # 6) Success case on decision_gemini (verifies x-goog-api-key + /v1beta/decisions)
            mode_status = 200
            gem_key = await _insert_provider(
                db,
                secrets,
                provider_id="prov_test_gem",
                name="GemDec Test",
                protocol="decision_gemini",
                base_url="https://gem-probe.example.test",
                models=["gemini-decider-v1"],
            )
            res_gem = await client.test_decision(
                provider_id="prov_test_gem",
                model_id="gemini-decider-v1",
                provider_key_id=gem_key,
            )
            assert res_gem["ok"] is True
            assert res_gem["mode"] == "decision"
            assert res_gem["protocol"] == "decision_gemini"
            assert res_gem["endpoint_url"] == "https://gem-probe.example.test/v1beta/decisions"
            assert res_gem["reply_preview"] == "choice=yes (p=0.92), noul=0.95"
        finally:
            await db.close()


def test_public_constants_contract() -> None:
    assert DECISION_PROTOCOLS == frozenset({"decision_systemone", "decision_gemini"})
    assert DECISION_PURPOSES == frozenset({"decision_default", "air_judge_a", "air_judge_b"})
    assert DEFAULT_DECISION_TIMEOUT_S == 6.0


# ---------------------------------------------------------------------------
# 11. P1-01: URL Userinfo, Echoed-Secret Redaction & Strict Usage Allowlist
# ---------------------------------------------------------------------------


def test_redact_url_secrets_masks_userinfo_and_query_params() -> None:
    assert redact_url_secrets("https://u:pass123@api.test/v1") == "https://***@api.test/v1"
    assert (
        redact_url_secrets("https://u:pass123@api.test/v1/systemone?api_key=tok999&mode=fast")
        == "https://***@api.test/v1/systemone?api_key=[REDACTED]&mode=fast"
    )
    assert (
        redact_url_secrets("https://u:p@ss123@api.test:8443/v1")
        == "https://***@api.test:8443/v1"
    )
    assert (
        redact_url_secrets("https://api.test/v1/@keep-path/items")
        == "https://api.test/v1/@keep-path/items"
    )


@pytest.mark.asyncio
async def test_p1_01_echoed_api_key_and_url_userinfo_never_leak_into_errors_traces_or_logs(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    db, settings, secrets = await _setup_db_and_secrets(tmp_path)
    opaque_key = "opaque+secret/key=778899"
    encoded_key = quote(opaque_key, safe="")
    mode = {"case": "http_401"}

    def handler(request: httpx.Request) -> httpx.Response:
        if mode["case"] == "http_401":
            return httpx.Response(
                401,
                json={
                    "error": {
                        "message": (
                            f"Unauthorized: Bearer {opaque_key} "
                            f"(encoded={encoded_key}, x-goog-api-key: {opaque_key}) "
                            "at https://u:pass123@api.test/v1/systemone (pwd pass123)"
                        )
                    }
                },
            )
        if mode["case"] == "bad_num_echo":
            return httpx.Response(
                200,
                json={
                    "answers": {
                        "q1": {"type": "noul", "noul": f"invalid-{opaque_key}-pass123"},
                    }
                },
            )
        if mode["case"] == "ok_extra_usage":
            return httpx.Response(
                200,
                json={
                    "answers": {"q1": {"type": "noul", "noul": 0.72}},
                    "usage": {
                        "input_tokens": 64,
                        "output_tokens": 0,
                        "debug_echo": opaque_key,
                        "raw_note": "pass123",
                    },
                    "usageMetadata": {
                        "promptTokenCount": 64,
                        "candidatesTokenCount": 0,
                        "totalTokenCount": 64,
                        "unexpected_secret": opaque_key,
                    },
                },
            )
        return httpx.Response(500, text=f"boom {opaque_key} pass123")

    transport = httpx.MockTransport(handler)  # [STUB]
    async with httpx.AsyncClient(transport=transport) as stub_http:
        try:
            key_id = await _insert_provider(
                db,
                secrets,
                provider_id="prov_leak_check",
                name="Leak Check Prov",
                protocol="decision_systemone",
                base_url="https://u:pass123@api.test/v1?token=querytok999",
                api_key=opaque_key,
                models=["jev-latest"],
            )
            await _set_route(
                db,
                purpose="air_judge_a",
                provider_id="prov_leak_check",
                provider_key_id=key_id,
                model_id="jev-latest",
            )

            wi = WireInspector(db, settings)
            client = DecisionClient(db, settings, wire_inspector=wi, http_client=stub_http)

            # 1) test_decision on 401 echoing key + URL userinfo
            caplog.clear()
            with caplog.at_level(logging.DEBUG, logger="app.llm.decision_client"):
                td = await client.test_decision(
                    provider_id="prov_leak_check",
                    model_id="jev-latest",
                    provider_key_id=key_id,
                )
            assert td["ok"] is False
            assert td["status_code"] == 401
            assert td["endpoint_url"] == "https://***@api.test/v1/systemone?token=[REDACTED]"
            for leaked in (opaque_key, encoded_key, "pass123", "querytok999"):
                assert leaked not in str(td["error"])
                assert leaked not in str(td["endpoint_url"])
                assert leaked not in caplog.text

            # 2) decide() on 401 echoing key + URL userinfo -> check AppError & persisted trace
            caplog.clear()
            with caplog.at_level(logging.DEBUG, logger="app.llm.decision_client"):
                with pytest.raises(AppError) as exc_401:
                    await client.decide(
                        purpose="air_judge_a",
                        state="Check leak safety",
                        questions={"q1": DecisionQuestion(type="noul", instructions="Reply?")},
                    )
            assert exc_401.value.code == "ERR_DECISION_UPSTREAM_HTTP"
            trace_401 = await wi.get_trace(exc_401.value.detail["trace_id"])
            assert trace_401 is not None
            trace_401_dump = json.dumps(trace_401, ensure_ascii=False)
            assert trace_401["wire_request"]["url"] == "https://***@api.test/v1/systemone?token=[REDACTED]"
            for leaked in (opaque_key, encoded_key, "pass123", "querytok999"):
                assert leaked not in exc_401.value.message
                assert leaked not in trace_401_dump
                assert leaked not in caplog.text

            # 3) Malformed numeric field echoing key -> redacted in error & trace
            mode["case"] = "bad_num_echo"
            with pytest.raises(AppError) as exc_parse:
                await client.decide(
                    purpose="air_judge_a",
                    state="Check parse leak",
                    questions={"q1": DecisionQuestion(type="noul", instructions="Reply?")},
                )
            assert exc_parse.value.code == "ERR_DECISION_PARSE_ERROR"
            traces = await wi.list_traces(purpose="air_judge_a", limit=5)
            latest_dump = json.dumps(traces[0], ensure_ascii=False)
            for leaked in (opaque_key, "pass123"):
                assert leaked not in exc_parse.value.message
                assert leaked not in latest_dump

            # 4) Usage allowlist strips unknown upstream fields (including secrets)
            mode["case"] = "ok_extra_usage"
            ok_res = await client.decide(
                purpose="air_judge_a",
                state="Check usage allowlist",
                questions={"q1": DecisionQuestion(type="noul", instructions="Reply?")},
            )
            assert ok_res.usage == {"input_tokens": 64, "output_tokens": 0, "total_tokens": 64}
            ok_trace = await wi.get_trace(ok_res.trace_id)
            assert ok_trace is not None
            assert ok_trace["response_meta"]["usage"] == {
                "input_tokens": 64,
                "output_tokens": 0,
                "total_tokens": 64,
            }
            ok_trace_dump = json.dumps(ok_trace, ensure_ascii=False)
            for leaked in (opaque_key, "pass123", "debug_echo", "unexpected_secret"):
                assert leaked not in ok_trace_dump

            # 5) Standalone _redact_diagnostic_text masks sk-*, Bearer, and sensitive headers
            sanitized = _redact_diagnostic_text(
                "Authorization: Bearer tok_abc123456 x-api-key=mykey999 sk-live-1234567890"
            )
            for leaked in ("tok_abc123456", "mykey999", "sk-live-1234567890"):
                assert leaked not in sanitized
        finally:
            await db.close()


# ---------------------------------------------------------------------------
# 12. P1-03: Migration Cancellation & Commit-Failure Rollback + PRAGMA FK Verify
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p1_03_rebuild_providers_cancellation_and_commit_failure_restore_fk(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "cancel_v13.db"
    db = Database(db_path)
    await db.connect()
    try:
        await run_migrations(db)
        now = utc_now_iso()

        # Downgrade `providers` table to legacy v13 DDL (5 protocols)
        async with db._write_lock:
            await db.conn.execute("PRAGMA foreign_keys = OFF")
            await db.conn.execute("DROP TABLE providers")
            await db.conn.execute(
                """
                CREATE TABLE providers (
                  id                  TEXT PRIMARY KEY,
                  name                TEXT NOT NULL,
                  protocol            TEXT NOT NULL CHECK (protocol IN (
                                        'openai_chat','openai_responses','gemini_native',
                                        'openai_embeddings','openai_rerank'
                                      )),
                  base_url            TEXT NOT NULL,
                  api_key_enc         TEXT,
                  is_aether_tunnel    INTEGER NOT NULL DEFAULT 0,
                  extra_headers_json  TEXT NOT NULL DEFAULT '{}',
                  models_json         TEXT NOT NULL DEFAULT '[]',
                  enabled             INTEGER NOT NULL DEFAULT 1,
                  created_at          TEXT NOT NULL,
                  updated_at          TEXT NOT NULL
                )
                """
            )
            await db.conn.execute("DELETE FROM schema_migrations WHERE version >= 14")
            await db.conn.commit()
            await db.conn.execute("PRAGMA foreign_keys = ON")

        await db.execute_write(
            """
            INSERT INTO providers (id, name, protocol, base_url, created_at, updated_at)
            VALUES ('prov_keep', 'Keep Prov', 'openai_chat', 'https://keep.example.test/v1', ?, ?)
            """,
            (now, now),
        )
        await db.execute_write(
            """
            INSERT INTO provider_keys (id, provider_id, name, created_at, updated_at)
            VALUES ('pk_keep', 'prov_keep', 'Default', ?, ?)
            """,
            (now, now),
        )
        await _set_route(
            db,
            purpose="chat_main",
            provider_id="prov_keep",
            provider_key_id="pk_keep",
            model_id="m-keep",
        )

        class _FaultInjectingConn:
            def __init__(self, real_conn: Any, *, trigger_substr: str, exc_to_raise: BaseException) -> None:
                self._real = real_conn
                self._trigger = trigger_substr
                self._exc = exc_to_raise
                self.triggered = False

            @property
            def in_transaction(self) -> bool:
                return bool(self._real.in_transaction)

            async def rollback(self) -> Any:
                return await self._real.rollback()

            def execute(self, sql: str, *args: Any, **kwargs: Any) -> Any:
                if not self.triggered and self._trigger in sql:
                    self.triggered = True

                    async def _run_then_fail() -> Any:
                        # Execute the rename inside the transaction, then raise CancelledError/error
                        if self._trigger != "COMMIT":
                            await self._real.execute(sql, *args, **kwargs)
                        raise self._exc

                    return _run_then_fail()
                return self._real.execute(sql, *args, **kwargs)

        # Case A: asyncio.CancelledError immediately after ALTER TABLE ... RENAME TO providers
        cancel_conn = _FaultInjectingConn(
            db.conn,
            trigger_substr="RENAME TO providers",
            exc_to_raise=asyncio.CancelledError("injected cancellation after rename"),
        )
        with pytest.raises(asyncio.CancelledError):
            await _rebuild_providers_for_v14(cancel_conn)
        assert cancel_conn.triggered is True
        assert db.conn.in_transaction is False
        fk_row = await db.fetchone("PRAGMA foreign_keys")
        assert fk_row is not None and int(fk_row[0]) == 1
        assert await db.fetchall("PRAGMA foreign_key_check") == []
        # Rolled back cleanly: original provider & child key preserved
        assert len(await db.fetchall("SELECT id FROM providers WHERE id = 'prov_keep'")) == 1
        assert len(await db.fetchall("SELECT id FROM provider_keys WHERE id = 'pk_keep'")) == 1

        # Case B: Failure on COMMIT rolls back cleanly and restores PRAGMA foreign_keys = 1
        commit_fail_conn = _FaultInjectingConn(
            db.conn,
            trigger_substr="COMMIT",
            exc_to_raise=sqlite3.OperationalError("simulated commit I/O error"),
        )
        with pytest.raises(sqlite3.OperationalError):
            await _rebuild_providers_for_v14(commit_fail_conn)
        assert commit_fail_conn.triggered is True
        assert db.conn.in_transaction is False
        fk_row2 = await db.fetchone("PRAGMA foreign_keys")
        assert fk_row2 is not None and int(fk_row2[0]) == 1
        assert len(await db.fetchall("SELECT id FROM providers WHERE id = 'prov_keep'")) == 1

        # Recovery: normal run_migrations succeeds cleanly afterwards
        await run_migrations(db)
        assert db.conn.in_transaction is False
        fk_row3 = await db.fetchone("PRAGMA foreign_keys")
        assert fk_row3 is not None and int(fk_row3[0]) == 1
        assert await db.fetchall("PRAGMA foreign_key_check") == []
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 13. P2-01: Strict Answer Type Compatibility & Choice Criteria Validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("expected", "payload"),
    [
        # Unknown/garbage type on noul
        (
            {"q1": DecisionQuestion(type="noul", instructions="Go?")},
            {"answers": {"q1": {"type": "garbage", "noul": 0.9}}},
        ),
        # Type mismatch (expected noul, returned choice)
        (
            {"q1": DecisionQuestion(type="noul", instructions="Go?")},
            {"answers": {"q1": {"type": "choice", "choice": "yes"}}},
        ),
        # Type mismatch (expected choice, returned noul)
        (
            {"q1": DecisionQuestion(type="choice", instructions="Who?", criteria={"a": "A", "b": "B"})},
            {"answers": {"q1": {"type": "noul", "noul": 0.8}}},
        ),
        # Unknown/hallucinated choice outside criteria
        (
            {"q1": DecisionQuestion(type="choice", instructions="Who?", criteria={"a": "A", "b": "B"})},
            {"answers": {"q1": {"type": "choice", "choice": "hallucinated_c"}}},
        ),
        # Omitted type but choice outside criteria
        (
            {"q1": DecisionQuestion(type="choice", instructions="Who?", criteria={"a": "A", "b": "B"})},
            {"answers": {"q1": {"choice": "hallucinated_c"}}},
        ),
        # Omitted type and missing required noul field
        (
            {"q1": DecisionQuestion(type="noul", instructions="Go?")},
            {"answers": {"q1": {}}},
        ),
        # Empty string type
        (
            {"q1": DecisionQuestion(type="noul", instructions="Go?")},
            {"answers": {"q1": {"type": "", "noul": 0.5}}},
        ),
    ],
)
def test_p2_01_parse_decision_response_rejects_bad_types_and_unknown_choices(
    expected: dict[str, Any],
    payload: dict[str, Any],
) -> None:
    with pytest.raises(AppError) as exc:
        parse_decision_response(payload, expected)
    assert exc.value.code == "ERR_DECISION_PARSE_ERROR"


@pytest.mark.asyncio
async def test_p2_01_test_decision_rejects_garbage_type_and_hallucinated_choice(
    tmp_path: Path,
) -> None:
    db, settings, secrets = await _setup_db_and_secrets(tmp_path)
    responses = [
        {"answers": {"check_choice": {"type": "garbage"}, "check_noul": {"type": "garbage"}}},
        {
            "answers": {
                "check_choice": {"type": "choice", "choice": "maybe"},
                "check_noul": {"type": "noul", "noul": 0.9},
            }
        },
    ]

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=responses.pop(0))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as stub_http:  # [STUB]
        try:
            key_id = await _insert_provider(
                db,
                secrets,
                provider_id="prov_p201",
                name="P201 Prov",
                protocol="decision_systemone",
                base_url="https://p201.example.test/v1",
                models=["jev-latest"],
            )
            client = DecisionClient(db, settings, http_client=stub_http)

            res_garbage = await client.test_decision(
                provider_id="prov_p201", model_id="jev-latest", provider_key_id=key_id
            )
            assert res_garbage["ok"] is False
            assert res_garbage["error"]

            res_hallucinated = await client.test_decision(
                provider_id="prov_p201", model_id="jev-latest", provider_key_id=key_id
            )
            assert res_hallucinated["ok"] is False
            assert res_hallucinated["error"] and "maybe" in res_hallucinated["error"]
        finally:
            await db.close()


# ---------------------------------------------------------------------------
# 14. P2-02: Boundary Double-Guard (LLMClient rejects Air, DecisionClient Allowlist)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p2_02_boundary_guards_on_llm_client_and_decision_client(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    db, settings, secrets = await _setup_db_and_secrets(tmp_path)
    try:
        chat_key = await _insert_provider(
            db,
            secrets,
            provider_id="prov_util_chat",
            name="Util Chat",
            protocol="openai_chat",
            base_url="https://util.example.test/v1",
            models=["gpt-util"],
        )
        dec_key = await _insert_provider(
            db,
            secrets,
            provider_id="prov_dec_only",
            name="Dec Only",
            protocol="decision_systemone",
            base_url="https://dec.example.test/v1",
            models=["jev-latest"],
        )
        # Configure utility_default with an enabled chat provider + fallback
        await _set_route(
            db,
            purpose="utility_default",
            provider_id="prov_util_chat",
            provider_key_id=chat_key,
            model_id="gpt-util",
            fallback_provider_id="prov_util_chat",
            fallback_provider_key_id=chat_key,
            fallback_model_id="gpt-util-fb",
        )
        await _set_route(
            db,
            purpose="chat_main",
            provider_id="prov_util_chat",
            provider_key_id=chat_key,
            model_id="gpt-util",
        )

        wi = WireInspector(db, settings)
        llm_client = LLMClient(db, secrets, wi, settings)

        # Generic LLMClient MUST reject decision_default / air_judge_a / air_judge_b at resolve_route & resolve_fallback_route
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="app.llm.client"):
            for air_purpose in ("decision_default", "air_judge_a", "air_judge_b"):
                with pytest.raises(AppError) as exc_route:
                    await llm_client.resolve_route(air_purpose)
                assert exc_route.value.code == "ERR_PROTOCOL_PURPOSE_MISMATCH"

                with pytest.raises(AppError) as exc_fb:
                    await llm_client.resolve_fallback_route(air_purpose)
                assert exc_fb.value.code == "ERR_PROTOCOL_PURPOSE_MISMATCH"

                with pytest.raises(AppError) as exc_complete:
                    await llm_client.complete(
                        purpose=air_purpose,
                        system_prompt="sys",
                        messages=[{"role": "user", "content": "hi"}],
                        manifest={},
                    )
                assert exc_complete.value.code == "ERR_PROTOCOL_PURPOSE_MISMATCH"

        assert any("rejected decision-only purpose" in rec.message for rec in caplog.records)

        # DecisionClient MUST reject non-decision purposes on resolve_decision_route, decide, and test_decision(purpose=...)
        dec_client = DecisionClient(db, settings, secrets=secrets, wire_inspector=wi)
        for bad_purpose in ("chat_main", "utility_default", "embedding", "schedule_planner"):
            with pytest.raises(AppError) as exc_res:
                await dec_client.resolve_decision_route(bad_purpose)
            assert exc_res.value.code == "ERR_PROTOCOL_PURPOSE_MISMATCH"

            with pytest.raises(AppError) as exc_dec:
                await dec_client.decide(
                    purpose=bad_purpose,
                    state="Test",
                    questions={"q1": DecisionQuestion(type="noul", instructions="Go?")},
                )
            assert exc_dec.value.code == "ERR_PROTOCOL_PURPOSE_MISMATCH"

            with pytest.raises(AppError) as exc_td:
                await dec_client.test_decision(
                    provider_id="prov_dec_only",
                    model_id="jev-latest",
                    provider_key_id=dec_key,
                    purpose=bad_purpose,
                )
            assert exc_td.value.code == "ERR_PROTOCOL_PURPOSE_MISMATCH"
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 15. P2-03: Gemini Decisions Native Model Discovery in LLMClient.probe_provider
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p2_03_probe_provider_decision_gemini_uses_native_models_api(
    tmp_path: Path,
) -> None:
    db, settings, secrets = await _setup_db_and_secrets(tmp_path)
    seen_requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append(
            {
                "method": request.method,
                "url": str(request.url),
                "headers": dict(request.headers),
            }
        )
        return httpx.Response(
            200,
            json={
                "models": [
                    {"name": "models/gemini-2.5-decider"},
                    {"name": "models/gemini-2.5-flash"},
                ]
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as stub_http:  # [STUB]
        try:
            key_v1 = await _insert_provider(
                db,
                secrets,
                provider_id="prov_dgem_v1",
                name="GemDec v1",
                protocol="decision_gemini",
                base_url="https://generativelanguage.googleapis.com/v1",
                api_key="AIzaFakeProbeKey0001",
                models=[],
            )
            key_full = await _insert_provider(
                db,
                secrets,
                provider_id="prov_dgem_full",
                name="GemDec Full",
                protocol="decision_gemini",
                base_url="https://generativelanguage.googleapis.com/v1beta/decisions",
                api_key="AIzaFakeProbeKey0002",
                models=[],
            )

            wi = WireInspector(db, settings)
            llm_client = LLMClient(db, secrets, wi, settings, http_client=stub_http)

            res1 = await llm_client.probe_provider("prov_dgem_v1", key_id=key_v1)
            assert res1["ok"] is True
            assert res1["models"] == ["gemini-2.5-decider", "gemini-2.5-flash"]

            res2 = await llm_client.probe_provider("prov_dgem_full", key_id=key_full)
            assert res2["ok"] is True
            assert res2["models"] == ["gemini-2.5-decider", "gemini-2.5-flash"]

            assert len(seen_requests) == 2
            assert seen_requests[0]["url"] == "https://generativelanguage.googleapis.com/v1beta/models"
            assert seen_requests[0]["headers"].get("x-goog-api-key") == "AIzaFakeProbeKey0001"
            assert "authorization" not in seen_requests[0]["headers"]

            assert seen_requests[1]["url"] == "https://generativelanguage.googleapis.com/v1beta/models"
            assert seen_requests[1]["headers"].get("x-goog-api-key") == "AIzaFakeProbeKey0002"
            assert "authorization" not in seen_requests[1]["headers"]
        finally:
            await db.close()


# ---------------------------------------------------------------------------
# 16. P2-06: Reference-Counted Drain-Safe Pool Retirement & Saturation Safety
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p2_06_concurrent_in_flight_request_survives_pool_retirement_and_drains_cleanly(
    tmp_path: Path,
) -> None:
    db, settings, secrets = await _setup_db_and_secrets(tmp_path)
    created_clients: list[httpx.AsyncClient] = []
    healthy_started = asyncio.Event()
    release_healthy = asyncio.Event()
    pool1_hits = 0

    def factory() -> httpx.AsyncClient:
        idx = len(created_clients)
        if idx == 0:
            async def pool0_handler(request: httpx.Request) -> httpx.Response:
                body = json.loads(request.content.decode("utf-8"))
                if body.get("state") == "HEALTHY_SLOW":
                    healthy_started.set()
                    await release_healthy.wait()
                    return httpx.Response(
                        200,
                        json={
                            "answers": {"q1": {"type": "noul", "noul": 0.88}},
                            "usage": {"input_tokens": 10, "output_tokens": 0},
                        },
                    )
                raise httpx.ConnectError("simulated broken connection [STUB]")

            c = httpx.AsyncClient(transport=httpx.MockTransport(pool0_handler))
        else:
            async def pool1_handler(_request: httpx.Request) -> httpx.Response:
                nonlocal pool1_hits
                pool1_hits += 1
                return httpx.Response(
                    200,
                    json={
                        "answers": {"q1": {"type": "noul", "noul": 0.44}},
                        "usage": {"input_tokens": 10, "output_tokens": 0},
                    },
                )

            c = httpx.AsyncClient(transport=httpx.MockTransport(pool1_handler))
        created_clients.append(c)
        return c

    client = DecisionClient(db, settings, http_client_factory=factory)
    try:
        key_id = await _insert_provider(
            db,
            secrets,
            provider_id="prov_drain",
            name="Drain Prov",
            protocol="decision_systemone",
            base_url="https://drain.example.test/v1",
            models=["jev-drain"],
        )
        await _set_route(
            db,
            purpose="air_judge_a",
            provider_id="prov_drain",
            provider_key_id=key_id,
            model_id="jev-drain",
        )

        # Start healthy request on pool_0 and wait until it is actively in-flight
        healthy_task = asyncio.create_task(
            client.decide(
                purpose="air_judge_a",
                state="HEALTHY_SLOW",
                questions={"q1": DecisionQuestion(type="noul", instructions="Proceed?")},
            )
        )
        await healthy_started.wait()
        assert len(created_clients) == 1
        assert created_clients[0].is_closed is False

        # Trigger consecutive ConnectErrors reaching recycle threshold while healthy_task is in-flight
        for _ in range(DECISION_POOL_CONNECT_ERROR_RECYCLE_THRESHOLD):
            with pytest.raises(AppError) as exc_conn:
                await client.decide(
                    purpose="air_judge_a",
                    state="FAIL_CONNECT",
                    questions={"q1": DecisionQuestion(type="noul", instructions="Proceed?")},
                )
            assert exc_conn.value.code == "ERR_DECISION_NETWORK"

        # Pool switched to pool_1, yet retired pool_0 MUST stay open until healthy_task drains!
        assert len(created_clients) == 2
        assert created_clients[0].is_closed is False
        assert created_clients[1].is_closed is False

        # 3 consecutive ConnectErrors also open the per-(provider, model) circuit; reset to test pool_1 routing.
        with pytest.raises(AppError) as exc_circuit:
            await client.decide(
                purpose="air_judge_a",
                state="BLOCKED_BY_CIRCUIT",
                questions={"q1": DecisionQuestion(type="noul", instructions="Proceed?")},
            )
        assert exc_circuit.value.code == "ERR_DECISION_CIRCUIT_OPEN"
        client.reset_circuit(provider_id="prov_drain")

        # New request routes to fresh pool_1 immediately
        new_res = await client.decide(
            purpose="air_judge_a",
            state="NEW_ON_POOL1",
            questions={"q1": DecisionQuestion(type="noul", instructions="Proceed?")},
        )
        assert new_res.answers["q1"].noul == pytest.approx(0.44)
        assert pool1_hits == 1
        assert created_clients[0].is_closed is False

        # Release healthy_task -> completes successfully and retired pool_0 auto-closes on drain!
        release_healthy.set()
        healthy_res = await healthy_task
        assert healthy_res.answers["q1"].noul == pytest.approx(0.88)
        assert created_clients[0].is_closed is True
        assert created_clients[1].is_closed is False
    finally:
        await client.aclose()
        assert all(c.is_closed for c in created_clients)
        await db.close()


@pytest.mark.asyncio
async def test_p2_06_pool_timeout_saturation_does_not_kill_in_flight_and_aclose_drains(
    tmp_path: Path,
) -> None:
    db, settings, secrets = await _setup_db_and_secrets(tmp_path)
    created_clients: list[httpx.AsyncClient] = []
    healthy_started = asyncio.Event()
    release_healthy = asyncio.Event()

    def factory() -> httpx.AsyncClient:
        async def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            if body.get("state") == "SAT_SLOW":
                healthy_started.set()
                await release_healthy.wait()
                return httpx.Response(
                    200,
                    json={
                        "answers": {"q1": {"type": "noul", "noul": 0.91}},
                        "usage": {"input_tokens": 11, "output_tokens": 0},
                    },
                )
            raise httpx.PoolTimeout("pool saturated [STUB]")

        c = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        created_clients.append(c)
        return c

    client = DecisionClient(db, settings, http_client_factory=factory)
    try:
        key_id = await _insert_provider(
            db,
            secrets,
            provider_id="prov_sat",
            name="Sat Prov",
            protocol="decision_systemone",
            base_url="https://sat.example.test/v1",
            models=["jev-sat"],
        )
        await _set_route(
            db,
            purpose="air_judge_a",
            provider_id="prov_sat",
            provider_key_id=key_id,
            model_id="jev-sat",
        )

        # 1) Start healthy request on pool_0
        healthy_task = asyncio.create_task(
            client.decide(
                purpose="air_judge_a",
                state="SAT_SLOW",
                questions={"q1": DecisionQuestion(type="noul", instructions="Proceed?")},
            )
        )
        await healthy_started.wait()

        # 2) Saturated waiter hits PoolTimeout -> must NOT replace or close pool_0
        with pytest.raises(AppError) as exc_sat:
            await client.decide(
                purpose="air_judge_a",
                state="SAT_WAITER",
                questions={"q1": DecisionQuestion(type="noul", instructions="Proceed?")},
            )
        assert exc_sat.value.code == "ERR_DECISION_NETWORK"
        assert len(created_clients) == 1
        assert created_clients[0].is_closed is False

        # 3) Begin aclose() while healthy_task is still in-flight -> waits for drain before closing
        close_task = asyncio.create_task(client.aclose(drain_timeout_s=2.0))
        await asyncio.sleep(0.03)
        assert not close_task.done()
        assert created_clients[0].is_closed is False

        # Release healthy_task -> finishes cleanly and aclose() completes
        release_healthy.set()
        healthy_res = await healthy_task
        assert healthy_res.answers["q1"].noul == pytest.approx(0.91)
        await close_task
        assert created_clients[0].is_closed is True
    finally:
        await client.aclose()
        await db.close()


# ---------------------------------------------------------------------------
# 17. 2B: Generic-Provider Decision Model Auto-Routing & Snake-Case Usage
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("provider_protocol", "model_id", "expected_protocol"),
    [
        # Dedicated decision protocols accept any custom model ID
        ("decision_systemone", "my-custom-judge", "decision_systemone"),
        ("decision_gemini", "my-custom-judge", "decision_gemini"),
        ("decision_gemini", "models/gemini-2.5-decider", "decision_gemini"),
        # openai_responses / openai_chat -> Gemini Decisions
        ("openai_responses", "gemini-decision-2", "decision_gemini"),
        ("openai_responses", "gemini-decision-1", "decision_gemini"),
        ("openai_responses", "models/gemini-decision-2", "decision_gemini"),
        ("openai_responses", "google/gemini-decision-2", "decision_gemini"),
        ("openai_chat", "Gemini_Decision_2", "decision_gemini"),
        ("openai_chat", "gemini-decision-preview", "decision_gemini"),
        # openai_responses / openai_chat -> SystemOne / Jev / Decider
        ("openai_chat", "jev-latest", "decision_systemone"),
        ("openai_chat", "jev-1.14.0", "decision_systemone"),
        ("openai_responses", "jev-preview", "decision_systemone"),
        ("openai_responses", "typesafe/jev-latest", "decision_systemone"),
        ("openai_responses", "Decider-Flash -v1.3", "decision_systemone"),
        ("openai_chat", "decider-flash-v1.3", "decision_systemone"),
        # gemini_native -> ONLY Gemini Decisions
        ("gemini_native", "gemini-decision-2", "decision_gemini"),
        ("gemini_native", "models/gemini-decision-2", "decision_gemini"),
        ("gemini_native", "google/gemini-decision-1", "decision_gemini"),
        ("gemini_native", "jev-latest", None),
        ("gemini_native", "Decider-Flash -v1.3", None),
        ("gemini_native", "gemini-4-hydrogen", None),
        ("gemini_native", "gemini-2.5-flash", None),
        # Ordinary chat & unknown custom models on generic chat providers MUST be rejected
        ("openai_responses", "deepseek-v4.1-flash", None),
        ("openai_responses", "gemini-4-hydrogen", None),
        ("openai_responses", "gemini-2.5-flash", None),
        ("openai_responses", "gpt-4o", None),
        ("openai_responses", "Corda", None),
        ("openai_responses", "my-custom-judge", None),
        ("openai_responses", "gemini-decisionmaker", None),
        ("openai_chat", "jeeves-1", None),
        ("openai_responses", "", None),
        ("openai_responses", None, None),
        # Embedding / rerank / unknown protocols ALWAYS rejected even for decision model names
        ("openai_embeddings", "gemini-decision-2", None),
        ("openai_embeddings", "jev-latest", None),
        ("openai_rerank", "gemini-decision-2", None),
        ("openai_rerank", "jev-latest", None),
        ("unknown_protocol", "gemini-decision-2", None),
    ],
)
def test_2b_infer_decision_protocol_for_model_matrix(
    provider_protocol: str,
    model_id: str | None,
    expected_protocol: str | None,
) -> None:
    assert infer_decision_protocol_for_model(provider_protocol, model_id) == expected_protocol
    assert is_decision_compatible_provider_model(provider_protocol, model_id) is (
        expected_protocol is not None
    )
    # Sanity-check exported regex objects match canonical positive & reject ordinary chat
    assert GEMINI_DECISION_MODEL_RE.search("gemini-decision-2") is not None
    assert GEMINI_DECISION_MODEL_RE.search("gemini-2.5-flash") is None
    assert SYSTEMONE_DECISION_MODEL_RE.search("Decider-Flash -v1.3") is not None
    assert SYSTEMONE_DECISION_MODEL_RE.search("deepseek-v4.1-flash") is None


def test_2b_parse_decision_response_snake_case_gemini_usage_allowlist() -> None:
    expected = {"q_noul": DecisionQuestion(type="noul", instructions="Should reply?")}

    # Real Gemini Decisions API snake_case payload observed on production relay
    raw_real = {
        "answers": {"q_noul": {"noul": 0.78}},
        "usage": {
            "total_input_tokens": 146,
            "input_tokens_by_modality": [{"modality": "TEXT", "token_count": 146}],
            "total_output_tokens": 0,
            "total_tokens": 146,
            "secret_debug_field": "must-never-pass-through",
        },
    }
    answers, usage = parse_decision_response(raw_real, expected)
    assert answers["q_noul"].noul == pytest.approx(0.78)
    assert usage == {"input_tokens": 146, "output_tokens": 0, "total_tokens": 146}
    assert set(usage.keys()) == {"input_tokens", "output_tokens", "total_tokens"}

    # Fallback to initial_input_tokens when total_input_tokens is absent, plus non-zero total_output_tokens
    raw_initial = {
        "answers": {"q_noul": {"noul": 0.35}},
        "usage": {"initial_input_tokens": 120, "total_output_tokens": 4},
    }
    _, usage_initial = parse_decision_response(raw_initial, expected)
    assert usage_initial == {"input_tokens": 120, "output_tokens": 4, "total_tokens": 124}

    # total_input_tokens takes precedence over initial_input_tokens when both are present
    raw_both = {
        "answers": {"q_noul": {"noul": 0.60}},
        "usage": {"initial_input_tokens": 100, "total_input_tokens": 146, "total_output_tokens": 0},
    }
    _, usage_both = parse_decision_response(raw_both, expected)
    assert usage_both == {"input_tokens": 146, "output_tokens": 0, "total_tokens": 146}


@pytest.mark.asyncio
async def test_2b_generic_provider_auto_routing_end_to_end_and_guardrails(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify generic chat providers auto-route recognized decision models to native decision endpoints
    and strictly reject ordinary chat models (0 HTTP calls, never falling back to utility_default).
    """
    db, settings, secrets = await _setup_db_and_secrets(tmp_path)
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url_str = str(request.url)
        body = json.loads(request.content.decode("utf-8"))
        captured.append(
            {
                "method": request.method,
                "url": url_str,
                "headers": dict(request.headers),
                "body": body,
            }
        )
        if url_str.endswith("/v1beta/decisions"):
            return httpx.Response(
                200,
                json={
                    "answers": {
                        "q_choice": {
                            "choice": "yes",
                            "probabilities": {"yes": 0.91, "no": 0.09},
                            "confidence": 0.91,
                        },
                        "q_noul": {"noul": 0.82, "confidence": 0.82},
                    },
                    "usage": {
                        "total_input_tokens": 146,
                        "input_tokens_by_modality": [{"modality": "TEXT", "token_count": 146}],
                        "total_output_tokens": 0,
                        "total_tokens": 146,
                    },
                },
            )
        if url_str.endswith("/v1/systemone"):
            return httpx.Response(
                200,
                json={
                    "model": body.get("model"),
                    "answers": {
                        "q_choice": {
                            "type": "choice",
                            "choice": "yes",
                            "probabilities": {"yes": 0.88, "no": 0.12},
                        },
                        "q_noul": {"type": "noul", "noul": 0.77},
                    },
                    "usage": {"input_tokens": 98, "output_tokens": 0, "total_tokens": 98},
                },
            )
        return httpx.Response(500, json={"error": f"unexpected path {url_str}"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as stub_http:  # [STUB]
        try:
            k_resp = await _insert_provider(
                db,
                secrets,
                provider_id="prov_relay_resp",
                name="Generic Responses Relay",
                protocol="openai_responses",
                base_url="https://relay-resp.example.test/v1",
                api_key="sk-relay-resp-key-01",
                models=["gemini-decision-2", "Decider-Flash -v1.3", "deepseek-v4.1-flash"],
            )
            k_chat = await _insert_provider(
                db,
                secrets,
                provider_id="prov_relay_chat",
                name="Generic Chat Relay",
                protocol="openai_chat",
                base_url="https://relay-chat.example.test/v1",
                api_key="sk-relay-chat-key-02",
                models=["jev-latest", "gpt-4o"],
            )
            k_gem = await _insert_provider(
                db,
                secrets,
                provider_id="prov_native_gem",
                name="Gemini Native Relay",
                protocol="gemini_native",
                base_url="https://gem-native.example.test/v1beta",
                api_key="AIzaTestNativeGemKey03",
                models=["gemini-decision-2", "gemini-4-hydrogen"],
            )
            # Configure utility_default with a valid decision model to verify NO fallback to utility_default
            await _set_route(
                db,
                purpose="utility_default",
                provider_id="prov_relay_resp",
                provider_key_id=k_resp,
                model_id="gemini-decision-2",
            )

            wi = WireInspector(db, settings)
            client = DecisionClient(db, settings, secrets=secrets, wire_inspector=wi, http_client=stub_http)
            questions = {
                "q_choice": DecisionQuestion(
                    type="choice", instructions="Proceed?", criteria={"yes": "Yes", "no": "No"}
                ),
                "q_noul": DecisionQuestion(type="noul", instructions="Confidence?"),
            }

            # 1) openai_responses + .../v1 + gemini-decision-2 -> POST .../v1beta/decisions + x-goog-api-key + input
            await _set_route(
                db,
                purpose="air_judge_a",
                provider_id="prov_relay_resp",
                provider_key_id=k_resp,
                model_id="gemini-decision-2",
            )
            resolved_gem = await client.resolve_decision_route("air_judge_a")
            assert resolved_gem is not None
            assert resolved_gem["protocol"] == "decision_gemini"
            assert resolved_gem["provider_protocol"] == "openai_responses"

            res_gem = await client.decide(purpose="air_judge_a", state="Room state A", questions=questions)
            assert res_gem.protocol == "decision_gemini"
            assert res_gem.model_id == "gemini-decision-2"
            assert res_gem.usage == {"input_tokens": 146, "output_tokens": 0, "total_tokens": 146}
            assert len(captured) == 1
            req1 = captured[0]
            assert req1["url"] == "https://relay-resp.example.test/v1beta/decisions"
            assert req1["headers"].get("x-goog-api-key") == "sk-relay-resp-key-01"
            assert "authorization" not in req1["headers"]
            assert req1["body"]["model"] == "gemini-decision-2"
            assert req1["body"]["input"] == "Room state A"
            assert "state" not in req1["body"]
            trace1 = await wi.get_trace(res_gem.trace_id)
            assert trace1 is not None
            assert trace1["manifest"]["provider_protocol"] == "openai_responses"
            assert trace1["wire_request"]["protocol"] == "decision_gemini"
            assert trace1["wire_request"]["headers"]["x-goog-api-key"] == "[REDACTED]"

            # 2) openai_chat + jev-latest & openai_responses + Decider-Flash -v1.3 -> POST .../v1/systemone + Bearer + state
            for pid, kid, mid, expected_url, expected_auth in (
                (
                    "prov_relay_chat",
                    k_chat,
                    "jev-latest",
                    "https://relay-chat.example.test/v1/systemone",
                    "Bearer sk-relay-chat-key-02",
                ),
                (
                    "prov_relay_resp",
                    k_resp,
                    "Decider-Flash -v1.3",
                    "https://relay-resp.example.test/v1/systemone",
                    "Bearer sk-relay-resp-key-01",
                ),
            ):
                captured.clear()
                await _set_route(
                    db,
                    purpose="air_judge_a",
                    provider_id=pid,
                    provider_key_id=kid,
                    model_id=mid,
                )
                res_s1 = await client.decide(purpose="air_judge_a", state="Room state S1", questions=questions)
                assert res_s1.protocol == "decision_systemone"
                assert res_s1.model_id == mid
                assert len(captured) == 1
                req_s1 = captured[0]
                assert req_s1["url"] == expected_url
                assert req_s1["headers"].get("authorization") == expected_auth
                assert "x-goog-api-key" not in req_s1["headers"]
                assert req_s1["body"]["model"] == mid
                assert req_s1["body"]["state"] == "Room state S1"
                assert "input" not in req_s1["body"]

            # 3) gemini_native + gemini-decision-2 -> /v1beta/decisions; gemini_native + jev-latest -> rejected (None)
            captured.clear()
            await _set_route(
                db,
                purpose="air_judge_b",
                provider_id="prov_native_gem",
                provider_key_id=k_gem,
                model_id="models/gemini-decision-2",
            )
            res_gn = await client.decide(purpose="air_judge_b", state="Native Gem", questions=questions)
            assert res_gn.protocol == "decision_gemini"
            assert captured[0]["url"] == "https://gem-native.example.test/v1beta/decisions"
            assert captured[0]["headers"].get("x-goog-api-key") == "AIzaTestNativeGemKey03"
            assert captured[0]["body"]["model"] == "gemini-decision-2"

            captured.clear()
            await _set_route(
                db,
                purpose="air_judge_b",
                provider_id="prov_native_gem",
                provider_key_id=k_gem,
                model_id="jev-latest",
            )
            assert await client.resolve_decision_route("air_judge_b") is None
            td_gn_bad = await client.test_decision(
                provider_id="prov_native_gem",
                provider_key_id=k_gem,
                model_id="jev-latest",
            )
            assert td_gn_bad["ok"] is False
            assert td_gn_bad["error_code"] == "ERR_PROTOCOL_PURPOSE_MISMATCH"
            assert captured == []

            # 4) Reverse guardrails: ordinary chat models on openai_responses / gemini_native -> None & 0 HTTP calls
            for bad_pid, bad_kid, bad_mid in (
                ("prov_relay_resp", k_resp, "deepseek-v4.1-flash"),
                ("prov_relay_resp", k_resp, "gemini-4-hydrogen"),
                ("prov_relay_chat", k_chat, "gpt-4o"),
                ("prov_native_gem", k_gem, "gemini-4-hydrogen"),
            ):
                caplog.clear()
                captured.clear()
                await _set_route(
                    db,
                    purpose="air_judge_a",
                    provider_id=bad_pid,
                    provider_key_id=bad_kid,
                    model_id=bad_mid,
                )
                with caplog.at_level(logging.INFO, logger="app.llm.decision_client"):
                    resolved_bad = await client.resolve_decision_route("air_judge_a")
                assert resolved_bad is None
                assert any("non-decision protocol" in rec.message for rec in caplog.records)
                with pytest.raises(AppError) as exc_bad:
                    await client.decide(purpose="air_judge_a", state="Guardrail", questions=questions)
                assert exc_bad.value.code == "ERR_DECISION_ROUTE_UNCONFIGURED"
                td_bad = await client.test_decision(
                    provider_id=bad_pid,
                    provider_key_id=bad_kid,
                    model_id=bad_mid,
                )
                assert td_bad["ok"] is False
                assert td_bad["error_code"] == "ERR_PROTOCOL_PURPOSE_MISMATCH"
                assert captured == []

            # 5) Compatible generic fallback resolves cleanly, while ordinary chat fallback is ignored
            await _set_route(
                db,
                purpose="air_judge_a",
                provider_id="prov_relay_resp",
                provider_key_id=k_resp,
                model_id="gemini-decision-2",
                fallback_provider_id="prov_relay_chat",
                fallback_provider_key_id=k_chat,
                fallback_model_id="jev-latest",
            )
            resolved_with_fb = await client.resolve_decision_route("air_judge_a")
            assert resolved_with_fb is not None
            assert resolved_with_fb["protocol"] == "decision_gemini"
            assert resolved_with_fb["fallback"] is not None
            assert resolved_with_fb["fallback"]["protocol"] == "decision_systemone"

            await _set_route(
                db,
                purpose="air_judge_a",
                provider_id="prov_relay_resp",
                provider_key_id=k_resp,
                model_id="gemini-decision-2",
                fallback_provider_id="prov_relay_resp",
                fallback_provider_key_id=k_resp,
                fallback_model_id="deepseek-v4.1-flash",
            )
            resolved_bad_fb = await client.resolve_decision_route("air_judge_a")
            assert resolved_bad_fb is not None
            assert resolved_bad_fb["fallback"] is None
        finally:
            await db.close()


# ---------------------------------------------------------------------------
# 18. Wave 1 v15 Upgrades: URL Strip, Bidirectional Inheritance, Circuit Breaker,
#     Transient Retry, Semaphore, Probabilities/Cached Usage, Parse Tolerances
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("protocol", "base_url", "expected"),
    [
        # decision_gemini strips /openai, /chat/completions, /responses, /models
        (
            "decision_gemini",
            "https://generativelanguage.googleapis.com/v1beta/openai",
            "https://generativelanguage.googleapis.com/v1beta/decisions",
        ),
        (
            "decision_gemini",
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
            "https://generativelanguage.googleapis.com/v1beta/decisions",
        ),
        (
            "decision_gemini",
            "https://relay.example.test/v1/chat/completions",
            "https://relay.example.test/v1beta/decisions",
        ),
        (
            "decision_gemini",
            "https://relay.example.test/v1/responses",
            "https://relay.example.test/v1beta/decisions",
        ),
        (
            "decision_gemini",
            "https://relay.example.test/v1/openai/models",
            "https://relay.example.test/v1beta/decisions",
        ),
        # decision_systemone strips /chat/completions and /responses
        (
            "decision_systemone",
            "https://sys1.example.test/v1/chat/completions",
            "https://sys1.example.test/v1/systemone",
        ),
        (
            "decision_systemone",
            "https://sys1.example.test/v1/responses",
            "https://sys1.example.test/v1/systemone",
        ),
    ],
)
def test_v15_build_decision_endpoint_url_strips_openai_and_chat_suffixes(
    protocol: str,
    base_url: str,
    expected: str,
) -> None:
    assert build_decision_endpoint_url(protocol, base_url) == expected


@pytest.mark.asyncio
async def test_v15_probe_provider_strips_systemone_and_gemini_openai_suffixes(
    tmp_path: Path,
) -> None:
    db, settings, secrets = await _setup_db_and_secrets(tmp_path)
    seen_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        if "googleapis" in str(request.url):
            return httpx.Response(200, json={"models": [{"name": "models/gemini-decision-2"}]})
        return httpx.Response(200, json={"data": [{"id": "jev-latest"}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as stub_http:  # [STUB]
        try:
            k_s1 = await _insert_provider(
                db,
                secrets,
                provider_id="prov_s1_suffix",
                name="SysOne Suffix",
                protocol="decision_systemone",
                base_url="https://sys1.example.test/v1/systemone",
                api_key="sk-sys1-probe-01",
                models=[],
            )
            k_gm = await _insert_provider(
                db,
                secrets,
                provider_id="prov_gm_openai",
                name="Gemini OpenAI Suffix",
                protocol="decision_gemini",
                base_url="https://generativelanguage.googleapis.com/v1beta/openai",
                api_key="AIzaFakeProbeKey0003",
                models=[],
            )
            wi = WireInspector(db, settings)
            llm_client = LLMClient(db, secrets, wi, settings, http_client=stub_http)

            r_s1 = await llm_client.probe_provider("prov_s1_suffix", key_id=k_s1)
            assert r_s1["ok"] is True
            assert r_s1["models"] == ["jev-latest"]

            r_gm = await llm_client.probe_provider("prov_gm_openai", key_id=k_gm)
            assert r_gm["ok"] is True
            assert r_gm["models"] == ["gemini-decision-2"]

            assert seen_urls == [
                "https://sys1.example.test/v1/models",
                "https://generativelanguage.googleapis.com/v1beta/models",
            ]
        finally:
            await db.close()


@pytest.mark.asyncio
async def test_v15_decision_default_bidirectional_inheritance_fallback_dedup_and_active_check(
    tmp_path: Path,
) -> None:
    db, settings, secrets = await _setup_db_and_secrets(tmp_path)
    try:
        k1 = await _insert_provider(
            db,
            secrets,
            provider_id="prov_d1",
            name="D1",
            protocol="decision_gemini",
            base_url="https://d1.example.test/v1beta",
            models=["gemini-decision-2"],
        )
        k2 = await _insert_provider(
            db,
            secrets,
            provider_id="prov_d2",
            name="D2",
            protocol="decision_systemone",
            base_url="https://d2.example.test/v1",
            models=["jev-latest"],
        )
        k_chat = await _insert_provider(
            db,
            secrets,
            provider_id="prov_chat",
            name="Chat",
            protocol="openai_chat",
            base_url="https://chat.example.test/v1",
            models=["gpt-4o"],
        )
        # utility_default configured, decision routes all unset -> has_active_decision_route is False
        await _set_route(db, purpose="utility_default", provider_id="prov_chat", provider_key_id=k_chat, model_id="gpt-4o")
        client = DecisionClient(db, settings, secrets=secrets)
        assert await client.has_active_decision_route() is False
        assert await client.has_active_decision_route("air_judge_a") is False

        # 1) Legacy compatibility: only air_judge_b configured -> decision_default inherits air_judge_b,
        #    while air_judge_a does NOT cross-inherit air_judge_b!
        await _set_route(db, purpose="air_judge_b", provider_id="prov_d2", provider_key_id=k2, model_id="jev-latest")
        dd_from_b = await client.resolve_decision_route("decision_default")
        assert dd_from_b is not None
        assert dd_from_b["inherited"] is True
        assert dd_from_b["resolved_from_purpose"] == "air_judge_b"
        assert dd_from_b["provider_id"] == "prov_d2"
        assert await client.resolve_decision_route("air_judge_a") is None
        assert await client.has_active_decision_route("decision_default") is True

        # Legacy priority: air_judge_a takes priority over air_judge_b when decision_default is unset
        await _set_route(db, purpose="air_judge_a", provider_id="prov_d1", provider_key_id=k1, model_id="gemini-decision-2")
        dd_from_a = await client.resolve_decision_route("decision_default")
        assert dd_from_a is not None
        assert dd_from_a["inherited"] is True
        assert dd_from_a["resolved_from_purpose"] == "air_judge_a"
        assert dd_from_a["provider_id"] == "prov_d1"

        # 2) Configure decision_default (with fallback=prov_d2) & clear air_judge_a -> air_judge_a inherits decision_default
        await _set_route(
            db,
            purpose="decision_default",
            provider_id="prov_d1",
            provider_key_id=k1,
            model_id="gemini-decision-2",
            fallback_provider_id="prov_d2",
            fallback_provider_key_id=k2,
            fallback_model_id="jev-latest",
        )
        await _set_route(db, purpose="air_judge_a", provider_id=None, model_id=None)
        aj_a_inh = await client.resolve_decision_route("air_judge_a")
        assert aj_a_inh is not None
        assert aj_a_inh["inherited"] is True
        assert aj_a_inh["resolved_from_purpose"] == "decision_default"
        assert aj_a_inh["provider_id"] == "prov_d1"
        assert aj_a_inh["fallback"] is not None
        assert aj_a_inh["fallback"]["provider_id"] == "prov_d2"

        # 3) air_judge_b configured with prov_d2 (same as decision_default's fallback) & no own fallback ->
        #    fallback inheritance MUST deduplicate to prevent self-loop!
        aj_b_self_dedup = await client.resolve_decision_route("air_judge_b")
        assert aj_b_self_dedup is not None
        assert aj_b_self_dedup["inherited"] is False
        assert aj_b_self_dedup["provider_id"] == "prov_d2"
        assert aj_b_self_dedup["fallback"] is None

        # 4) air_judge_a configured with a distinct model & no own fallback -> transparently inherits decision_default fallback!
        await _set_route(
            db,
            purpose="air_judge_a",
            provider_id="prov_d1",
            provider_key_id=k1,
            model_id="gemini-decision-custom",
        )
        aj_a_own = await client.resolve_decision_route("air_judge_a")
        assert aj_a_own is not None
        assert aj_a_own["inherited"] is False
        assert aj_a_own["model_id"] == "gemini-decision-custom"
        assert aj_a_own["fallback"] is not None
        assert aj_a_own["fallback"]["provider_id"] == "prov_d2"
        assert aj_a_own["fallback"]["model_id"] == "jev-latest"
    finally:
        await db.close()


def test_v15_parse_decision_response_casefold_bool_and_cached_tokens(
    caplog: pytest.LogCaptureFixture,
) -> None:
    expected = {
        "q_case": DecisionQuestion(type="choice", instructions="Pick", criteria={"yes": "Yes", "no": "No"}),
        "q_bool": DecisionQuestion(type="choice", instructions="Bool", criteria={"true": "T", "false": "F"}),
    }
    raw = {
        "answers": {
            "q_case": {"type": "choice", "choice": "YES", "probabilities": {"yes": 0.87654, "no": 0.12346}},
            "q_bool": {"type": "choice", "choice": True},
        },
        "usage": {
            "prompt_tokens": 200,
            "completion_tokens": 0,
            "prompt_tokens_details": {"cached_tokens": 120},
        },
    }
    with caplog.at_level(logging.INFO, logger="app.llm.decision_client"):
        answers, usage = parse_decision_response(raw, expected)

    assert answers["q_case"].choice == "yes"
    assert answers["q_bool"].choice == "true"
    assert usage == {"input_tokens": 200, "output_tokens": 0, "total_tokens": 200, "cached_tokens": 120}
    assert any("case-fold" in r.message for r in caplog.records)

    # Ambiguous case-fold MUST fail
    with pytest.raises(AppError) as exc_amb:
        parse_decision_response(
            {"answers": {"q_amb": {"choice": "YES"}}},
            {"q_amb": DecisionQuestion(type="choice", instructions="Pick", criteria={"Yes": "1", "yes": "2"})},
        )
    assert exc_amb.value.code == "ERR_DECISION_PARSE_ERROR"

    # JSON bool MUST still fail when "true"/"false" not in criteria
    with pytest.raises(AppError) as exc_bool:
        parse_decision_response(
            {"answers": {"q_yn": {"choice": True}}},
            {"q_yn": DecisionQuestion(type="choice", instructions="Pick", criteria={"yes": "Y", "no": "N"})},
        )
    assert exc_bool.value.code == "ERR_DECISION_PARSE_ERROR"

    # Gemini usageMetadata cachedContentTokenCount preserved
    _, gem_usage = parse_decision_response(
        {
            "answers": {"q_n": {"noul": 0.5}},
            "usageMetadata": {
                "promptTokenCount": 300,
                "candidatesTokenCount": 0,
                "totalTokenCount": 300,
                "cachedContentTokenCount": 180,
            },
        },
        {"q_n": DecisionQuestion(type="noul", instructions="N?")},
    )
    assert gem_usage["cached_tokens"] == 180


@pytest.mark.asyncio
async def test_v15_decide_character_id_task_probabilities_fallback_429_408_parse_and_deadline(
    tmp_path: Path,
) -> None:
    db, settings, secrets = await _setup_db_and_secrets(tmp_path)
    primary_behavior = {"mode": "429"}
    seen_timeouts: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        read_to = request.extensions.get("timeout", {}).get("read")
        if isinstance(read_to, (int, float)):
            seen_timeouts.append(float(read_to))
        if "primary.example.test" in url:
            if primary_behavior["mode"] == "429":
                return httpx.Response(429, json={"error": {"message": "rate limited"}})
            if primary_behavior["mode"] == "408":
                return httpx.Response(408, json={"error": {"message": "request timeout"}})
            if primary_behavior["mode"] == "bad_json":
                return httpx.Response(200, text="<html>not json</html>")
            return httpx.Response(403, json={"error": {"message": "forbidden"}})
        return httpx.Response(
            200,
            json={
                "answers": {
                    "should_send": {
                        "type": "choice",
                        "choice": "send",
                        "probabilities": {"send": 0.91234, "drop": 0.08766},
                        "confidence": 0.91234,
                    }
                },
                "usage": {"input_tokens": 110, "output_tokens": 0, "cached_tokens": 40},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as stub_http:  # [STUB]
        try:
            k1 = await _insert_provider(
                db,
                secrets,
                provider_id="prov_p1",
                name="P1",
                protocol="decision_systemone",
                base_url="https://primary.example.test/v1",
                models=["jev-1"],
            )
            k2 = await _insert_provider(
                db,
                secrets,
                provider_id="prov_fb2",
                name="FB2",
                protocol="decision_gemini",
                base_url="https://fallback.example.test/v1beta",
                models=["gemini-decision-2"],
            )
            await _set_route(
                db,
                purpose="decision_default",
                provider_id="prov_p1",
                provider_key_id=k1,
                model_id="jev-1",
                fallback_provider_id="prov_fb2",
                fallback_provider_key_id=k2,
                fallback_model_id="gemini-decision-2",
                params={"timeout_s": 9.0},
            )
            wi = WireInspector(db, settings)
            client = DecisionClient(db, settings, secrets=secrets, wire_inspector=wi, http_client=stub_http)
            qs = {
                "should_send": DecisionQuestion(
                    type="choice", instructions="Send?", criteria={"send": "Yes", "drop": "No"}
                )
            }

            # 1) 429 triggers fallback; route timeout_s=9.0 used when timeout_s=None; task & character_id persisted
            res_429 = await client.decide(
                purpose="decision_default",
                state="Proactive draft",
                questions=qs,
                character_id="char_alpha",
                task="persona_judge",
            )
            assert res_429.provider_id == "prov_fb2"
            assert res_429.usage["cached_tokens"] == 40
            assert seen_timeouts[0] == pytest.approx(9.0, abs=0.15)
            assert seen_timeouts[0] <= 9.0
            assert seen_timeouts[1] >= 1.5

            fb_trace = await wi.get_trace(res_429.trace_id)
            assert fb_trace is not None
            assert fb_trace["character_id"] == "char_alpha"
            assert fb_trace["manifest"]["task"] == "persona_judge"
            assert fb_trace["response_meta"]["answers"]["should_send"]["probabilities"] == {
                "send": 0.9123,
                "drop": 0.0877,
            }
            primary_tid = fb_trace["response_meta"]["fallback_from_trace_id"]
            primary_trace = await wi.get_trace(primary_tid)
            assert primary_trace is not None
            assert primary_trace["character_id"] == "char_alpha"
            assert primary_trace["response_meta"]["fallback_triggered"] is True

            # 2) 408 and ERR_DECISION_PARSE_ERROR also trigger fallback; explicit timeout_s=2.0 overrides route param
            for mode in ("408", "bad_json"):
                seen_timeouts.clear()
                primary_behavior["mode"] = mode
                res = await client.decide(
                    purpose="decision_default",
                    state="Draft",
                    questions=qs,
                    timeout_s=2.0,
                )
                assert res.provider_id == "prov_fb2"
                assert seen_timeouts[0] == pytest.approx(2.0, abs=0.15)
                assert seen_timeouts[0] <= 2.0
                assert seen_timeouts[1] >= 1.5

            # 3) 403 does NOT trigger fallback
            primary_behavior["mode"] = "403"
            with pytest.raises(AppError) as exc_403:
                await client.decide(purpose="decision_default", state="Draft", questions=qs)
            assert exc_403.value.code == "ERR_DECISION_UPSTREAM_HTTP"
            assert exc_403.value.status_code == 403
        finally:
            await db.close()


@pytest.mark.asyncio
async def test_v15_circuit_breaker_transient_retry_semaphore_and_disabled_test_notice(
    tmp_path: Path,
) -> None:
    db, settings, secrets = await _setup_db_and_secrets(tmp_path)
    state = {"mode": "fail_503", "primary_hits": 0, "fallback_hits": 0, "transient_attempts": 0}
    in_flight = 0
    max_observed = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal in_flight, max_observed
        url = str(request.url)
        if "sem.example.test" in url:
            in_flight += 1
            max_observed = max(max_observed, in_flight)
            try:
                await asyncio.sleep(0.05)
                return httpx.Response(200, json={"answers": {"q1": {"noul": 0.5}}})
            finally:
                in_flight -= 1

        if "transient.example.test" in url:
            state["transient_attempts"] += 1
            if state["transient_attempts"] == 1:
                raise httpx.RemoteProtocolError("server disconnected mid-stream [STUB]")
            return httpx.Response(200, json={"answers": {"q1": {"noul": 0.88}}})

        if "fallback.example.test" in url:
            state["fallback_hits"] += 1
            return httpx.Response(200, json={"answers": {"q1": {"noul": 0.77}}})

        if "disabled.example.test" in url:
            return httpx.Response(
                200,
                json={
                    "answers": {
                        "check_choice": {"choice": "yes", "probabilities": {"yes": 0.9, "no": 0.1}},
                        "check_noul": {"noul": 0.85},
                    }
                },
            )

        state["primary_hits"] += 1
        if state["mode"] == "fail_503":
            return httpx.Response(503, json={"error": {"message": "down"}})
        return httpx.Response(
            200,
            json={
                "answers": {
                    "q1": {"noul": 0.65},
                    "check_choice": {"choice": "yes", "probabilities": {"yes": 0.9, "no": 0.1}},
                    "check_noul": {"noul": 0.85},
                }
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as stub_http:  # [STUB]
        try:
            k_p = await _insert_provider(
                db, secrets, provider_id="prov_cb_p", name="CB Primary",
                protocol="decision_systemone", base_url="https://cb.example.test/v1", models=["jev-cb"],
            )
            k_fb = await _insert_provider(
                db, secrets, provider_id="prov_cb_fb", name="CB FB",
                protocol="decision_gemini", base_url="https://fallback.example.test/v1beta", models=["gemini-decision-2"],
            )
            k_tr = await _insert_provider(
                db, secrets, provider_id="prov_tr", name="Transient",
                protocol="decision_systemone", base_url="https://transient.example.test/v1", models=["jev-tr"],
            )
            k_sem = await _insert_provider(
                db, secrets, provider_id="prov_sem", name="Sem",
                protocol="decision_systemone", base_url="https://sem.example.test/v1", models=["jev-sem"],
            )
            k_dis = await _insert_provider(
                db, secrets, provider_id="prov_dis", name="Disabled Dec",
                protocol="decision_systemone", base_url="https://disabled.example.test/v1", models=["jev-dis"],
                enabled=0,
            )

            wi = WireInspector(db, settings)
            client = DecisionClient(
                db,
                settings,
                secrets=secrets,
                wire_inspector=wi,
                http_client=stub_http,
                max_concurrent=2,
                circuit_failure_threshold=3,
                circuit_cooldown_s=0.08,
            )
            q_noul = {"q1": DecisionQuestion(type="noul", instructions="Go?")}

            # 1) Circuit breaker: 3 failures -> OPEN -> 4th call fails fast with 0 HTTP calls
            await _set_route(db, purpose="decision_default", provider_id="prov_cb_p", provider_key_id=k_p, model_id="jev-cb")
            for _ in range(3):
                with pytest.raises(AppError) as e:
                    await client.decide(purpose="decision_default", state="S", questions=q_noul)
                assert e.value.code == "ERR_DECISION_UPSTREAM_HTTP"
            assert state["primary_hits"] == 3

            with pytest.raises(AppError) as e_open:
                await client.decide(purpose="decision_default", state="S", questions=q_noul)
            assert e_open.value.code == "ERR_DECISION_CIRCUIT_OPEN"
            assert state["primary_hits"] == 3  # 0 extra HTTP calls while OPEN

            # With a distinct fallback configured, OPEN primary immediately routes to fallback!
            await _set_route(
                db,
                purpose="decision_default",
                provider_id="prov_cb_p",
                provider_key_id=k_p,
                model_id="jev-cb",
                fallback_provider_id="prov_cb_fb",
                fallback_provider_key_id=k_fb,
                fallback_model_id="gemini-decision-2",
            )
            res_fb = await client.decide(purpose="decision_default", state="S", questions=q_noul)
            assert res_fb.provider_id == "prov_cb_fb"
            assert state["primary_hits"] == 3
            assert state["fallback_hits"] == 1

            # Wait for cooldown expiry -> half-open probe succeeds and closes circuit
            state["mode"] = "ok"
            await asyncio.sleep(0.10)
            res_rec = await client.decide(purpose="decision_default", state="S", questions=q_noul)
            assert res_rec.provider_id == "prov_cb_p"
            assert state["primary_hits"] == 4

            # Re-open circuit and verify test_decision success clears circuit immediately
            state["mode"] = "fail_503"
            for _ in range(3):
                with pytest.raises(AppError):
                    await client.decide(purpose="decision_default", state="S", questions=q_noul, allow_fallback=False)
            assert client._check_circuit_open("prov_cb_p", "jev-cb") is not None
            state["mode"] = "ok"
            td_ok = await client.test_decision(provider_id="prov_cb_p", model_id="jev-cb", provider_key_id=k_p)
            assert td_ok["ok"] is True
            assert client._check_circuit_open("prov_cb_p", "jev-cb") is None

            # 2) Transient RemoteProtocolError fast-retries once and succeeds
            await _set_route(db, purpose="decision_default", provider_id="prov_tr", provider_key_id=k_tr, model_id="jev-tr")
            res_tr = await client.decide(purpose="decision_default", state="S", questions=q_noul, timeout_s=4.0)
            assert res_tr.answers["q1"].noul == pytest.approx(0.88)
            assert state["transient_attempts"] == 2
            tr_trace = await wi.get_trace(res_tr.trace_id)
            assert tr_trace is not None and tr_trace["response_meta"]["retries"] == 1

            # 3) Semaphore bounds max concurrent in-flight calls to 2
            await _set_route(db, purpose="decision_default", provider_id="prov_sem", provider_key_id=k_sem, model_id="jev-sem")
            await asyncio.gather(
                *(client.decide(purpose="decision_default", state=f"S{i}", questions=q_noul) for i in range(6))
            )
            assert max_observed == 2

            # 4) test_decision on disabled provider attaches clear notice
            td_dis = await client.test_decision(provider_id="prov_dis", model_id="jev-dis", provider_key_id=k_dis)
            assert td_dis["ok"] is True
            assert td_dis["provider_enabled"] is False
            assert "已停用" in str(td_dis["message"])
            assert "已停用" in str(td_dis["warning"])
        finally:
            await db.close()


@pytest.mark.asyncio
async def test_v15_task_cancel_writes_shielded_aborted_trace_without_tripping_circuit(
    tmp_path: Path,
) -> None:
    db, settings, secrets = await _setup_db_and_secrets(tmp_path)
    started = asyncio.Event()

    async def slow_handler(_request: httpx.Request) -> httpx.Response:
        started.set()
        await asyncio.sleep(5.0)
        return httpx.Response(200, json={"answers": {"q1": {"noul": 0.5}}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(slow_handler)) as stub_http:  # [STUB]
        try:
            k1 = await _insert_provider(
                db,
                secrets,
                provider_id="prov_shield",
                name="Shield",
                protocol="decision_systemone",
                base_url="https://shield.example.test/v1",
                models=["jev-shield"],
            )
            await _set_route(
                db,
                purpose="decision_default",
                provider_id="prov_shield",
                provider_key_id=k1,
                model_id="jev-shield",
            )
            wi = WireInspector(db, settings)
            client = DecisionClient(db, settings, secrets=secrets, wire_inspector=wi, http_client=stub_http)

            task = asyncio.create_task(
                client.decide(
                    purpose="decision_default",
                    state="Wait",
                    questions={"q1": DecisionQuestion(type="noul", instructions="Go?")},
                    character_id="char_cancel",
                    task="shield_test",
                )
            )
            await started.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

            # Allow shielded write to settle and verify aborted trace persisted & circuit NOT tripped
            await asyncio.sleep(0.05)
            traces = await wi.list_traces(purpose="decision_default", limit=5)
            assert len(traces) == 1
            assert traces[0]["status"] == "aborted"
            assert traces[0]["character_id"] == "char_cancel"
            assert traces[0]["manifest"]["task"] == "shield_test"
            assert client._circuit_failures == {}
        finally:
            await db.close()


# ---------------------------------------------------------------------------
# 19. Codex Review Regression Tests: P1-2 (Semaphore Deadline) & P2-1 (Half-Open Single Probe)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p1_2_semaphore_queue_timeout_post_acquire_budget_and_first_attempt_remaining(
    tmp_path: Path,
) -> None:
    db, settings, secrets = await _setup_db_and_secrets(tmp_path)
    primary_started = asyncio.Event()
    release_primary = asyncio.Event()
    hits = {"primary": 0, "fallback": 0}
    seen_read_timeouts: list[float] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        read_to = request.extensions.get("timeout", {}).get("read")
        if isinstance(read_to, (int, float)):
            seen_read_timeouts.append(float(read_to))
        if "fallback.example.test" in url:
            hits["fallback"] += 1
            return httpx.Response(200, json={"answers": {"q1": {"noul": 0.9}}})
        hits["primary"] += 1
        if hits["primary"] == 1:
            primary_started.set()
            await release_primary.wait()
        return httpx.Response(200, json={"answers": {"q1": {"noul": 0.6}}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as stub_http:  # [STUB]
        try:
            k_p = await _insert_provider(
                db,
                secrets,
                provider_id="prov_p12",
                name="P12 Primary",
                protocol="decision_systemone",
                base_url="https://p12.example.test/v1",
                models=["jev-p12"],
            )
            k_fb = await _insert_provider(
                db,
                secrets,
                provider_id="prov_p12_fb",
                name="P12 Fallback",
                protocol="decision_gemini",
                base_url="https://fallback.example.test/v1beta",
                models=["gemini-decision-2"],
            )
            await _set_route(
                db,
                purpose="decision_default",
                provider_id="prov_p12",
                provider_key_id=k_p,
                model_id="jev-p12",
                fallback_provider_id="prov_p12_fb",
                fallback_provider_key_id=k_fb,
                fallback_model_id="gemini-decision-2",
            )
            wi = WireInspector(db, settings)
            client = DecisionClient(
                db,
                settings,
                secrets=secrets,
                wire_inspector=wi,
                http_client=stub_http,
                max_concurrent=1,
                circuit_failure_threshold=2,
                circuit_cooldown_s=30.0,
            )
            q_noul = {"q1": DecisionQuestion(type="noul", instructions="Go?")}

            # Case A: Semaphore saturated -> queued caller fails fast on deadline,
            # does NOT trigger >=1.5s fallback, does NOT pollute circuit breaker!
            holder_task = asyncio.create_task(
                client.decide(purpose="decision_default", state="Hold", questions=q_noul, timeout_s=5.0)
            )
            await primary_started.wait()

            t0 = time.monotonic()
            with pytest.raises(AppError) as exc_q:
                await client.decide(
                    purpose="decision_default",
                    state="QueuedTimeout",
                    questions=q_noul,
                    timeout_s=0.5,
                )
            elapsed_q = time.monotonic() - t0
            assert exc_q.value.code == "ERR_DECISION_QUEUE_TIMEOUT"
            assert exc_q.value.status_code == 504
            assert elapsed_q < 1.1, f"Local queue timeout should fail fast without fallback stall (took {elapsed_q:.2f}s)"
            assert hits == {"primary": 1, "fallback": 0}
            assert client._circuit_failures == {}
            assert client._circuit_open_until == {}

            q_trace_id = exc_q.value.detail["trace_id"]
            q_trace = await wi.get_trace(q_trace_id)
            assert q_trace is not None
            assert q_trace["status"] == "error"
            assert q_trace["response_meta"]["error_code"] == "ERR_DECISION_QUEUE_TIMEOUT"

            release_primary.set()
            holder_res = await holder_task
            assert holder_res.provider_id == "prov_p12"

            # Case B: Permit acquired right before deadline (remaining_s <= 0.05) -> fails fast with 0 HTTP & 0 circuit pollution
            await client._concurrency_sem.acquire()

            async def _release_just_before_expiry() -> None:
                await asyncio.sleep(0.47)
                client._concurrency_sem.release()

            rel_task = asyncio.create_task(_release_just_before_expiry())
            try:
                with pytest.raises(AppError) as exc_post:
                    await client.decide(
                        purpose="decision_default",
                        state="PostSemExhausted",
                        questions=q_noul,
                        timeout_s=0.5,
                    )
            finally:
                await rel_task
            assert exc_post.value.code == "ERR_DECISION_QUEUE_TIMEOUT"
            assert exc_post.value.detail["stage"] in ("semaphore_queue", "post_semaphore_budget")
            assert hits == {"primary": 1, "fallback": 0}
            assert client._circuit_failures == {}

            # Case C: Permit held 0.6s out of timeout_s=2.0 -> first attempt uses remaining budget (~1.4s), NOT full 2.0s!
            seen_read_timeouts.clear()
            await client._concurrency_sem.acquire()

            async def _release_after_06s() -> None:
                await asyncio.sleep(0.6)
                client._concurrency_sem.release()

            rel_task_c = asyncio.create_task(_release_after_06s())
            try:
                res_c = await client.decide(
                    purpose="decision_default",
                    state="RemainingBudget",
                    questions=q_noul,
                    timeout_s=2.0,
                )
            finally:
                await rel_task_c
            assert res_c.provider_id == "prov_p12"
            assert len(seen_read_timeouts) == 1
            assert 0.5 <= seen_read_timeouts[0] <= 1.6, (
                f"Expected first attempt timeout to reflect remaining budget (~1.4s), got {seen_read_timeouts[0]:.3f}s"
            )
            assert not client._concurrency_sem.locked()
        finally:
            release_primary.set()
            await db.close()


@pytest.mark.asyncio
async def test_p2_1_half_open_single_probe_anti_herd_cancel_release_and_post_semaphore_recheck(
    tmp_path: Path,
) -> None:
    db, settings, secrets = await _setup_db_and_secrets(tmp_path)
    behavior: dict[str, Any] = {
        "mode": "503",
        "hits": 0,
        "gate": None,
        "started": None,
    }

    async def handler(_request: httpx.Request) -> httpx.Response:
        behavior["hits"] += 1
        started_ev = behavior.get("started")
        if isinstance(started_ev, asyncio.Event):
            started_ev.set()
        gate_ev = behavior.get("gate")
        if isinstance(gate_ev, asyncio.Event):
            await gate_ev.wait()
        if behavior["mode"] == "503":
            return httpx.Response(503, json={"error": {"message": "upstream down"}})
        return httpx.Response(200, json={"answers": {"q1": {"noul": 0.72}}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as stub_http:  # [STUB]
        try:
            k_p = await _insert_provider(
                db,
                secrets,
                provider_id="prov_ho",
                name="HalfOpen Primary",
                protocol="decision_systemone",
                base_url="https://ho.example.test/v1",
                models=["jev-ho"],
            )
            await _set_route(
                db,
                purpose="decision_default",
                provider_id="prov_ho",
                provider_key_id=k_p,
                model_id="jev-ho",
            )
            wi = WireInspector(db, settings)
            client = DecisionClient(
                db,
                settings,
                secrets=secrets,
                wire_inspector=wi,
                http_client=stub_http,
                max_concurrent=4,
                circuit_failure_threshold=2,
                circuit_cooldown_s=0.06,
            )
            q_noul = {"q1": DecisionQuestion(type="noul", instructions="Probe?")}

            # 1) Trip circuit OPEN with 2 failures, then wait for cooldown expiry
            for _ in range(2):
                with pytest.raises(AppError) as e:
                    await client.decide(purpose="decision_default", state="Fail", questions=q_noul)
                assert e.value.code == "ERR_DECISION_UPSTREAM_HTTP"
            assert behavior["hits"] == 2
            assert client._check_circuit_open("prov_ho", "jev-ho") is not None

            await asyncio.sleep(0.08)

            # 2) Anti-thundering-herd: 4 concurrent calls after cooldown -> ONLY 1 probe reaches upstream!
            probe_started = asyncio.Event()
            probe_gate = asyncio.Event()
            behavior["mode"] = "ok"
            behavior["started"] = probe_started
            behavior["gate"] = probe_gate

            probe_tasks = [
                asyncio.create_task(
                    client.decide(purpose="decision_default", state=f"Herd{i}", questions=q_noul)
                )
                for i in range(4)
            ]
            await probe_started.wait()
            await asyncio.sleep(0.03)

            assert behavior["hits"] == 3, f"Expected strictly 1 half-open probe, got {behavior['hits'] - 2}"
            assert ("prov_ho", "jev-ho") in client._circuit_probe_in_flight

            probe_gate.set()
            outcomes = await asyncio.gather(*probe_tasks, return_exceptions=True)
            successes = [o for o in outcomes if isinstance(o, DecisionResult)]
            circuit_errs = [
                o for o in outcomes if isinstance(o, AppError) and o.code == "ERR_DECISION_CIRCUIT_OPEN"
            ]
            assert len(successes) == 1
            assert len(circuit_errs) == 3
            assert all(e.detail.get("probe_in_flight") is True for e in circuit_errs)
            assert client._circuit_probe_in_flight == set()
            assert client._check_circuit_open("prov_ho", "jev-ho") is None

            # 3) Half-open probe CancelledError MUST release probe_in_flight without closing or stalling circuit
            behavior["mode"] = "503"
            behavior["started"] = None
            behavior["gate"] = None
            for _ in range(2):
                with pytest.raises(AppError):
                    await client.decide(purpose="decision_default", state="FailAgain", questions=q_noul)
            await asyncio.sleep(0.08)

            cancel_started = asyncio.Event()
            cancel_gate = asyncio.Event()
            behavior["started"] = cancel_started
            behavior["gate"] = cancel_gate

            cancel_probe = asyncio.create_task(
                client.decide(purpose="decision_default", state="CancelProbe", questions=q_noul)
            )
            await cancel_started.wait()
            assert ("prov_ho", "jev-ho") in client._circuit_probe_in_flight
            cancel_probe.cancel()
            with pytest.raises(asyncio.CancelledError):
                await cancel_probe
            assert client._circuit_probe_in_flight == set()

            # Next request can now probe and recover cleanly
            behavior["mode"] = "ok"
            behavior["started"] = None
            behavior["gate"] = None
            rec = await client.decide(purpose="decision_default", state="RecoverAfterCancel", questions=q_noul)
            assert rec.answers["q1"].noul == pytest.approx(0.72)
            assert client._circuit_probe_in_flight == set()

            # 4) Post-semaphore circuit re-check: queued waiter MUST NOT send HTTP if circuit opened while waiting!
            client_one = DecisionClient(
                db,
                settings,
                secrets=secrets,
                wire_inspector=wi,
                http_client=stub_http,
                max_concurrent=1,
                circuit_failure_threshold=1,
                circuit_cooldown_s=5.0,
            )
            behavior["hits"] = 0
            behavior["mode"] = "503"
            s1 = asyncio.Event()
            g1 = asyncio.Event()
            behavior["started"] = s1
            behavior["gate"] = g1

            first_task = asyncio.create_task(
                client_one.decide(purpose="decision_default", state="FirstFails", questions=q_noul)
            )
            await s1.wait()

            # Second task enters while circuit is still closed, queues on semaphore
            second_task = asyncio.create_task(
                client_one.decide(purpose="decision_default", state="QueuedBehind", questions=q_noul)
            )
            await asyncio.sleep(0.03)
            g1.set()

            with pytest.raises(AppError) as e_first:
                await first_task
            assert e_first.value.code == "ERR_DECISION_UPSTREAM_HTTP"

            with pytest.raises(AppError) as e_second:
                await second_task
            assert e_second.value.code == "ERR_DECISION_CIRCUIT_OPEN"
            assert behavior["hits"] == 1, "Queued waiter must re-check circuit after semaphore acquire and send 0 HTTP"
        finally:
            await db.close()
