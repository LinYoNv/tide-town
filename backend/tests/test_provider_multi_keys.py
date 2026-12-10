"""Unit & integration tests for Schema v3 and multi-key provider groups.

Covers:
1. Schema v2 -> v3 idempotent migration, legacy provider default key-group backfill,
   `generated_images` table creation, and DB-level FK `ON DELETE SET NULL`.
2. Multi-key group CRUD on a single relay provider: independent AES-256-GCM encryption,
   zero plaintext leakage in DB/API/logs, deduplicated order-preserving model aggregation,
   legacy top-level provider sync, and independent read-only probe ([STUB] upstream HTTP).
3. Model route binding with `provider_key_id` (including identical model names across two
   key groups), auto-match fallback for legacy routes, disabled-key fallback with warning,
   cross-provider misbinding HTTP 400 validation, auth 401 guard, and `apply-utility-default`.
4. `memory.retriever.EmbeddingClient._resolve_exact_route` hitting dedicated key groups
   for `embedding` and `rerank` (both explicit `provider_key_id` and model auto-match).
5. Deleting key groups (including last group) cleanly nullifies `model_routes.provider_key_id`
   and keeps `providers.api_key_enc` / `providers.models_json` synchronized.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from fastapi.responses import JSONResponse

from app.api.providers import UTILITY_TEXT_PURPOSES, router as providers_router
from app.auth.deps import require_auth
from app.auth.service import AuthService
from app.config import AppError, Settings
from app.db.crypto import ENC_PREFIX, SecretManager
from app.db.database import Database, utc_now_iso
from app.db.migrations import SCHEMA_VERSION, run_migrations
from app.llm.client import LLMClient, ResolvedRoute
from app.llm.wire_inspector import WireInspector
from app.memory.retriever import EmbeddingClient
from app.runtime import AppContainer


async def _setup_env(
    tmp_path: Path,
    *,
    bypass_auth: bool = True,
) -> tuple[Settings, Database, SecretManager, WireInspector, LLMClient, FastAPI]:
    settings = Settings(data_dir=tmp_path / "data", admin_password="TestPassword!2026")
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

    app = FastAPI()
    app.state.container = container

    @app.exception_handler(AppError)
    async def _handle_app_error(_request: Any, exc: AppError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content=exc.to_dict())

    if bypass_auth:
        app.dependency_overrides[require_auth] = lambda: {"authenticated": True}
    app.include_router(providers_router)
    return settings, db, secrets, inspector, llm_client, app


def _make_openai_sse(content: str) -> bytes:
    chunks = [
        "data: " + json.dumps({"choices": [{"delta": {"content": content}}]}, ensure_ascii=False) + "\n\n",
        "data: " + json.dumps({"choices": [{"delta": {}, "finish_reason": "stop"}]}, ensure_ascii=False) + "\n\n",
        "data: [DONE]\n\n",
    ]
    return "".join(chunks).encode("utf-8")


# ---------------------------------------------------------------------------
# 1. Schema v2 -> v3 idempotent migration, backfill & generated_images
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_schema_v2_to_v3_idempotent_migration_backfill_and_generated_images(tmp_path: Path) -> None:
    assert SCHEMA_VERSION >= 3

    settings = Settings(data_dir=tmp_path / "v2_upgrade")
    settings.ensure_data_dirs()
    secrets = SecretManager(settings.secret_path)
    legacy_secret = "sk-legacy-v2-key-7788"
    legacy_enc = secrets.encrypt(legacy_secret)
    now = utc_now_iso()

    # Build a realistic legacy v2 SQLite DB (no provider_keys, no generated_images, no model_routes.provider_key_id)
    raw = sqlite3.connect(settings.db_path)
    try:
        raw.executescript(
            f"""
            CREATE TABLE schema_migrations (
              version INTEGER PRIMARY KEY,
              applied_at TEXT NOT NULL
            );
            INSERT INTO schema_migrations (version, applied_at) VALUES (1, '{now}');
            INSERT INTO schema_migrations (version, applied_at) VALUES (2, '{now}');

            CREATE TABLE providers (
              id TEXT PRIMARY KEY,
              name TEXT NOT NULL,
              protocol TEXT NOT NULL CHECK (protocol IN ('openai_chat', 'openai_responses', 'gemini_native')),
              base_url TEXT NOT NULL,
              api_key_enc TEXT,
              is_aether_tunnel INTEGER NOT NULL DEFAULT 0,
              extra_headers_json TEXT NOT NULL DEFAULT '{{}}',
              models_json TEXT NOT NULL DEFAULT '[]',
              enabled INTEGER NOT NULL DEFAULT 1,
              created_at TEXT NOT NULL,
              updated_at TEXT NOT NULL
            );

            CREATE TABLE model_routes (
              purpose TEXT PRIMARY KEY,
              provider_id TEXT REFERENCES providers(id) ON DELETE SET NULL,
              model_id TEXT,
              params_json TEXT NOT NULL DEFAULT '{{}}',
              updated_at TEXT NOT NULL
            );

            INSERT INTO providers
              (id, name, protocol, base_url, api_key_enc, is_aether_tunnel,
               extra_headers_json, models_json, enabled, created_at, updated_at)
            VALUES
              ('prov_legacy_1', '旧版中转站', 'openai_chat', 'http://legacy.local/v1',
               '{legacy_enc}', 0, '{{}}', '["legacy-gpt", "legacy-mini"]', 1, '{now}', '{now}'),
              ('prov_legacy_nokey', '本地免密钥', 'openai_chat', 'http://ollama.local/v1',
               NULL, 0, '{{}}', '[]', 1, '{now}', '{now}');

            INSERT INTO model_routes (purpose, provider_id, model_id, params_json, updated_at)
            VALUES ('chat_main', 'prov_legacy_1', 'legacy-gpt', '{{"temperature": 0.7}}', '{now}');
            """
        )
        raw.commit()
    finally:
        raw.close()

    db = Database(settings.db_path)
    await db.connect()
    try:
        # Run twice to verify strict idempotency
        await run_migrations(db)
        await run_migrations(db)

        versions = {int(r["version"]) for r in await db.fetchall("SELECT version FROM schema_migrations")}
        assert {1, 2, 3}.issubset(versions)

        tables = {
            str(r["name"])
            for r in await db.fetchall("SELECT name FROM sqlite_master WHERE type='table'")
        }
        assert "provider_keys" in tables
        assert "generated_images" in tables

        indexes = {
            str(r["name"])
            for r in await db.fetchall("SELECT name FROM sqlite_master WHERE type='index'")
        }
        assert "idx_provider_keys_provider" in indexes
        assert "idx_generated_images_created" in indexes

        # Verify generated_images retains all v3 schema columns (compatible with v4+ additions like `kind`)
        gi_cols = {str(r["name"]) for r in await db.fetchall("PRAGMA table_info(generated_images)")}
        required_v3_cols = {
            "id",
            "character_id",
            "message_id",
            "backend_type",
            "model_id",
            "prompt",
            "negative_prompt",
            "params_json",
            "file_ext",
            "mime",
            "byte_size",
            "etag",
            "width",
            "height",
            "seed",
            "pinned",
            "created_at",
        }
        missing_v3_cols = required_v3_cols - gi_cols
        assert not missing_v3_cols, f"missing generated_images v3 columns: {sorted(missing_v3_cols)}"
        assert "kind" in gi_cols

        # Verify model_routes gained provider_key_id while preserving existing row
        mr_cols = {str(r["name"]) for r in await db.fetchall("PRAGMA table_info(model_routes)")}
        assert "provider_key_id" in mr_cols

        chat_route = await db.fetchone("SELECT * FROM model_routes WHERE purpose = 'chat_main'")
        assert chat_route is not None
        assert chat_route["provider_id"] == "prov_legacy_1"
        assert chat_route["model_id"] == "legacy-gpt"
        assert chat_route["provider_key_id"] is None

        # Verify both legacy providers were backfilled once with default key groups
        pkeys = await db.fetchall("SELECT * FROM provider_keys ORDER BY provider_id ASC")
        assert len(pkeys) == 2
        by_pid = {str(r["provider_id"]): r for r in pkeys}

        k1 = by_pid["prov_legacy_1"]
        assert k1["id"] == "pkey_prov_legacy_1"
        assert k1["name"] == "默认分组"
        assert k1["api_key_enc"] == legacy_enc
        assert json.loads(k1["models_json"]) == ["legacy-gpt", "legacy-mini"]
        assert k1["sort_order"] == 0
        assert k1["enabled"] == 1

        k2 = by_pid["prov_legacy_nokey"]
        assert k2["id"] == "pkey_prov_legacy_nokey"
        assert k2["name"] == "默认分组"
        assert k2["api_key_enc"] is None
        assert json.loads(k2["models_json"]) == []
        assert k2["enabled"] == 1

        # Legacy route (provider_key_id IS NULL) seamlessly resolves to backfilled default key
        wire = WireInspector(db, settings)
        llm_client = LLMClient(db, secrets, wire, settings)
        resolved = await llm_client.resolve_route("chat_main")
        assert isinstance(resolved, ResolvedRoute)
        assert resolved.provider["api_key"] == legacy_secret
        assert resolved.provider_key_id == "pkey_prov_legacy_1"
        assert resolved.provider_key_name == "默认分组"

        # Verify DB-level FK ON DELETE SET NULL works even on ALTER-upgraded v2 model_routes
        await db.execute_write(
            "UPDATE model_routes SET provider_key_id = ? WHERE purpose = 'chat_main'",
            ("pkey_prov_legacy_1",),
        )
        await db.execute_write("DELETE FROM provider_keys WHERE id = ?", ("pkey_prov_legacy_1",))
        after_del = await db.fetchone(
            "SELECT provider_id, provider_key_id, model_id FROM model_routes WHERE purpose = 'chat_main'"
        )
        assert after_del is not None
        assert after_del["provider_id"] == "prov_legacy_1"
        assert after_del["model_id"] == "legacy-gpt"
        assert after_del["provider_key_id"] is None
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 2. Multi-key group CRUD, secret isolation, model aggregation & independent probe
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_multi_key_groups_crud_secret_isolation_and_independent_probe(tmp_path: Path) -> None:
    settings, db, secrets, inspector, llm_client, app = await _setup_env(tmp_path)
    key_default = "sk-relay-default-1001"
    key_group_a = "sk-relay-groupA-2002"
    key_group_b = "sk-relay-groupB-3003"
    key_group_b_rotated = "sk-relay-groupB-4004"

    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as api:
            # Create single relay provider with legacy top-level params -> auto-creates default group
            r_create = await api.post(
                "/api/providers",
                json={
                    "id": "prov_relay",
                    "name": "统一中转站",
                    "protocol": "openai_chat",
                    "base_url": "http://mock-relay.local/v1",
                    "api_key": key_default,
                    "models": ["shared-model", "default-only"],
                },
            )
            assert r_create.status_code == 201
            prov = r_create.json()
            assert prov["has_key"] is True
            assert prov["key_hint"] == "****1001"
            assert prov["has_api_key"] is True
            assert prov["api_key_masked"] == "****1001"
            assert prov["models"] == ["shared-model", "default-only"]
            assert len(prov["key_groups"]) == 1
            default_gid = prov["key_groups"][0]["id"]
            assert prov["key_groups"][0]["name"] == "默认分组"
            assert prov["key_groups"][0]["has_api_key"] is True
            assert prov["key_groups"][0]["api_key_masked"] == "****1001"
            assert "api_key" not in prov["key_groups"][0]
            assert "api_key_enc" not in prov["key_groups"][0]

            # Add 2 additional independent key groups under the same relay provider
            r_add_a = await api.post(
                "/api/providers/prov_relay/keys",
                json={
                    "id": "pkey_main_a",
                    "name": "主力高配分组",
                    "api_key": key_group_a,
                    "models": ["shared-model", "claude-sonnet-4"],
                },
            )
            assert r_add_a.status_code == 201
            data_a = r_add_a.json()
            assert data_a["key_group"]["id"] == "pkey_main_a"
            assert data_a["key_group"]["has_api_key"] is True
            assert data_a["key_group"]["api_key_masked"] == "****2002"
            assert data_a["key_group"]["models"] == ["shared-model", "claude-sonnet-4"]
            assert key_group_a not in r_add_a.text

            r_add_b = await api.post(
                "/api/providers/prov_relay/keys",
                json={
                    "id": "pkey_cheap_b",
                    "name": "廉价小模型分组",
                    "api_key": key_group_b,
                    "models": ["shared-model", "gpt-4o-mini"],
                },
            )
            assert r_add_b.status_code == 201
            data_b = r_add_b.json()
            assert data_b["key_group"]["id"] == "pkey_cheap_b"
            assert data_b["key_group"]["api_key_masked"] == "****3003"
            # Deduplicated order-preserving union across all 3 enabled groups
            assert data_b["provider"]["models"] == [
                "shared-model",
                "default-only",
                "claude-sonnet-4",
                "gpt-4o-mini",
            ]
            assert len(data_b["provider"]["key_groups"]) == 3

            # Verify independent AES-256-GCM ciphertexts & zero plaintext on disk or API
            raw_keys = await db.fetchall(
                "SELECT id, api_key_enc FROM provider_keys WHERE provider_id = 'prov_relay'"
            )
            assert len(raw_keys) == 3
            encs = {str(r["id"]): str(r["api_key_enc"]) for r in raw_keys}
            assert all(v.startswith(ENC_PREFIX) for v in encs.values())
            assert len(set(encs.values())) == 3

            await db.conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            db_bytes = settings.db_path.read_bytes()
            for secret_val in (key_default, key_group_a, key_group_b):
                assert secret_val.encode("utf-8") not in db_bytes

            r_list = await api.get("/api/providers")
            assert r_list.status_code == 200
            for secret_val in (key_default, key_group_a, key_group_b):
                assert secret_val not in r_list.text

            # Independent read-only probe per key group ([STUB] upstream /v1/models via MockTransport)
            seen_auth_headers: list[str] = []

            def _probe_handler(request: httpx.Request) -> httpx.Response:
                assert str(request.url) == "http://mock-relay.local/v1/models"
                auth = request.headers.get("authorization", "")
                seen_auth_headers.append(auth)
                if auth == f"Bearer {key_group_a}":
                    return httpx.Response(200, json={"data": [{"id": "probe-only-a1"}, {"id": "probe-only-a2"}]})
                if auth == f"Bearer {key_group_b}":
                    return httpx.Response(200, json={"data": [{"id": "probe-only-b1"}]})
                return httpx.Response(401, json={"error": "bad key"})

            async with httpx.AsyncClient(transport=httpx.MockTransport(_probe_handler)) as mock_http:
                llm_client._http_client = mock_http
                try:
                    p_a = await api.post("/api/providers/prov_relay/keys/pkey_main_a/probe")
                    assert p_a.status_code == 200
                    pa_json = p_a.json()
                    assert pa_json["ok"] is True
                    assert pa_json["models"] == ["probe-only-a1", "probe-only-a2"]
                    assert pa_json["key_id"] == "pkey_main_a"
                    assert key_group_a not in p_a.text

                    p_b = await api.post("/api/providers/prov_relay/keys/pkey_cheap_b/probe")
                    assert p_b.status_code == 200
                    pb_json = p_b.json()
                    assert pb_json["ok"] is True
                    assert pb_json["models"] == ["probe-only-b1"]
                    assert pb_json["key_id"] == "pkey_cheap_b"
                    assert key_group_b not in p_b.text
                finally:
                    llm_client._http_client = None

            assert seen_auth_headers == [f"Bearer {key_group_a}", f"Bearer {key_group_b}"]

            # M1-04 invariant: probe MUST NOT write remote models to provider_keys or providers
            k_a_row = await db.fetchone("SELECT models_json FROM provider_keys WHERE id = 'pkey_main_a'")
            assert k_a_row is not None
            assert json.loads(k_a_row["models_json"]) == ["shared-model", "claude-sonnet-4"]
            p_row = await db.fetchone("SELECT models_json FROM providers WHERE id = 'prov_relay'")
            assert p_row is not None
            assert "probe-only-a1" not in p_row["models_json"]

            # Edit group B: rotate key, update models, conflict check, disable & re-enable
            r_conflict = await api.put(
                "/api/providers/prov_relay/keys/pkey_cheap_b",
                json={"api_key": "sk-x", "clear_api_key": True},
            )
            assert r_conflict.status_code == 400

            r_upd_b = await api.put(
                "/api/providers/prov_relay/keys/pkey_cheap_b",
                json={
                    "name": "廉价分组(已轮换)",
                    "api_key": key_group_b_rotated,
                    "models": ["shared-model", "deepseek-v3"],
                },
            )
            assert r_upd_b.status_code == 200
            assert r_upd_b.json()["key_group"]["name"] == "廉价分组(已轮换)"
            assert r_upd_b.json()["key_group"]["api_key_masked"] == "****4004"
            assert key_group_b_rotated not in r_upd_b.text
            assert "deepseek-v3" in r_upd_b.json()["provider"]["models"]
            assert "gpt-4o-mini" not in r_upd_b.json()["provider"]["models"]

            # Disable group B -> its exclusive model disappears from provider aggregated models
            r_dis_b = await api.put(
                "/api/providers/prov_relay/keys/pkey_cheap_b",
                json={"enabled": False},
            )
            assert r_dis_b.status_code == 200
            assert r_dis_b.json()["key_group"]["enabled"] is False
            assert "deepseek-v3" not in r_dis_b.json()["provider"]["models"]

            # Clear group B key
            r_clr_b = await api.put(
                "/api/providers/prov_relay/keys/pkey_cheap_b",
                json={"clear_api_key": True},
            )
            assert r_clr_b.status_code == 200
            assert r_clr_b.json()["key_group"]["has_api_key"] is False
            assert r_clr_b.json()["key_group"]["api_key_masked"] is None

            # Create provider directly with explicit key_groups payload
            r_direct = await api.post(
                "/api/providers",
                json={
                    "id": "prov_direct_groups",
                    "name": "直传多分组供应商",
                    "protocol": "openai_chat",
                    "base_url": "http://direct.local/v1",
                    "key_groups": [
                        {"id": "pkey_dir_1", "name": "分组一", "api_key": "sk-dir-1111", "models": ["m-a"]},
                        {"id": "pkey_dir_2", "name": "分组二", "api_key": "sk-dir-2222", "models": ["m-b"]},
                    ],
                },
            )
            assert r_direct.status_code == 201
            dir_json = r_direct.json()
            assert [g["id"] for g in dir_json["key_groups"]] == ["pkey_dir_1", "pkey_dir_2"]
            assert dir_json["models"] == ["m-a", "m-b"]
            assert dir_json["api_key_masked"] == "****1111"

            # Legacy PUT /api/providers/{id} updates default key group transparently
            r_legacy_put = await api.put(
                "/api/providers/prov_relay",
                json={"models": ["legacy-updated-model"]},
            )
            assert r_legacy_put.status_code == 200
            def_grp = next(g for g in r_legacy_put.json()["key_groups"] if g["id"] == default_gid)
            assert def_grp["models"] == ["legacy-updated-model"]
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 3. Route binding (same model across groups), 400 validation, apply-utility-default
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_routes_same_model_disambiguation_validation_and_apply_utility_default(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    settings, db, secrets, inspector, llm_client, app = await _setup_env(tmp_path)
    key_a = "sk-same-model-keyA-1111"
    key_b = "sk-same-model-keyB-2222"
    key_other = "sk-other-prov-9999"

    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as api:
            r1 = await api.post(
                "/api/providers",
                json={
                    "id": "prov_hub",
                    "name": "同名模型中转",
                    "protocol": "openai_chat",
                    "base_url": "http://hub.local/v1",
                    "key_groups": [
                        {
                            "id": "pkey_hub_a",
                            "name": "主力渠道",
                            "api_key": key_a,
                            "models": ["gemini-2.5-pro", "only-in-a"],
                        },
                        {
                            "id": "pkey_hub_b",
                            "name": "便宜渠道",
                            "api_key": key_b,
                            "models": ["gemini-2.5-pro", "only-in-b"],
                        },
                    ],
                },
            )
            assert r1.status_code == 201

            r2 = await api.post(
                "/api/providers",
                json={
                    "id": "prov_other",
                    "name": "另一供应商",
                    "protocol": "openai_chat",
                    "base_url": "http://other.local/v1",
                    "api_key": key_other,
                    "models": ["other-model"],
                },
            )
            assert r2.status_code == 201
            other_key_id = r2.json()["key_groups"][0]["id"]

            # Cross-provider misbinding MUST fail with HTTP 400
            r_cross = await api.put(
                "/api/model-routes",
                json={
                    "purpose": "chat_main",
                    "provider_id": "prov_hub",
                    "provider_key_id": other_key_id,
                    "model_id": "gemini-2.5-pro",
                },
            )
            assert r_cross.status_code == 400
            assert r_cross.json()["error"]["code"] == "ERR_PROVIDER_KEY_MISMATCH"

            # Nonexistent provider_key_id MUST fail with HTTP 400
            r_ghost = await api.put(
                "/api/model-routes",
                json={
                    "purpose": "chat_main",
                    "provider_id": "prov_hub",
                    "provider_key_id": "pkey_nonexistent",
                    "model_id": "gemini-2.5-pro",
                },
            )
            assert r_ghost.status_code == 400
            assert r_ghost.json()["error"]["code"] == "ERR_PROVIDER_KEY_NOT_FOUND"

            # provider_key_id without provider_id MUST fail with HTTP 400
            r_orphan = await api.put(
                "/api/model-routes",
                json={
                    "purpose": "chat_main",
                    "provider_id": None,
                    "provider_key_id": "pkey_hub_a",
                    "model_id": "gemini-2.5-pro",
                },
            )
            assert r_orphan.status_code == 400
            assert r_orphan.json()["error"]["code"] == "ERR_INVALID_PROVIDER_KEY"

            # Bind SAME model name ("gemini-2.5-pro") to TWO different key groups on same provider!
            r_bind = await api.put(
                "/api/model-routes",
                json={
                    "routes": [
                        {
                            "purpose": "chat_main",
                            "provider_id": "prov_hub",
                            "provider_key_id": "pkey_hub_a",
                            "model_id": "gemini-2.5-pro",
                        },
                        {
                            "purpose": "utility_default",
                            "provider_id": "prov_hub",
                            "provider_key_id": "pkey_hub_b",
                            "model_id": "gemini-2.5-pro",
                        },
                        {
                            # Legacy-style route without provider_key_id -> auto-matches group B by model_id
                            "purpose": "backstage",
                            "provider_id": "prov_hub",
                            "model_id": "only-in-b",
                        },
                    ]
                },
            )
            assert r_bind.status_code == 200
            route_map = {r["purpose"]: r for r in r_bind.json()["routes"]}
            assert route_map["chat_main"]["provider_key_id"] == "pkey_hub_a"
            assert route_map["chat_main"]["provider_key_name"] == "主力渠道"
            assert route_map["utility_default"]["provider_key_id"] == "pkey_hub_b"
            assert route_map["utility_default"]["provider_key_name"] == "便宜渠道"
            assert route_map["backstage"]["provider_key_id"] is None
            assert route_map["backstage"]["provider_key_name"] is None

            # Verify resolve_route picks exact distinct key for identical model_id
            res_main = await llm_client.resolve_route("chat_main")
            assert res_main.provider_key_id == "pkey_hub_a"
            assert res_main.provider_key_name == "主力渠道"
            assert res_main.provider["api_key"] == key_a
            # Backwards-compatible 3-tuple unpacking
            p_m, m_m, _params_m = res_main
            assert p_m["api_key"] == key_a and m_m == "gemini-2.5-pro"

            res_util = await llm_client.resolve_route("utility_default")
            assert res_util.provider_key_id == "pkey_hub_b"
            assert res_util.provider_key_name == "便宜渠道"
            assert res_util.provider["api_key"] == key_b

            # Unconfigured utility purpose inherits utility_default's provider_key_id
            res_fb = await llm_client.resolve_route("schedule_planner")
            assert res_fb.provider_key_id == "pkey_hub_b"
            assert res_fb.provider["api_key"] == key_b

            # Null provider_key_id auto-matches group whose models_json contains model_id
            res_auto = await llm_client.resolve_route("backstage")
            assert res_auto.provider_key_id == "pkey_hub_b"
            assert res_auto.provider["api_key"] == key_b

            # End-to-end outbound Authorization header verification ([STUB] upstream completions via MockTransport)
            captured_auth: list[str] = []

            def _chat_handler(request: httpx.Request) -> httpx.Response:
                assert str(request.url) == "http://hub.local/v1/chat/completions"
                captured_auth.append(request.headers.get("authorization", ""))
                return httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=_make_openai_sse("ok"),
                )

            async with httpx.AsyncClient(transport=httpx.MockTransport(_chat_handler)) as mock_http:
                llm_client._http_client = mock_http
                try:
                    out_main = await llm_client.complete(
                        purpose="chat_main",
                        system_prompt="sys",
                        messages=[{"role": "user", "content": "hi"}],
                        manifest={},
                    )
                    out_util = await llm_client.complete(
                        purpose="schedule_planner",
                        system_prompt="sys",
                        messages=[{"role": "user", "content": "hi"}],
                        manifest={},
                    )
                finally:
                    llm_client._http_client = None

            assert captured_auth == [f"Bearer {key_a}", f"Bearer {key_b}"]
            assert out_main.provider_key_id == "pkey_hub_a"
            assert out_main.provider_key_name == "主力渠道"
            assert out_util.provider_key_id == "pkey_hub_b"
            assert out_util.provider_key_name == "便宜渠道"

            # Wire trace MUST redact keys
            trace = await inspector.get_trace(out_main.trace_id)
            assert trace is not None
            assert trace["wire_request"]["headers"]["Authorization"] == "[REDACTED]"
            assert key_a not in json.dumps(trace)

            # apply-utility-default copies utility_default's provider_key_id to all 7 utility text purposes
            r_apply = await api.post("/api/model-routes/apply-utility-default")
            assert r_apply.status_code == 200
            applied_map = {r["purpose"]: r for r in r_apply.json()["routes"]}
            for purpose in UTILITY_TEXT_PURPOSES:
                assert applied_map[purpose]["provider_id"] == "prov_hub"
                assert applied_map[purpose]["provider_key_id"] == "pkey_hub_b"
                assert applied_map[purpose]["provider_key_name"] == "便宜渠道"
                assert applied_map[purpose]["model_id"] == "gemini-2.5-pro"

            # chat_main, embedding, rerank MUST remain untouched
            assert applied_map["chat_main"]["provider_key_id"] == "pkey_hub_a"
            assert applied_map["embedding"]["provider_id"] is None
            assert applied_map["rerank"]["provider_id"] is None

            # Disabling group B logs clear warning (with zero plaintext secret) and falls back to enabled group A
            r_dis = await api.put("/api/providers/prov_hub/keys/pkey_hub_b", json={"enabled": False})
            assert r_dis.status_code == 200

            with caplog.at_level(logging.WARNING, logger="app.llm.client"):
                res_fallback = await llm_client.resolve_route("utility_default")
            assert res_fallback.provider_key_id == "pkey_hub_a"
            assert res_fallback.provider["api_key"] == key_a
            assert any("pkey_hub_b" in rec.message and "已禁用" in rec.message for rec in caplog.records)
            assert all(key_a not in rec.message and key_b not in rec.message for rec in caplog.records)
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 4. memory/retriever EmbeddingClient._resolve_exact_route multi-key support
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_memory_retriever_exact_route_uses_dedicated_key_group(tmp_path: Path) -> None:
    settings, db, secrets, inspector, llm_client, app = await _setup_env(tmp_path)
    key_chat = "sk-hub-chat-1111"
    key_embed = "sk-hub-embed-5555"

    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as api:
            r_prov = await api.post(
                "/api/providers",
                json={
                    "id": "prov_unified",
                    "name": "全能中转",
                    "protocol": "openai_chat",
                    "base_url": "http://unified.local/v1",
                    "key_groups": [
                        {
                            "id": "pkey_chat",
                            "name": "对话 Key",
                            "api_key": key_chat,
                            "models": ["claude-sonnet-4"],
                        },
                        {
                            "id": "pkey_embed",
                            "name": "向量与重排 Key",
                            "api_key": key_embed,
                            "models": ["text-embedding-3-small", "bge-reranker-v2"],
                        },
                    ],
                },
            )
            assert r_prov.status_code == 201

            # Explicit binding for embedding; model auto-match (provider_key_id=None) for rerank
            r_routes = await api.put(
                "/api/model-routes",
                json={
                    "routes": [
                        {
                            "purpose": "embedding",
                            "provider_id": "prov_unified",
                            "provider_key_id": "pkey_embed",
                            "model_id": "text-embedding-3-small",
                        },
                        {
                            "purpose": "rerank",
                            "provider_id": "prov_unified",
                            "model_id": "bge-reranker-v2",
                        },
                    ]
                },
            )
            assert r_routes.status_code == 200

        emb_client = EmbeddingClient(db=db, settings=settings, llm_client=llm_client)

        emb_resolved = await emb_client._resolve_exact_route("embedding")
        assert emb_resolved is not None
        emb_prov, emb_model, _ = emb_resolved
        assert emb_model == "text-embedding-3-small"
        assert emb_prov["api_key"] == key_embed
        assert emb_prov["provider_key_id"] == "pkey_embed"
        assert emb_prov["provider_key_name"] == "向量与重排 Key"

        rerank_resolved = await emb_client._resolve_exact_route("rerank")
        assert rerank_resolved is not None
        rr_prov, rr_model, _ = rerank_resolved
        assert rr_model == "bge-reranker-v2"
        assert rr_prov["api_key"] == key_embed
        assert rr_prov["provider_key_id"] == "pkey_embed"

        # Verify actual HTTP headers dispatched by embed_texts & rerank ([STUB] upstream via MockTransport)
        seen_headers: list[tuple[str, str]] = []

        def _unified_handler(request: httpx.Request) -> httpx.Response:
            seen_headers.append((request.url.path, request.headers.get("authorization", "")))
            if request.url.path == "/v1/embeddings":
                return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0, 0.0, 0.0]}]})
            if request.url.path == "/v1/rerank":
                return httpx.Response(200, json={"results": [{"index": 0, "relevance_score": 0.9}]})
            return httpx.Response(404)

        async with httpx.AsyncClient(transport=httpx.MockTransport(_unified_handler)) as mock_http:
            emb_client._http_client = mock_http
            try:
                emb_out = await emb_client.embed_texts(["hello"])
                assert emb_out is not None
                rr_out = await emb_client.rerank("hello", ["doc0"])
                assert rr_out == {0: 0.9}
            finally:
                emb_client._http_client = None

        assert seen_headers == [
            ("/v1/embeddings", f"Bearer {key_embed}"),
            ("/v1/rerank", f"Bearer {key_embed}"),
        ]
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 5. Key group deletion nulls model_routes.provider_key_id + syncs provider + auth guard
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_delete_key_group_nulls_route_and_syncs_provider_summary(tmp_path: Path) -> None:
    settings, db, secrets, inspector, llm_client, app = await _setup_env(tmp_path)

    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as api:
            r_prov = await api.post(
                "/api/providers",
                json={
                    "id": "prov_del",
                    "name": "待删分组供应商",
                    "protocol": "openai_chat",
                    "base_url": "http://del.local/v1",
                    "key_groups": [
                        {"id": "pkey_del_1", "name": "分组1", "api_key": "sk-del-1111", "models": ["m1"]},
                        {"id": "pkey_del_2", "name": "分组2", "api_key": "sk-del-2222", "models": ["m2"]},
                    ],
                },
            )
            assert r_prov.status_code == 201

            r_bind = await api.put(
                "/api/model-routes",
                json={
                    "purpose": "chat_main",
                    "provider_id": "prov_del",
                    "provider_key_id": "pkey_del_2",
                    "model_id": "m2",
                },
            )
            assert r_bind.status_code == 200

            # Delete bound group 2 -> chat_main.provider_key_id safely becomes NULL
            r_del_2 = await api.delete("/api/providers/prov_del/keys/pkey_del_2")
            assert r_del_2.status_code == 200
            d2 = r_del_2.json()
            assert d2["ok"] is True
            assert d2["deleted_id"] == "pkey_del_2"
            assert [g["id"] for g in d2["provider"]["key_groups"]] == ["pkey_del_1"]
            assert d2["provider"]["models"] == ["m1"]
            assert d2["provider"]["api_key_masked"] == "****1111"

            routes = {r["purpose"]: r for r in (await api.get("/api/model-routes")).json()["routes"]}
            assert routes["chat_main"]["provider_id"] == "prov_del"
            assert routes["chat_main"]["model_id"] == "m2"
            assert routes["chat_main"]["provider_key_id"] is None
            assert routes["chat_main"]["provider_key_name"] is None

            # Delete last remaining group 1 -> providers.api_key_enc & models_json cleanly synced empty
            r_del_1 = await api.delete("/api/providers/prov_del/keys/pkey_del_1")
            assert r_del_1.status_code == 200
            p_empty = r_del_1.json()["provider"]
            assert p_empty["key_groups"] == []
            assert p_empty["has_key"] is False
            assert p_empty["key_hint"] is None
            assert p_empty["has_api_key"] is False
            assert p_empty["api_key_masked"] is None
            assert p_empty["models"] == []

            raw_prov = await db.fetchone("SELECT api_key_enc, models_json FROM providers WHERE id = 'prov_del'")
            assert raw_prov is not None
            assert raw_prov["api_key_enc"] is None
            assert json.loads(raw_prov["models_json"]) == []

            # Deleting nonexistent key group returns 404
            r_404 = await api.delete("/api/providers/prov_del/keys/pkey_missing")
            assert r_404.status_code == 404
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_key_group_endpoints_require_auth(tmp_path: Path) -> None:
    _, db, _, _, _, app = await _setup_env(tmp_path, bypass_auth=False)
    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as api:
            checks = [
                ("GET", "/api/providers/p1/keys", None),
                ("POST", "/api/providers/p1/keys", {"name": "g1"}),
                ("PUT", "/api/providers/p1/keys/k1", {"name": "g2"}),
                ("DELETE", "/api/providers/p1/keys/k1", None),
                ("POST", "/api/providers/p1/keys/k1/probe", None),
            ]
            for method, path, body in checks:
                resp = await api.request(method, path, json=body)
                assert resp.status_code == 401, f"Expected 401 for {method} {path}, got {resp.status_code}"
                assert resp.json()["error"]["code"] == "ERR_UNAUTHORIZED"
    finally:
        await db.close()
