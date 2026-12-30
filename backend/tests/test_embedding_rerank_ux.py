"""Tests for Embedding/Rerank proxy_url passthrough and POST /api/model-routes/{purpose}/test."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx
from fastapi import FastAPI
from fastapi.responses import JSONResponse

from app.api.providers import router as providers_router
from app.auth.deps import require_auth
from app.config import AppError, Settings
from app.db.crypto import SecretManager
from app.db.database import Database, utc_now_iso
from app.db.migrations import SCHEMA_VERSION, run_migrations
from app.llm.client import LLMClient
from app.llm.decision_client import DecisionClient
from app.llm.wire_inspector import WireInspector
from app.main import create_app
from app.memory.retriever import EmbeddingClient, MemoryRetriever
from app.runtime import AppContainer


async def _setup_stack(
    tmp_path: Path,
    *,
    attach_memory_retriever: bool = True,
    attach_decision_client: bool = True,
    http_client: httpx.AsyncClient | None = None,
) -> tuple[FastAPI, AppContainer, Database, SecretManager]:
    cfg = Settings(data_dir=tmp_path / "data")
    cfg.ensure_data_dirs()
    db = Database(cfg.db_path)
    await db.connect()
    await run_migrations(db)
    secrets = SecretManager(cfg.secret_path)
    wire = WireInspector(db=db, settings=cfg)
    llm_client = LLMClient(db=db, secrets=secrets, wire_inspector=wire, settings=cfg, http_client=http_client)
    decision_client = (
        DecisionClient(
            db=db,
            settings=cfg,
            secrets=secrets,
            wire_inspector=wire,
            http_client=http_client,
        )
        if attach_decision_client
        else None
    )
    retriever = (
        MemoryRetriever(db=db, settings=cfg, llm_client=llm_client)
        if attach_memory_retriever
        else None
    )
    container = AppContainer(
        settings=cfg,
        db=db,
        secrets=secrets,
        wire_inspector=wire,
        llm_client=llm_client,
        decision_client=decision_client,
        memory_retriever=retriever,
    )

    app = FastAPI()
    app.state.container = container

    @app.exception_handler(AppError)
    async def _handle_app_error(_request: Any, exc: AppError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content=exc.to_dict())

    app.dependency_overrides[require_auth] = lambda: {"authenticated": True}
    app.include_router(providers_router)
    return app, container, db, secrets


async def _insert_provider(
    db: Database,
    secrets: SecretManager,
    *,
    provider_id: str,
    name: str | None = None,
    protocol: str = "openai_chat",
    base_url: str = "https://emb.example.test/v1",
    api_key: str = "sk-embed-secret-1234",
    enabled: int = 1,
    proxy_url: str | None = None,
) -> None:
    now = utc_now_iso()
    enc = secrets.encrypt(api_key) if api_key else None
    if proxy_url is not None:
        await db.execute_write(
            """
            INSERT INTO providers
              (id, name, protocol, base_url, api_key_enc, enabled, proxy_url, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
              name = excluded.name,
              protocol = excluded.protocol,
              base_url = excluded.base_url,
              api_key_enc = excluded.api_key_enc,
              enabled = excluded.enabled,
              proxy_url = excluded.proxy_url,
              updated_at = excluded.updated_at
            """,
            (provider_id, name or provider_id, protocol, base_url, enc, enabled, proxy_url, now, now),
        )
    else:
        await db.execute_write(
            """
            INSERT INTO providers
              (id, name, protocol, base_url, api_key_enc, enabled, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
              name = excluded.name,
              protocol = excluded.protocol,
              base_url = excluded.base_url,
              api_key_enc = excluded.api_key_enc,
              enabled = excluded.enabled,
              updated_at = excluded.updated_at
            """,
            (provider_id, name or provider_id, protocol, base_url, enc, enabled, now, now),
        )


async def _set_route(
    db: Database,
    *,
    purpose: str,
    provider_id: str | None,
    model_id: str | None,
    provider_key_id: str | None = None,
    params: dict[str, Any] | None = None,
) -> None:
    now = utc_now_iso()
    await db.execute_write(
        """
        INSERT INTO model_routes (purpose, provider_id, provider_key_id, model_id, params_json, updated_at)
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(purpose) DO UPDATE SET
          provider_id = excluded.provider_id,
          provider_key_id = excluded.provider_key_id,
          model_id = excluded.model_id,
          params_json = excluded.params_json,
          updated_at = excluded.updated_at
        """,
        (purpose, provider_id, provider_key_id, model_id, json.dumps(params or {}), now),
    )


class _RecordingAsyncClient:
    """Minimal httpx.AsyncClient drop-in recording constructor kwargs (e.g. proxy) and calls."""

    def __init__(
        self,
        responses: list[httpx.Response],
        records: list[dict[str, Any]],
        **kwargs: Any,
    ) -> None:
        self._responses = responses
        self._record: dict[str, Any] = {
            "kwargs": dict(kwargs),
            "requests": [],
            "closed": False,
        }
        records.append(self._record)

    async def post(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        json: Any = None,
        **extra: Any,
    ) -> httpx.Response:
        self._record["requests"].append({"url": url, "headers": dict(headers or {}), "json": json})
        assert self._responses, f"Unexpected POST to {url}"
        return self._responses.pop(0)

    async def aclose(self) -> None:
        self._record["closed"] = True


# ---------------------------------------------------------------------------
# 1. Proxy URL passthrough (embed_texts & rerank)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_embed_texts_and_rerank_passthrough_provider_proxy_url(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When provider row carries proxy_url, embed_texts & rerank forward normalized proxy= (and omit when empty)."""
    _, container, db, secrets = await _setup_stack(tmp_path)
    try:
        # Simulate schema with providers.proxy_url column
        await db.execute_write("ALTER TABLE providers ADD COLUMN proxy_url TEXT DEFAULT ''")

        await _insert_provider(
            db,
            secrets,
            provider_id="p_http_proxy",
            base_url="https://emb-proxy.example.test/v1",
            proxy_url="http://127.0.0.1:7890",
        )
        await _insert_provider(
            db,
            secrets,
            provider_id="p_socks_proxy",
            base_url="https://rerank-proxy.example.test/v1",
            proxy_url="socks5://127.0.0.1:1080",
        )
        await _insert_provider(
            db,
            secrets,
            provider_id="p_direct",
            base_url="https://direct.example.test/v1",
            proxy_url="   ",
        )

        records: list[dict[str, Any]] = []
        queued_responses: list[httpx.Response] = [
            httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0, 0.0, 0.0]}]}),
            httpx.Response(200, json={"results": [{"index": 0, "relevance_score": 0.91}]}),
            httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.0, 1.0]}]}),
            httpx.Response(200, json={"results": [{"index": 0, "relevance_score": 0.77}]}),
            httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0, 0.0]}]}),
        ]
        real_async_client = httpx.AsyncClient

        monkeypatch.setattr(
            httpx,
            "AsyncClient",
            lambda **kwargs: _RecordingAsyncClient(queued_responses, records, **kwargs),
        )

        emb_client = EmbeddingClient(db=db, settings=container.settings, secrets=secrets)

        # (a) Non-empty HTTP proxy on embedding
        await _set_route(db, purpose="embedding", provider_id="p_http_proxy", model_id="BAAI/bge-m3")
        resolved_emb = await emb_client._resolve_provider_for_purpose("embedding")
        assert resolved_emb is not None
        assert resolved_emb[0]["proxy_url"] == "http://127.0.0.1:7890"

        res = await emb_client.embed_texts(["hello proxy"])
        assert res is not None
        assert res[0] == "BAAI/bge-m3"
        assert len(records) == 1
        assert records[0]["kwargs"]["proxy"] == "http://127.0.0.1:7890"
        assert records[0]["closed"] is True

        # (b) Non-empty socks5:// proxy on rerank -> normalized to socks5h://
        await _set_route(db, purpose="rerank", provider_id="p_socks_proxy", model_id="BAAI/bge-reranker-v2-m3")
        resolved_rr = await emb_client._resolve_provider_for_purpose("rerank")
        assert resolved_rr is not None
        assert resolved_rr[0]["proxy_url"] == "socks5h://127.0.0.1:1080"

        scores = await emb_client.rerank("拿铁", ["街角咖啡馆的拿铁"])
        assert scores == {0: pytest.approx(0.91)}
        assert len(records) == 2
        assert records[1]["kwargs"]["proxy"] == "socks5h://127.0.0.1:1080"
        assert records[1]["closed"] is True

        # (c) Empty / whitespace proxy -> proxy kwarg NOT passed to httpx.AsyncClient
        await _set_route(db, purpose="embedding", provider_id="p_direct", model_id="text-embedding-3-small")
        await _set_route(db, purpose="rerank", provider_id="p_direct", model_id="jina-reranker-v2")
        res_direct = await emb_client.embed_texts(["direct call"])
        rr_direct = await emb_client.rerank("雨夜", ["深夜雨声"])
        assert res_direct is not None
        assert rr_direct == {0: pytest.approx(0.77)}
        assert len(records) == 4
        assert "proxy" not in records[2]["kwargs"]
        assert "proxy" not in records[3]["kwargs"]
        assert records[2]["closed"] is True
        assert records[3]["closed"] is True

        # (d) Even when a shared non-proxy http_client is attached, non-empty proxy still spawns proxied client
        shared_client = real_async_client(timeout=httpx.Timeout(10.0))
        try:
            emb_with_shared = EmbeddingClient(
                db=db,
                settings=container.settings,
                secrets=secrets,
                http_client=shared_client,
            )
            await _set_route(db, purpose="embedding", provider_id="p_http_proxy", model_id="BAAI/bge-m3")
            res_shared = await emb_with_shared.embed_texts(["shared pool override"])
            assert res_shared is not None
            assert len(records) == 5
            assert records[4]["kwargs"]["proxy"] == "http://127.0.0.1:7890"
            assert records[4]["closed"] is True
        finally:
            await shared_client.aclose()
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_embed_texts_and_rerank_route_params_proxy_on_standard_schema(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On standard schema without providers.proxy_url column, route params_json proxy_url works cleanly."""
    _, container, db, secrets = await _setup_stack(tmp_path)
    try:
        await _insert_provider(
            db,
            secrets,
            provider_id="p_std",
            base_url="https://std.example.test/v1",
        )
        await _set_route(
            db,
            purpose="embedding",
            provider_id="p_std",
            model_id="BAAI/bge-m3",
            params={"proxy_url": "http://127.0.0.1:8899"},
        )
        await _set_route(
            db,
            purpose="rerank",
            provider_id="p_std",
            model_id="BAAI/bge-reranker-v2-m3",
            params={},
        )

        records: list[dict[str, Any]] = []
        queued_responses: list[httpx.Response] = [
            httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.6, 0.8]}]}),
            httpx.Response(200, json={"data": [{"index": 0, "score": 0.85}]}),
        ]
        monkeypatch.setattr(
            httpx,
            "AsyncClient",
            lambda **kwargs: _RecordingAsyncClient(queued_responses, records, **kwargs),
        )

        emb_client = EmbeddingClient(db=db, settings=container.settings, secrets=secrets)
        emb_res = await emb_client.embed_texts(["standard schema"])
        rr_res = await emb_client.rerank("测试", ["文档一"])

        assert emb_res is not None
        assert rr_res == {0: pytest.approx(0.85)}
        assert len(records) == 2
        assert records[0]["kwargs"]["proxy"] == "http://127.0.0.1:8899"
        assert "proxy" not in records[1]["kwargs"]
        assert records[0]["closed"] is True
        assert records[1]["closed"] is True
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 2. POST /api/model-routes/embedding/test
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_api_embedding_route_test_openai_success_and_url_redaction(tmp_path: Path) -> None:
    app, _, db, secrets = await _setup_stack(tmp_path)
    try:
        secret_q = "super-secret-query-999"
        secret_key = "sk-openai-emb-secret-888"
        await _insert_provider(
            db,
            secrets,
            provider_id="prov_openai_emb",
            protocol="openai_chat",
            base_url=f"https://api.openai.example.test/v1?api_key={secret_q}",
            api_key=secret_key,
        )
        await _set_route(
            db,
            purpose="embedding",
            provider_id="prov_openai_emb",
            model_id="text-embedding-3-small",
        )

        seen_payloads: list[dict[str, Any]] = []

        def _handler(request: httpx.Request) -> httpx.Response:
            assert request.headers.get("authorization") == f"Bearer {secret_key}"
            seen_payloads.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(
                200,
                json={"data": [{"index": 0, "embedding": [0.2, 0.4, 0.6, 0.8]}]},
            )

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as api:
            with respx.mock(assert_all_called=True) as mock_http:
                mock_http.post(
                    f"https://api.openai.example.test/v1/embeddings?api_key={secret_q}"
                ).mock(side_effect=_handler)
                resp = await api.post("/api/model-routes/embedding/test")

        assert resp.status_code == 200
        body = resp.json()
        assert body["ok"] is True
        assert body["purpose"] == "embedding"
        assert body["provider_id"] == "prov_openai_emb"
        assert body["model_id"] == "text-embedding-3-small"
        assert body["dimensions"] == 4
        assert body["status_code"] == 200
        assert body["latency_ms"] >= 0
        assert body["message"] == "已连通 · 4 维"
        assert body["error"] is None
        assert body["endpoint_url"] == "https://api.openai.example.test/v1/embeddings?api_key=[REDACTED]"
        assert secret_q not in resp.text
        assert secret_key not in resp.text

        assert seen_payloads == [
            {
                "model": "text-embedding-3-small",
                "input": ["tide town embedding connectivity check"],
            }
        ]

        # Pure connectivity check must never write to memories / memory_embeddings
        mem_cnt = await db.fetchone("SELECT COUNT(*) AS cnt FROM memories")
        emb_cnt = await db.fetchone("SELECT COUNT(*) AS cnt FROM memory_embeddings")
        assert mem_cnt is not None and int(mem_cnt["cnt"]) == 0
        assert emb_cnt is not None and int(emb_cnt["cnt"]) == 0
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_api_embedding_route_test_gemini_native_batch_embed_contents(tmp_path: Path) -> None:
    app, _, db, secrets = await _setup_stack(tmp_path)
    try:
        gem_key = "gem-api-key-777"
        query_secret = "gem-query-secret-555"
        await _insert_provider(
            db,
            secrets,
            provider_id="prov_gemini",
            protocol="gemini_native",
            base_url=f"https://generativelanguage.example.test/v1beta?key={query_secret}",
            api_key=gem_key,
        )
        await _set_route(
            db,
            purpose="embedding",
            provider_id="prov_gemini",
            model_id="models/text-embedding-004",
        )

        seen_bodies: list[dict[str, Any]] = []

        def _gem_handler(request: httpx.Request) -> httpx.Response:
            assert request.headers.get("x-goog-api-key") == gem_key
            seen_bodies.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(
                200,
                json={"embeddings": [{"values": [0.1, 0.2, 0.9]}]},
            )

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as api:
            with respx.mock(assert_all_called=True) as mock_http:
                mock_http.post(
                    f"https://generativelanguage.example.test/v1beta/models/text-embedding-004:batchEmbedContents?key={query_secret}"
                ).mock(side_effect=_gem_handler)
                resp = await api.post("/api/model-routes/embedding/test", json={})

        assert resp.status_code == 200
        body = resp.json()
        assert body["ok"] is True
        assert body["purpose"] == "embedding"
        assert body["provider_id"] == "prov_gemini"
        assert body["model_id"] == "models/text-embedding-004"
        assert body["dimensions"] == 3
        assert body["message"] == "已连通 · 3 维"
        assert (
            body["endpoint_url"]
            == "https://generativelanguage.example.test/v1beta/models/text-embedding-004:batchEmbedContents?key=[REDACTED]"
        )
        assert query_secret not in resp.text
        assert gem_key not in resp.text

        assert seen_bodies == [
            {
                "requests": [
                    {
                        "model": "models/text-embedding-004",
                        "content": {"parts": [{"text": "tide town embedding connectivity check"}]},
                    }
                ]
            }
        ]
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_api_embedding_route_test_unconfigured_and_upstream_errors_no_500(tmp_path: Path) -> None:
    app, _, db, secrets = await _setup_stack(tmp_path)
    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as api:
            # 1) Unconfigured route -> ok=False, never 500
            r_uncfg = await api.post("/api/model-routes/embedding/test")
            assert r_uncfg.status_code == 200
            d_uncfg = r_uncfg.json()
            assert d_uncfg["ok"] is False
            assert d_uncfg["purpose"] == "embedding"
            assert d_uncfg["status_code"] is None
            assert d_uncfg["error"]

            # 2) Disabled provider -> ok=False
            await _insert_provider(
                db,
                secrets,
                provider_id="prov_disabled",
                base_url="https://disabled.example.test/v1",
                enabled=0,
            )
            await _set_route(db, purpose="embedding", provider_id="prov_disabled", model_id="BAAI/bge-m3")
            r_dis = await api.post("/api/model-routes/embedding/test")
            assert r_dis.status_code == 200
            assert r_dis.json()["ok"] is False
            assert "禁用" in r_dis.json()["error"]

            # 3) Upstream HTTP 401 & 404 & ReadTimeout -> ok=False with clear diagnostics, never 500
            await _insert_provider(
                db,
                secrets,
                provider_id="prov_err",
                base_url="https://err.example.test/v1",
                enabled=1,
            )
            await _set_route(db, purpose="embedding", provider_id="prov_err", model_id="BAAI/bge-m3")

            with respx.mock(assert_all_called=True) as mock_http:
                mock_http.post("https://err.example.test/v1/embeddings").mock(
                    return_value=httpx.Response(401, json={"error": {"message": "Invalid API key provided"}})
                )
                r_401 = await api.post("/api/model-routes/embedding/test")
            assert r_401.status_code == 200
            d_401 = r_401.json()
            assert d_401["ok"] is False
            assert d_401["status_code"] == 401
            assert "Invalid API key provided" in d_401["error"]

            with respx.mock(assert_all_called=True) as mock_http:
                mock_http.post("https://err.example.test/v1/embeddings").mock(
                    return_value=httpx.Response(404, json={"detail": "model not found"})
                )
                r_404 = await api.post("/api/model-routes/embedding/test")
            assert r_404.status_code == 200
            d_404 = r_404.json()
            assert d_404["ok"] is False
            assert d_404["status_code"] == 404
            assert "model not found" in d_404["error"]

            with respx.mock(assert_all_called=True) as mock_http:
                mock_http.post("https://err.example.test/v1/embeddings").mock(
                    side_effect=httpx.ReadTimeout("upstream timed out")
                )
                r_to = await api.post("/api/model-routes/embedding/test")
            assert r_to.status_code == 200
            d_to = r_to.json()
            assert d_to["ok"] is False
            assert d_to["status_code"] is None
            assert "ReadTimeout" in d_to["error"]
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_api_embedding_route_test_draft_override_without_saving(tmp_path: Path) -> None:
    """Draft provider_id/provider_key_id/model_id overrides work before saving and do not mutate DB."""
    app, _, db, secrets = await _setup_stack(tmp_path)
    try:
        now = utc_now_iso()
        await _insert_provider(
            db,
            secrets,
            provider_id="prov_saved",
            base_url="https://saved.example.test/v1",
            api_key="sk-saved-111",
        )
        await _insert_provider(
            db,
            secrets,
            provider_id="prov_draft",
            base_url="https://draft.example.test/v1",
            api_key="sk-draft-default",
        )
        await db.execute_write(
            """
            INSERT INTO provider_keys (id, provider_id, name, api_key_enc, models_json, sort_order, enabled, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, 0, 1, ?, ?)
            """,
            (
                "pkey_draft_emb",
                "prov_draft",
                "嵌入专用 Key",
                secrets.encrypt("sk-draft-keygroup-42"),
                json.dumps(["BAAI/bge-m3"]),
                now,
                now,
            ),
        )
        await _set_route(
            db,
            purpose="embedding",
            provider_id="prov_saved",
            model_id="old-embed-model",
        )

        seen_auth: list[str | None] = []
        seen_model: list[str | None] = []

        def _draft_handler(request: httpx.Request) -> httpx.Response:
            seen_auth.append(request.headers.get("authorization"))
            seen_model.append(json.loads(request.content.decode("utf-8")).get("model"))
            return httpx.Response(
                200,
                json={"data": [{"index": 0, "embedding": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]}]},
            )

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as api:
            with respx.mock(assert_all_called=True) as mock_http:
                mock_http.post("https://draft.example.test/v1/embeddings").mock(side_effect=_draft_handler)
                resp = await api.post(
                    "/api/model-routes/embedding/test",
                    json={
                        "provider_id": "prov_draft",
                        "provider_key_id": "pkey_draft_emb",
                        "model_id": "BAAI/bge-m3",
                    },
                )

        assert resp.status_code == 200
        body = resp.json()
        assert body["ok"] is True
        assert body["provider_id"] == "prov_draft"
        assert body["model_id"] == "BAAI/bge-m3"
        assert body["dimensions"] == 6
        assert body["message"] == "已连通 · 6 维"
        assert seen_auth == ["Bearer sk-draft-keygroup-42"]
        assert seen_model == ["BAAI/bge-m3"]

        # Verify saved model_routes row remained untouched
        saved_row = await db.fetchone("SELECT provider_id, model_id FROM model_routes WHERE purpose = 'embedding'")
        assert saved_row is not None
        assert saved_row["provider_id"] == "prov_saved"
        assert saved_row["model_id"] == "old-embed-model"
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 3. POST /api/model-routes/rerank/test
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_api_rerank_route_test_success_and_draft_override(tmp_path: Path) -> None:
    app, _, db, secrets = await _setup_stack(tmp_path)
    try:
        await _insert_provider(
            db,
            secrets,
            provider_id="prov_sf",
            protocol="openai_chat",
            base_url="https://api.siliconflow.example.test/v1",
            api_key="sk-sf-rerank-777",
        )
        await _set_route(
            db,
            purpose="rerank",
            provider_id="prov_sf",
            model_id="BAAI/bge-reranker-v2-m3",
        )

        seen_payloads: list[dict[str, Any]] = []

        def _rerank_handler(request: httpx.Request) -> httpx.Response:
            assert request.headers.get("authorization") == "Bearer sk-sf-rerank-777"
            seen_payloads.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(
                200,
                json={
                    "results": [
                        {"index": 0, "relevance_score": 0.96342},
                        {"index": 1, "relevance_score": 0.1289},
                    ]
                },
            )

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as api:
            with respx.mock(assert_all_called=True) as mock_http:
                mock_http.post("https://api.siliconflow.example.test/v1/rerank").mock(
                    side_effect=_rerank_handler
                )
                resp = await api.post("/api/model-routes/rerank/test")

        assert resp.status_code == 200
        body = resp.json()
        assert body["ok"] is True
        assert body["purpose"] == "rerank"
        assert body["provider_id"] == "prov_sf"
        assert body["model_id"] == "BAAI/bge-reranker-v2-m3"
        assert body["endpoint_url"] == "https://api.siliconflow.example.test/v1/rerank"
        assert body["top_score"] == pytest.approx(0.9634)
        assert body["scored_count"] == 2
        assert body["status_code"] == 200
        assert body["latency_ms"] >= 0
        assert body["message"] and "已连通" in body["message"]
        assert body["error"] is None

        assert seen_payloads == [
            {
                "model": "BAAI/bge-reranker-v2-m3",
                "query": "咖啡馆下午茶",
                "documents": ["街角咖啡馆的拿铁与黄油吐司", "深夜雨声与书架"],
                "top_n": 2,
            }
        ]

        # Draft override without saving routes to another provider cleanly
        await _insert_provider(
            db,
            secrets,
            provider_id="prov_jina",
            protocol="openai_chat",
            base_url="https://api.jina.example.test/v1",
            api_key="sk-jina-draft-999",
        )
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as api:
            with respx.mock(assert_all_called=True) as mock_http:
                mock_http.post("https://api.jina.example.test/v1/rerank").mock(
                    return_value=httpx.Response(
                        200,
                        json={"data": [{"index": 0, "score": 0.88123}, {"index": 1, "score": 0.21}]},
                    )
                )
                r_draft = await api.post(
                    "/api/model-routes/rerank/test",
                    json={"provider_id": "prov_jina", "model_id": "jina-reranker-v2"},
                )

        assert r_draft.status_code == 200
        d_draft = r_draft.json()
        assert d_draft["ok"] is True
        assert d_draft["provider_id"] == "prov_jina"
        assert d_draft["model_id"] == "jina-reranker-v2"
        assert d_draft["top_score"] == pytest.approx(0.8812)
        assert d_draft["scored_count"] == 2
        saved_rr = await db.fetchone("SELECT provider_id, model_id FROM model_routes WHERE purpose = 'rerank'")
        assert saved_rr is not None and saved_rr["provider_id"] == "prov_sf"
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_api_rerank_route_test_upstream_failure_and_fallback_client_construction(
    tmp_path: Path,
) -> None:
    """Rerank upstream failure returns ok=False (never 500) even when container.memory_retriever is None."""
    app, _, db, secrets = await _setup_stack(tmp_path, attach_memory_retriever=False)
    try:
        await _insert_provider(
            db,
            secrets,
            provider_id="prov_rr_fail",
            base_url="https://rr-fail.example.test/v1",
            api_key="sk-rr-fail",
        )
        await _set_route(
            db,
            purpose="rerank",
            provider_id="prov_rr_fail",
            model_id="jina-reranker-v2",
        )

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as api:
            # 1) Upstream 503
            with respx.mock(assert_all_called=True) as mock_http:
                mock_http.post("https://rr-fail.example.test/v1/rerank").mock(
                    return_value=httpx.Response(503, json={"message": "rerank backend overloaded"})
                )
                r_503 = await api.post("/api/model-routes/rerank/test")
            assert r_503.status_code == 200
            d_503 = r_503.json()
            assert d_503["ok"] is False
            assert d_503["purpose"] == "rerank"
            assert d_503["status_code"] == 503
            assert "rerank backend overloaded" in d_503["error"]

            # 2) Upstream 200 but empty scores payload
            with respx.mock(assert_all_called=True) as mock_http:
                mock_http.post("https://rr-fail.example.test/v1/rerank").mock(
                    return_value=httpx.Response(200, json={"results": []})
                )
                r_empty = await api.post("/api/model-routes/rerank/test")
            assert r_empty.status_code == 200
            d_empty = r_empty.json()
            assert d_empty["ok"] is False
            assert d_empty["status_code"] == 200
            assert "有效重排分数" in d_empty["error"]
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 4. Non-embedding/rerank purpose rejected with 400 ERR_INVALID_PAYLOAD
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_api_model_route_test_rejects_non_embedding_rerank_purposes(tmp_path: Path) -> None:
    app, _, db, _ = await _setup_stack(tmp_path)
    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as api:
            for bad_purpose in ("chat_main", "utility_default", "memory_summarizer", "unknown"):
                resp = await api.post(f"/api/model-routes/{bad_purpose}/test", json={})
                assert resp.status_code == 400
                err = resp.json()["error"]
                assert err["code"] == "ERR_INVALID_PAYLOAD"
    finally:
        await db.close()



# ---------------------------------------------------------------------------
# 5. Schema v10 -> v11: lossless `providers` rebuild widening the protocol CHECK
# ---------------------------------------------------------------------------

# Verbatim v10 `providers` body (3-protocol CHECK). v11 only rebuilds `providers`, so a v10 DB is
# reproduced faithfully by swapping this table back in and dropping the v11 migration marker.
_LEGACY_V10_PROVIDERS_DDL = """
CREATE TABLE providers__v10_legacy (
  id                  TEXT PRIMARY KEY,
  name                TEXT NOT NULL,
  protocol            TEXT NOT NULL CHECK (protocol IN ('openai_chat', 'openai_responses', 'gemini_native')),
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

_V10_PROVIDERS: tuple[tuple[str, str], ...] = (
    ("p_v10_chat", "openai_chat"),
    ("p_v10_resp", "openai_responses"),
    ("p_v10_gem", "gemini_native"),
)


async def _table_rows(db: Database, table: str) -> set[tuple[Any, ...]]:
    return {tuple(r) for r in await db.fetchall(f"SELECT * FROM {table}")}


async def _providers_ddl(db: Database) -> str:
    row = await db.fetchone("SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'providers'")
    assert row is not None
    return str(row["sql"])


async def _insert_raw_provider(db: Database, provider_id: str, protocol: str) -> None:
    now = utc_now_iso()
    await db.execute_write(
        "INSERT INTO providers (id, name, protocol, base_url, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
        (provider_id, provider_id, protocol, f"https://{provider_id}.example.test/v1", now, now),
    )


async def _build_legacy_v10_db(db_path: Path, secrets: SecretManager) -> None:
    """Create a real v10 DB: legacy 3-protocol providers table + 3 providers, 6 key groups, full routes."""
    db = Database(db_path)
    await db.connect()
    try:
        await run_migrations(db)
        await db.conn.execute("PRAGMA foreign_keys = OFF")
        async with db.write_transaction() as conn:
            await conn.execute(_LEGACY_V10_PROVIDERS_DDL)
            await conn.execute("INSERT INTO providers__v10_legacy SELECT * FROM providers")
            await conn.execute("DROP TABLE providers")
            await conn.execute("ALTER TABLE providers__v10_legacy RENAME TO providers")
            await conn.execute("DELETE FROM schema_migrations WHERE version >= 11")
        await db.conn.execute("PRAGMA foreign_keys = ON")

        now = utc_now_iso()
        for pid, protocol in _V10_PROVIDERS:
            await _insert_provider(db, secrets, provider_id=pid, protocol=protocol, api_key=f"sk-{pid}-top")
            for idx, (suffix, enabled) in enumerate((("main", 1), ("spare", 0))):
                await db.execute_write(
                    """
                    INSERT INTO provider_keys
                      (id, provider_id, name, api_key_enc, models_json, sort_order, enabled, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        f"pkey_{pid}_{suffix}",
                        pid,
                        f"{pid} {suffix}",
                        secrets.encrypt(f"sk-{pid}-{suffix}"),
                        json.dumps([f"{pid}-model-{suffix}"]),
                        idx,
                        enabled,
                        now,
                        now,
                    ),
                )

        await _set_route(
            db,
            purpose="chat_main",
            provider_id="p_v10_chat",
            provider_key_id="pkey_p_v10_chat_main",
            model_id="gpt-4o",
            params={"temperature": 0.8},
        )
        await db.execute_write(
            """
            UPDATE model_routes
            SET fallback_provider_id = ?, fallback_provider_key_id = ?, fallback_model_id = ?
            WHERE purpose = 'chat_main'
            """,
            ("p_v10_resp", "pkey_p_v10_resp_spare", "gpt-4.1-mini"),
        )
        await _set_route(db, purpose="utility_default", provider_id="p_v10_resp", model_id="gpt-4.1-mini")
        await _set_route(
            db,
            purpose="embedding",
            provider_id="p_v10_gem",
            provider_key_id="pkey_p_v10_gem_main",
            model_id="models/text-embedding-004",
            params={"dimensions": 768},
        )
        await _set_route(
            db,
            purpose="rerank",
            provider_id="p_v10_chat",
            provider_key_id="pkey_p_v10_chat_spare",
            model_id="BAAI/bge-reranker-v2-m3",
        )

        # Preconditions: this really is the legacy v10 shape (otherwise the migration test proves nothing).
        assert "'openai_embeddings'" not in await _providers_ddl(db)
        max_row = await db.fetchone("SELECT MAX(version) AS v FROM schema_migrations")
        assert max_row is not None and int(max_row["v"]) == 10
        with pytest.raises(sqlite3.IntegrityError):
            await _insert_raw_provider(db, "p_v10_reject_emb", "openai_embeddings")
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_schema_v10_to_v11_providers_rebuild_is_lossless_and_idempotent(tmp_path: Path) -> None:
    assert SCHEMA_VERSION >= 11
    cfg = Settings(data_dir=tmp_path / "data")
    cfg.ensure_data_dirs()
    secrets = SecretManager(cfg.secret_path)
    await _build_legacy_v10_db(cfg.db_path, secrets)

    db = Database(cfg.db_path)  # fresh connection == process restart on an existing v10 DB
    await db.connect()
    try:
        before = {t: await _table_rows(db, t) for t in ("providers", "provider_keys", "model_routes")}
        assert len(before["providers"]) == 3
        assert len(before["provider_keys"]) == 6
        routed = {r[0]: r for r in before["model_routes"] if r[1] is not None}
        assert set(routed) == {"chat_main", "utility_default", "embedding", "rerank"}

        await run_migrations(db)

        for table, rows in before.items():
            after = await _table_rows(db, table)
            assert after == rows, f"{table}: lost={rows - after} extra={after - rows}"

        ddl = await _providers_ddl(db)
        assert "'openai_embeddings'" in ddl and "'openai_rerank'" in ddl
        versions = {int(r["version"]) for r in await db.fetchall("SELECT version FROM schema_migrations")}
        assert versions == set(range(1, SCHEMA_VERSION + 1))
        assert await db.fetchall("PRAGMA foreign_key_check") == []
        fk_row = await db.fetchone("PRAGMA foreign_keys")
        assert fk_row is not None and int(fk_row[0]) == 1
        leftovers = await db.fetchall(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name LIKE 'providers\\_\\_%' ESCAPE '\\'"
        )
        assert leftovers == []
        for child in ("provider_keys", "model_routes"):
            targets = {str(r["table"]) for r in await db.fetchall(f"PRAGMA foreign_key_list({child})")}
            assert "providers" in targets and not any(t.startswith("providers__") for t in targets)

        # Widened CHECK accepts the 2 new protocols and still rejects unknown ones.
        await _insert_raw_provider(db, "p_v11_emb", "openai_embeddings")
        await _insert_raw_provider(db, "p_v11_rr", "openai_rerank")
        with pytest.raises(sqlite3.IntegrityError):
            await _insert_raw_provider(db, "p_v11_bad", "anthropic_messages")

        # Re-running migrations is a strict no-op.
        snapshot = {t: await _table_rows(db, t) for t in ("providers", "provider_keys", "model_routes")}
        await run_migrations(db)
        assert await _providers_ddl(db) == ddl
        for table, rows in snapshot.items():
            assert await _table_rows(db, table) == rows, table

        # FK actions survive the rebuild: CASCADE on keys, SET NULL on primary + fallback route refs.
        await db.execute_write("DELETE FROM providers WHERE id = 'p_v10_resp'")
        key_cnt = await db.fetchone("SELECT COUNT(*) AS cnt FROM provider_keys WHERE provider_id = 'p_v10_resp'")
        assert key_cnt is not None and int(key_cnt["cnt"]) == 0
        util = await db.fetchone("SELECT provider_id, model_id FROM model_routes WHERE purpose = 'utility_default'")
        assert util is not None and util["provider_id"] is None and util["model_id"] == "gpt-4.1-mini"
        main = await db.fetchone(
            "SELECT provider_id, provider_key_id, fallback_provider_id, fallback_provider_key_id "
            "FROM model_routes WHERE purpose = 'chat_main'"
        )
        assert main is not None
        assert (main["provider_id"], main["provider_key_id"]) == ("p_v10_chat", "pkey_p_v10_chat_main")
        assert main["fallback_provider_id"] is None and main["fallback_provider_key_id"] is None
        remaining_keys = {r["id"] for r in await db.fetchall("SELECT id FROM provider_keys")}
        assert remaining_keys == {
            "pkey_p_v10_chat_main",
            "pkey_p_v10_chat_spare",
            "pkey_p_v10_gem_main",
            "pkey_p_v10_gem_spare",
        }
        assert await db.fetchall("PRAGMA foreign_key_check") == []
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 6. Seven-protocol provider CRUD & protocol/purpose route validation
# ---------------------------------------------------------------------------

_SEVEN_PROVIDERS: tuple[tuple[str, str, str], ...] = (
    ("p_chat", "openai_chat", "https://chat.example.test/v1"),
    ("p_resp", "openai_responses", "https://resp.example.test/v1"),
    ("p_gem", "gemini_native", "https://gem.example.test/v1beta"),
    ("p_emb", "openai_embeddings", "https://emb.example.test/v1"),
    ("p_rr", "openai_rerank", "https://rr.example.test/v1"),
    ("p_sys1", "decision_systemone", "https://sys1.example.test/v1"),
    ("p_dgem", "decision_gemini", "https://dgem.example.test/v1beta"),
)


async def _create_all_protocol_providers(api: httpx.AsyncClient) -> None:
    """Create one provider per protocol through the real API, each with enabled + disabled key groups."""
    for pid, protocol, base_url in _SEVEN_PROVIDERS:
        resp = await api.post(
            "/api/providers",
            json={
                "id": pid,
                "name": f"{protocol} provider",
                "protocol": protocol,
                "base_url": base_url,
                "key_groups": [
                    {"id": f"{pid}_k_main", "name": "main", "api_key": f"sk-{pid}-main"},
                    {"id": f"{pid}_k_alt", "name": "alt", "api_key": f"sk-{pid}-alt"},
                    {"id": f"{pid}_k_off", "name": "off", "api_key": f"sk-{pid}-off", "enabled": False},
                ],
            },
        )
        assert resp.status_code == 201, resp.text
        assert resp.json()["protocol"] == protocol


async def _route_row(db: Database, purpose: str) -> tuple[Any, ...]:
    row = await db.fetchone(
        "SELECT provider_id, model_id, fallback_provider_id, fallback_model_id FROM model_routes WHERE purpose = ?",
        (purpose,),
    )
    return tuple(row) if row is not None else ()


@pytest.mark.asyncio
async def test_five_protocol_provider_crud_and_route_protocol_validation(tmp_path: Path) -> None:
    app, _, db, _ = await _setup_stack(tmp_path)
    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as api:
            await _create_all_protocol_providers(api)
            listed = {p["id"]: p["protocol"] for p in (await api.get("/api/providers")).json()["providers"]}
            assert listed == {pid: protocol for pid, protocol, _ in _SEVEN_PROVIDERS}

            # Update keeps the new protocols; unbound providers may switch into/out of them freely.
            r_upd = await api.put("/api/providers/p_emb", json={"name": "SiliconFlow Embeddings"})
            assert r_upd.status_code == 200 and r_upd.json()["protocol"] == "openai_embeddings"
            for new_protocol in ("openai_rerank", "decision_systemone", "decision_gemini", "openai_embeddings"):
                r_sw = await api.put("/api/providers/p_emb", json={"protocol": new_protocol})
                assert r_sw.status_code == 200 and r_sw.json()["protocol"] == new_protocol
            r_bad = await api.put("/api/providers/p_emb", json={"protocol": "anthropic_messages"})
            assert r_bad.status_code == 422

            async def put_route(purpose: str, pid: str | None, **extra: Any) -> httpx.Response:
                return await api.put(
                    "/api/model-routes", json={"purpose": purpose, "provider_id": pid, "model_id": "m-1", **extra}
                )

            def assert_mismatch(
                resp: httpx.Response, purpose: str, field: str, pid: str, protocol: str | None = None
            ) -> None:
                assert resp.status_code == 400, resp.text
                err = resp.json()["error"]
                assert err["code"] == "ERR_PROTOCOL_PURPOSE_MISMATCH"
                assert err["detail"]["purpose"] == purpose
                assert err["detail"][field] == pid
                assert err["detail"]["protocol"] == (protocol or listed[pid])

            matrix = {
                "chat_main": {
                    "accept": ("p_chat", "p_resp", "p_gem"),
                    "reject": ("p_emb", "p_rr", "p_sys1", "p_dgem"),
                },
                "utility_default": {
                    "accept": ("p_chat", "p_resp", "p_gem"),
                    "reject": ("p_emb", "p_rr", "p_sys1", "p_dgem"),
                },
                "embedding": {
                    "accept": ("p_emb", "p_gem", "p_chat", "p_resp"),
                    "reject": ("p_rr", "p_sys1", "p_dgem"),
                },
                "rerank": {
                    "accept": ("p_rr", "p_chat", "p_resp"),
                    "reject": ("p_emb", "p_gem", "p_sys1", "p_dgem"),
                },
                "air_judge_a": {
                    "accept": ("p_sys1", "p_dgem"),
                    "reject": ("p_chat", "p_resp", "p_gem", "p_emb", "p_rr"),
                },
                "air_judge_b": {
                    "accept": ("p_sys1", "p_dgem"),
                    "reject": ("p_chat", "p_resp", "p_gem", "p_emb", "p_rr"),
                },
            }
            for purpose, spec in matrix.items():
                for pid in spec["accept"]:
                    resp = await put_route(purpose, pid)
                    assert resp.status_code == 200, (purpose, pid, resp.text)
                    assert (await _route_row(db, purpose))[0] == pid
                saved = await _route_row(db, purpose)
                for pid in spec["reject"]:
                    assert_mismatch(await put_route(purpose, pid), purpose, "provider_id", pid)
                    assert await _route_row(db, purpose) == saved, (purpose, pid)

            # Fallback routes match their purpose's allowed protocol family:
            # chat routes -> chat-only fallback; air_judge_a/b -> decision-only fallback.
            await put_route("chat_main", "p_chat", fallback_provider_id="p_resp", fallback_model_id="fb-1")
            saved_main = await _route_row(db, "chat_main")
            assert saved_main == ("p_chat", "m-1", "p_resp", "fb-1")
            for pid in ("p_emb", "p_rr", "p_sys1", "p_dgem"):
                resp = await put_route("chat_main", "p_chat", fallback_provider_id=pid, fallback_model_id="fb-x")
                assert_mismatch(resp, "chat_main", "fallback_provider_id", pid)
                assert await _route_row(db, "chat_main") == saved_main

            r_air_fb = await put_route(
                "air_judge_a", "p_sys1", fallback_provider_id="p_dgem", fallback_model_id="my-custom-judge"
            )
            assert r_air_fb.status_code == 200, r_air_fb.text
            saved_air_a = await _route_row(db, "air_judge_a")
            assert saved_air_a == ("p_sys1", "m-1", "p_dgem", "my-custom-judge")
            for pid in ("p_chat", "p_resp", "p_gem", "p_emb", "p_rr"):
                resp = await put_route("air_judge_a", "p_sys1", fallback_provider_id=pid, fallback_model_id="fb-x")
                assert_mismatch(resp, "air_judge_a", "fallback_provider_id", pid)
                assert await _route_row(db, "air_judge_a") == saved_air_a
            # Keep air_judge_b on p_sys1 so switching p_dgem unambiguously exercises air_judge_a's fallback guard.
            assert (await put_route("air_judge_b", "p_sys1")).status_code == 200

            # A batch with one mismatched item is rejected atomically.
            saved_emb = await _route_row(db, "embedding")
            r_batch = await api.put(
                "/api/model-routes",
                json={
                    "routes": [
                        {"purpose": "embedding", "provider_id": "p_emb", "model_id": "bge-m3"},
                        {"purpose": "utility_default", "provider_id": "p_rr", "model_id": "m-2"},
                    ]
                },
            )
            assert_mismatch(r_batch, "utility_default", "provider_id", "p_rr")
            assert await _route_row(db, "embedding") == saved_emb

            # Switching a bound provider's protocol must not strand its routes (primary or fallback).
            r_main = await api.put("/api/providers/p_chat", json={"protocol": "openai_rerank"})
            assert_mismatch(r_main, "chat_main", "provider_id", "p_chat", "openai_rerank")
            r_fb = await api.put("/api/providers/p_resp", json={"protocol": "openai_embeddings"})
            assert_mismatch(r_fb, "chat_main", "fallback_provider_id", "p_resp", "openai_embeddings")
            r_dec_bad = await api.put("/api/providers/p_sys1", json={"protocol": "openai_chat"})
            assert_mismatch(r_dec_bad, "air_judge_a", "provider_id", "p_sys1", "openai_chat")
            r_dec_fb_bad = await api.put("/api/providers/p_dgem", json={"protocol": "gemini_native"})
            assert_mismatch(r_dec_fb_bad, "air_judge_a", "fallback_provider_id", "p_dgem", "gemini_native")
            stored = {
                r["id"]: r["protocol"] for r in await db.fetchall("SELECT id, protocol FROM providers")
            }
            assert stored["p_chat"] == "openai_chat" and stored["p_resp"] == "openai_responses"
            assert stored["p_sys1"] == "decision_systemone" and stored["p_dgem"] == "decision_gemini"

            # ...while a switch every bound route still accepts goes through (including decision <-> decision).
            r_dec_ok = await api.put("/api/providers/p_sys1", json={"protocol": "decision_gemini"})
            assert r_dec_ok.status_code == 200 and r_dec_ok.json()["protocol"] == "decision_gemini"
            assert (await api.put("/api/providers/p_sys1", json={"protocol": "decision_systemone"})).status_code == 200
            assert (await put_route("rerank", "p_rr")).status_code == 200
            r_ok = await api.put("/api/providers/p_rr", json={"protocol": "openai_chat"})
            assert r_ok.status_code == 200 and r_ok.json()["protocol"] == "openai_chat"

            # Legacy DB compatibility: an old DB row binding air_judge_b to a chat provider must not block
            # saving unrelated routes when air_judge_b is omitted, and explicit clearing (provider_id=None) works.
            await _set_route(db, purpose="air_judge_b", provider_id="p_chat", model_id="legacy-chat-judge")
            r_unrelated = await api.put(
                "/api/model-routes",
                json={"routes": [{"purpose": "chat_main", "provider_id": "p_chat", "model_id": "gpt-4o"}]},
            )
            assert r_unrelated.status_code == 200
            assert (await _route_row(db, "air_judge_b"))[:2] == ("p_chat", "legacy-chat-judge")
            r_clear_legacy = await api.put(
                "/api/model-routes",
                json={
                    "purpose": "air_judge_b",
                    "provider_id": None,
                    "model_id": None,
                    "fallback_provider_id": None,
                    "fallback_model_id": None,
                },
            )
            assert r_clear_legacy.status_code == 200
            assert await _route_row(db, "air_judge_b") == (None, None, None, None)
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 7. POST /api/providers/{id}/test-model across all 7 protocols
# ---------------------------------------------------------------------------

_TEST_MODEL_RESULT_KEYS = frozenset(
    {
        "ok",
        "mode",
        "provider_id",
        "key_id",
        "model_id",
        "endpoint_url",
        "latency_ms",
        "status_code",
        "dimensions",
        "top_score",
        "scored_count",
        "reply_preview",
        "message",
        "error",
    }
)

_DECISION_OK_BODY: dict[str, Any] = {
    "answers": {
        "check_choice": {
            "type": "choice",
            "choice": "yes",
            "probabilities": {"yes": 0.94, "no": 0.06},
            "confidence": 0.94,
        },
        "check_noul": {
            "type": "noul",
            "noul": 0.88,
            "confidence": 0.88,
        },
    },
    "usage": {"input_tokens": 24, "output_tokens": 0},
}

# Canonical upstream success bodies keyed by URL path suffix.
_UPSTREAM_OK_REPLIES: tuple[tuple[str, dict[str, Any]], ...] = (
    ("/chat/completions", {"choices": [{"message": {"role": "assistant", "content": "OK"}}]}),
    ("/responses", {"output": [{"type": "message", "content": [{"type": "output_text", "text": "OK"}]}]}),
    (":generateContent", {"candidates": [{"content": {"parts": [{"text": "OK"}]}}]}),
    (":batchEmbedContents", {"embeddings": [{"values": [0.5, 0.5]}]}),
    ("/embeddings", {"data": [{"index": 0, "embedding": [0.1, 0.2, 0.3]}]}),
    ("/rerank", {"results": [{"index": 0, "relevance_score": 0.91234}, {"index": 1, "relevance_score": 0.1}]}),
    ("/systemone", _DECISION_OK_BODY),
    ("/v1beta/decisions", _DECISION_OK_BODY),
)


class _UpstreamStub:
    """httpx.MockTransport handler (桩：外部模型 HTTP 无法在测试环境构造，非实测).

    Records every request; replies from `queue` first, else with the canonical body for the URL path.
    """

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.queue: list[httpx.Response] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.queue:
            return self.queue.pop(0)
        for suffix, payload in _UPSTREAM_OK_REPLIES:
            if request.url.path.endswith(suffix):
                return httpx.Response(200, json=payload)
        return httpx.Response(404, json={"error": {"message": f"unexpected path {request.url.path}"}})

    def bodies(self) -> list[dict[str, Any]]:
        return [json.loads(r.content.decode("utf-8")) for r in self.requests]


async def _setup_test_model_stack(
    tmp_path: Path,
) -> tuple[httpx.AsyncClient, httpx.AsyncClient, Database, _UpstreamStub]:
    stub = _UpstreamStub()
    upstream = httpx.AsyncClient(transport=httpx.MockTransport(stub))
    app, _, db, _ = await _setup_stack(tmp_path, http_client=upstream)
    api = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver")
    await _create_all_protocol_providers(api)
    return api, upstream, db, stub


async def _trace_count(db: Database) -> int:
    row = await db.fetchone("SELECT COUNT(*) AS cnt FROM llm_call_traces")
    assert row is not None
    return int(row["cnt"])


@pytest.mark.asyncio
async def test_api_test_model_dispatches_every_protocol_to_its_real_endpoint(tmp_path: Path) -> None:
    api, upstream, db, stub = await _setup_test_model_stack(tmp_path)
    try:
        # (provider, model, test_mode, mode, path suffix, auth header, expected per-mode fields)
        cases: tuple[tuple[str, str, str, str, str, str, dict[str, Any]], ...] = (
            ("p_chat", "gpt-4o-mini", "auto", "chat", "/chat/completions", "authorization", {"reply_preview": "OK"}),
            ("p_resp", "gpt-4.1-mini", "auto", "chat", "/responses", "authorization", {"reply_preview": "OK"}),
            ("p_gem", "gemini-2.5-flash", "auto", "chat", ":generateContent", "x-goog-api-key", {"reply_preview": "OK"}),
            ("p_emb", "BAAI/bge-m3", "auto", "embedding", "/embeddings", "authorization", {"dimensions": 3}),
            ("p_rr", "bge-reranker-v2-m3", "auto", "rerank", "/rerank", "authorization", {"top_score": 0.9123, "scored_count": 2}),
            ("p_sys1", "jev-latest", "auto", "decision", "/systemone", "authorization", {"reply_preview": "choice=yes (p=0.94), noul=0.88"}),
            ("p_sys1", "jev-latest", "decision", "decision", "/systemone", "authorization", {"reply_preview": "choice=yes (p=0.94), noul=0.88"}),
            ("p_dgem", "gemini-decision-2", "auto", "decision", "/v1beta/decisions", "x-goog-api-key", {"reply_preview": "choice=yes (p=0.94), noul=0.88"}),
            ("p_dgem", "gemini-decision-2", "decision", "decision", "/v1beta/decisions", "x-goog-api-key", {"reply_preview": "choice=yes (p=0.94), noul=0.88"}),
            # Explicit cross-mode dispatch on multi-capability protocols.
            ("p_chat", "text-embedding-3-small", "embedding", "embedding", "/embeddings", "authorization", {"dimensions": 3}),
            ("p_resp", "jina-reranker-v2", "rerank", "rerank", "/rerank", "authorization", {"top_score": 0.9123, "scored_count": 2}),
            ("p_gem", "text-embedding-004", "embedding", "embedding", ":batchEmbedContents", "x-goog-api-key", {"dimensions": 2}),
        )
        for pid, model, test_mode, mode, suffix, auth_header, expected in cases:
            stub.requests.clear()
            resp = await api.post(
                f"/api/providers/{pid}/test-model",
                json={"model_id": f"  {model}  ", "key_id": f"{pid}_k_alt", "test_mode": test_mode},
            )
            assert resp.status_code == 200, resp.text
            body = resp.json()
            assert set(body) == _TEST_MODEL_RESULT_KEYS, set(body) ^ _TEST_MODEL_RESULT_KEYS
            assert body["ok"] is True, (pid, test_mode, body)
            assert (body["mode"], body["provider_id"], body["key_id"]) == (mode, pid, f"{pid}_k_alt")
            assert body["model_id"].endswith(model.split("/")[-1])
            assert body["status_code"] == 200 and body["error"] is None and body["message"]
            assert body["endpoint_url"].endswith(suffix)
            for field, value in expected.items():
                assert body[field] == (pytest.approx(value) if isinstance(value, float) else value), field
            for field in {"dimensions", "top_score", "scored_count", "reply_preview"} - set(expected):
                assert body[field] is None, (pid, field)

            assert len(stub.requests) == 1, [str(r.url) for r in stub.requests]
            sent = stub.requests[0]
            assert sent.url.path.endswith(suffix)
            expected_auth = f"sk-{pid}-alt" if auth_header == "x-goog-api-key" else f"Bearer sk-{pid}-alt"
            assert sent.headers.get(auth_header) == expected_auth
            assert model in f"{sent.url.path} {sent.content.decode('utf-8')}"  # Gemini carries it in the path

        assert await _trace_count(db) == 0
    finally:
        await api.aclose()
        await upstream.aclose()
        await db.close()


@pytest.mark.asyncio
async def test_api_test_model_chat_retries_once_without_sampling_params(tmp_path: Path) -> None:
    api, upstream, db, stub = await _setup_test_model_stack(tmp_path)
    try:
        sampling_keys = {"max_tokens", "max_output_tokens", "temperature", "generationConfig"}
        for pid, status, model in (("p_chat", 400, "o3-mini"), ("p_resp", 422, "o4-mini"), ("p_gem", 400, "gemini-2.5-pro")):
            stub.requests.clear()
            stub.queue = [httpx.Response(status, json={"error": {"message": "Unsupported parameter: max_tokens"}})]
            resp = await api.post(f"/api/providers/{pid}/test-model", json={"model_id": model})
            body = resp.json()
            assert resp.status_code == 200 and body["ok"] is True, body
            assert "已按默认参数重试" in body["message"]
            first, second = stub.bodies()
            assert sampling_keys & set(first), first
            assert not sampling_keys & set(second), second

        # Retry happens at most once, and never for non-parameter errors.
        stub.requests.clear()
        stub.queue = [httpx.Response(400, json={"error": {"message": "bad"}})] * 2
        body = (await api.post("/api/providers/p_chat/test-model", json={"model_id": "o3-mini"})).json()
        assert (body["ok"], body["status_code"], len(stub.requests)) == (False, 400, 2)

        stub.requests.clear()
        stub.queue = [httpx.Response(401, json={"error": {"message": "invalid key"}})]
        body = (await api.post("/api/providers/p_chat/test-model", json={"model_id": "o3-mini"})).json()
        assert (body["ok"], body["status_code"], len(stub.requests)) == (False, 401, 1)
        assert "invalid key" in body["error"]

        assert await _trace_count(db) == 0
    finally:
        await api.aclose()
        await upstream.aclose()
        await db.close()


@pytest.mark.asyncio
async def test_api_test_model_http_200_error_body_is_failure_for_every_protocol(tmp_path: Path) -> None:
    api, upstream, db, stub = await _setup_test_model_stack(tmp_path)
    try:
        for pid, _protocol, _ in _SEVEN_PROVIDERS:
            stub.requests.clear()
            stub.queue = [httpx.Response(200, json={"error": {"message": "quota exceeded for today"}})]
            resp = await api.post(f"/api/providers/{pid}/test-model", json={"model_id": "any-model"})
            body = resp.json()
            assert resp.status_code == 200 and set(body) == _TEST_MODEL_RESULT_KEYS
            assert body["ok"] is False and body["status_code"] == 200 and body["error"], (pid, body)
            assert body["message"] is None and len(stub.requests) == 1
        chat_body = (await api.post("/api/providers/p_chat/test-model", json={"model_id": "m"})).json()
        assert chat_body["ok"] is True  # control: same provider succeeds once upstream is healthy
        assert await _trace_count(db) == 0
    finally:
        await api.aclose()
        await upstream.aclose()
        await db.close()


@pytest.mark.asyncio
async def test_api_test_model_rejections_and_secret_redaction(tmp_path: Path) -> None:
    api, upstream, db, stub = await _setup_test_model_stack(tmp_path)
    try:
        async def expect_error(pid: str, payload: dict[str, Any], status: int, code: str | None) -> None:
            resp = await api.post(f"/api/providers/{pid}/test-model", json=payload)
            assert resp.status_code == status, (pid, payload, resp.text)
            if code is not None:
                assert resp.json()["error"]["code"] == code

        for pid, test_mode in (
            ("p_emb", "chat"),
            ("p_emb", "rerank"),
            ("p_emb", "decision"),
            ("p_rr", "embedding"),
            ("p_rr", "decision"),
            ("p_gem", "rerank"),
            ("p_gem", "decision"),
            ("p_chat", "decision"),
            ("p_resp", "decision"),
            ("p_sys1", "chat"),
            ("p_sys1", "embedding"),
            ("p_sys1", "rerank"),
            ("p_dgem", "chat"),
            ("p_dgem", "embedding"),
            ("p_dgem", "rerank"),
        ):
            await expect_error(pid, {"model_id": "m", "test_mode": test_mode}, 400, "ERR_PROTOCOL_PURPOSE_MISMATCH")
        await expect_error("p_chat", {"model_id": "m", "test_mode": "image"}, 422, None)
        await expect_error("p_chat", {"model_id": "m", "key_id": "no_such_key"}, 404, "ERR_PROVIDER_KEY_NOT_FOUND")
        await expect_error("p_chat", {"model_id": "m", "key_id": "p_resp_k_main"}, 404, "ERR_PROVIDER_KEY_NOT_FOUND")
        for pid in ("p_chat", "p_emb", "p_rr", "p_sys1", "p_dgem"):
            await expect_error(pid, {"model_id": "m", "key_id": f"{pid}_k_off"}, 400, "ERR_PROVIDER_KEY_DISABLED")
        await expect_error("p_chat", {"model_id": "   "}, 400, "ERR_INVALID_PAYLOAD")
        await expect_error("p_missing", {"model_id": "m"}, 404, "ERR_PROVIDER_NOT_FOUND")
        assert stub.requests == []  # every rejection happens before any upstream call

        # Query-string secrets reach the upstream but never the response.
        query_secret = "q-secret-31337"
        for pid in ("p_emb", "p_rr", "p_sys1", "p_dgem"):
            base = (
                f"https://{pid}.example.test/v1beta?api_key={query_secret}"
                if pid == "p_dgem"
                else f"https://{pid}.example.test/v1?api_key={query_secret}"
            )
            r_put = await api.put(f"/api/providers/{pid}", json={"base_url": base})
            assert r_put.status_code == 200
            stub.requests.clear()
            resp = await api.post(f"/api/providers/{pid}/test-model", json={"model_id": "m"})
            body = resp.json()
            assert body["ok"] is True, body
            assert "api_key=[REDACTED]" in body["endpoint_url"]
            assert query_secret not in resp.text and f"sk-{pid}-main" not in resp.text
            assert stub.requests[0].url.params["api_key"] == query_secret

        leaked = "leaked-token-4242"
        stub.queue = [
            httpx.Response(401, json={"error": {"message": f"denied for https://up.example.test/v1?key={leaked}"}})
        ]
        resp = await api.post("/api/providers/p_chat/test-model", json={"model_id": "m"})
        assert resp.json()["ok"] is False and leaked not in resp.text and "sk-p_chat-main" not in resp.text

        assert await _trace_count(db) == 0
    finally:
        await api.aclose()
        await upstream.aclose()
        await db.close()


# ---------------------------------------------------------------------------
# 8. Decision route test API, apply-utility-default isolation & lifespan wiring
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_api_apply_utility_default_never_pollutes_decision_or_vector_routes(tmp_path: Path) -> None:
    app, _, db, _ = await _setup_stack(tmp_path)
    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as api:
            await _create_all_protocol_providers(api)

            # Configure utility_default (chat), air_judge_a (decision), air_judge_b (unset), embedding & rerank.
            r_setup = await api.put(
                "/api/model-routes",
                json={
                    "routes": [
                        {
                            "purpose": "utility_default",
                            "provider_id": "p_chat",
                            "provider_key_id": "p_chat_k_main",
                            "model_id": "gpt-4o-mini",
                            "params": {"temperature": 0.2},
                        },
                        {
                            "purpose": "air_judge_a",
                            "provider_id": "p_sys1",
                            "provider_key_id": "p_sys1_k_main",
                            "model_id": "jev-latest",
                        },
                        {
                            "purpose": "embedding",
                            "provider_id": "p_emb",
                            "model_id": "BAAI/bge-m3",
                        },
                        {
                            "purpose": "rerank",
                            "provider_id": "p_rr",
                            "model_id": "bge-reranker-v2-m3",
                        },
                    ]
                },
            )
            assert r_setup.status_code == 200, r_setup.text

            r_apply = await api.post("/api/model-routes/apply-utility-default")
            assert r_apply.status_code == 200, r_apply.text
            data = r_apply.json()

            expected_applied = {
                "schedule_planner",
                "schedule_revisor",
                "memory_summarizer",
                "persona_judge",
                "backstage",
                "chat_image_prompt",
                "chat_assist",
            }
            assert set(data["applied_purposes"]) == expected_applied
            assert data["applied_count"] == len(expected_applied)
            assert "air_judge_a" not in data["applied_purposes"]
            assert "air_judge_b" not in data["applied_purposes"]

            by_purpose = {r["purpose"]: r for r in data["routes"]}
            for purpose in expected_applied:
                assert by_purpose[purpose]["provider_id"] == "p_chat", purpose
                assert by_purpose[purpose]["provider_key_id"] == "p_chat_k_main", purpose
                assert by_purpose[purpose]["model_id"] == "gpt-4o-mini", purpose

            # air_judge_a, air_judge_b, embedding, rerank remain completely untouched!
            assert by_purpose["air_judge_a"]["provider_id"] == "p_sys1"
            assert by_purpose["air_judge_a"]["model_id"] == "jev-latest"
            assert by_purpose["air_judge_b"]["provider_id"] is None
            assert by_purpose["air_judge_b"]["model_id"] is None
            assert by_purpose["embedding"]["provider_id"] == "p_emb"
            assert by_purpose["rerank"]["provider_id"] == "p_rr"
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_api_decision_route_test_saved_draft_errors_and_transient_client(tmp_path: Path) -> None:
    app, _, db, secrets = await _setup_stack(tmp_path, attach_decision_client=False)
    try:
        secret_q = "dec-query-secret-909"
        sys1_key = "sk-sys1-route-111"
        dgem_key = "dgem-route-key-222"
        await _insert_provider(
            db,
            secrets,
            provider_id="prov_sys1_route",
            protocol="decision_systemone",
            base_url=f"https://sys1-route.example.test/v1?api_key={secret_q}",
            api_key=sys1_key,
        )
        await _insert_provider(
            db,
            secrets,
            provider_id="prov_dgem_route",
            protocol="decision_gemini",
            base_url=f"https://dgem-route.example.test/v1beta?key={secret_q}",
            api_key=dgem_key,
        )
        await _set_route(
            db,
            purpose="air_judge_a",
            provider_id="prov_sys1_route",
            model_id="jev-latest",
        )

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as api:
            # 1) Saved air_judge_a (decision_systemone) succeeds via transient DecisionClient (when container.decision_client is None)
            with respx.mock(assert_all_called=True) as mock_http:
                mock_http.post(
                    f"https://sys1-route.example.test/v1/systemone?api_key={secret_q}"
                ).mock(return_value=httpx.Response(200, json=_DECISION_OK_BODY))
                r_a = await api.post("/api/model-routes/air_judge_a/test")

            assert r_a.status_code == 200, r_a.text
            body_a = r_a.json()
            assert body_a["ok"] is True
            assert body_a["purpose"] == "air_judge_a"
            assert body_a["mode"] == "decision"
            assert body_a["protocol"] == "decision_systemone"
            assert body_a["provider_id"] == "prov_sys1_route"
            assert body_a["model_id"] == "jev-latest"
            assert body_a["status_code"] == 200
            assert body_a["reply_preview"] == "choice=yes (p=0.94), noul=0.88"
            assert body_a["endpoint_url"] == "https://sys1-route.example.test/v1/systemone?api_key=[REDACTED]"
            assert secret_q not in r_a.text and sys1_key not in r_a.text

            # 2) Draft override on air_judge_b (decision_gemini) succeeds without mutating DB
            with respx.mock(assert_all_called=True) as mock_http:
                mock_http.post(
                    f"https://dgem-route.example.test/v1beta/decisions?key={secret_q}"
                ).mock(return_value=httpx.Response(200, json=_DECISION_OK_BODY))
                r_b = await api.post(
                    "/api/model-routes/air_judge_b/test",
                    json={"provider_id": "prov_dgem_route", "model_id": "gemini-decision-2"},
                )

            assert r_b.status_code == 200, r_b.text
            body_b = r_b.json()
            assert body_b["ok"] is True
            assert body_b["purpose"] == "air_judge_b"
            assert body_b["protocol"] == "decision_gemini"
            assert body_b["endpoint_url"] == "https://dgem-route.example.test/v1beta/decisions?key=[REDACTED]"
            assert secret_q not in r_b.text and dgem_key not in r_b.text
            assert (await _route_row(db, "air_judge_b"))[:2] == (None, None)

            # 3) Unconfigured air_judge_b & upstream 503 return ok=False (never 500)
            r_uncfg = await api.post("/api/model-routes/air_judge_b/test")
            assert r_uncfg.status_code == 200
            assert r_uncfg.json()["ok"] is False
            assert r_uncfg.json()["purpose"] == "air_judge_b"

            with respx.mock(assert_all_called=True) as mock_http:
                mock_http.post(
                    f"https://sys1-route.example.test/v1/systemone?api_key={secret_q}"
                ).mock(return_value=httpx.Response(503, json={"error": {"message": "decision service busy"}}))
                r_503 = await api.post("/api/model-routes/air_judge_a/test")
            assert r_503.status_code == 200
            d_503 = r_503.json()
            assert d_503["ok"] is False
            assert d_503["status_code"] == 503
            assert "decision service busy" in d_503["error"]

            assert await _trace_count(db) == 0
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_create_app_lifespan_wires_and_closes_decision_client(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RP_TOWN_DISABLE_SCHEDULER", "1")
    cfg = Settings(
        data_dir=tmp_path / "lifespan_data",
        admin_password="DecisionLifespanPass!2026",
        frontend_dist_dir=tmp_path / "missing_dist",
    )
    app = create_app(settings=cfg)
    aclose_called = False

    async with app.router.lifespan_context(app):
        container = app.state.container
        dc = container.decision_client
        assert isinstance(dc, DecisionClient)
        assert app.state.decision_client is dc
        assert container.air_coordinator is not None
        assert container.air_coordinator.decision_client is dc
        assert dc.wire_inspector is container.wire_inspector

        orig_aclose = dc.aclose

        async def _spy_aclose() -> None:
            nonlocal aclose_called
            aclose_called = True
            await orig_aclose()

        dc.aclose = _spy_aclose  # type: ignore[method-assign]

    assert aclose_called is True


# ---------------------------------------------------------------------------
# 9. P2-04: Atomic provider protocol switch / route save / apply-utility-default
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p2_04_provider_protocol_switch_and_route_save_are_atomic_under_concurrency(
    tmp_path: Path,
) -> None:
    """Provider protocol updates, route saves, and apply-utility-default run atomically inside write_transaction()."""
    app, _, db, _ = await _setup_stack(tmp_path)
    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as api:
            await _create_all_protocol_providers(api)

            # 1) Direct post-switch rejection: once p_sys1 is switched to openai_chat, binding air_judge_a
            # with a non-decision custom model ID MUST fail (400).
            r_to_chat = await api.put("/api/providers/p_sys1", json={"protocol": "openai_chat"})
            assert r_to_chat.status_code == 200 and r_to_chat.json()["protocol"] == "openai_chat"
            r_bind_bad = await api.put(
                "/api/model-routes",
                json={"purpose": "air_judge_a", "provider_id": "p_sys1", "model_id": "custom-judge-1"},
            )
            assert r_bind_bad.status_code == 400
            assert r_bind_bad.json()["error"]["code"] == "ERR_PROTOCOL_PURPOSE_MISMATCH"
            assert (await _route_row(db, "air_judge_a"))[0] is None

            # 2) Direct bound-provider guard: once air_judge_a is bound to p_sys1 (decision_systemone)
            # with a custom model ID, switching p_sys1 to openai_chat MUST fail (400) and preserve both rows intact.
            r_back_dec = await api.put("/api/providers/p_sys1", json={"protocol": "decision_systemone"})
            assert r_back_dec.status_code == 200
            r_bind_ok = await api.put(
                "/api/model-routes",
                json={"purpose": "air_judge_a", "provider_id": "p_sys1", "model_id": "custom-judge-1"},
            )
            assert r_bind_ok.status_code == 200
            r_switch_bad = await api.put("/api/providers/p_sys1", json={"protocol": "openai_chat"})
            assert r_switch_bad.status_code == 400
            assert r_switch_bad.json()["error"]["code"] == "ERR_PROTOCOL_PURPOSE_MISMATCH"
            p_sys1_row = await db.fetchone("SELECT protocol FROM providers WHERE id = 'p_sys1'")
            assert p_sys1_row is not None and p_sys1_row["protocol"] == "decision_systemone"
            assert (await _route_row(db, "air_judge_a"))[:2] == ("p_sys1", "custom-judge-1")

            # 3) Real concurrency race (Direction A: switch-to-chat vs bind-air_judge_b while _write_lock is contested).
            # Before P2-04, both requests ran SELECT validation outside write_transaction() and BOTH committed (200+200),
            # stranding an openai_chat provider with a non-decision model on air_judge_b.
            r_create_race1 = await api.post(
                "/api/providers",
                json={
                    "id": "p_race_1",
                    "name": "Race Provider 1",
                    "protocol": "decision_systemone",
                    "base_url": "https://race1.example.test/v1",
                },
            )
            assert r_create_race1.status_code == 201

            async with db._write_lock:
                switch_task = asyncio.create_task(
                    api.put("/api/providers/p_race_1", json={"protocol": "openai_chat"})
                )
                await asyncio.sleep(0.03)
                bind_task = asyncio.create_task(
                    api.put(
                        "/api/model-routes",
                        json={"purpose": "air_judge_b", "provider_id": "p_race_1", "model_id": "custom-judge-race-1"},
                    )
                )
                await asyncio.sleep(0.03)

            r_switch_1, r_bind_1 = await asyncio.gather(switch_task, bind_task)
            assert sorted((r_switch_1.status_code, r_bind_1.status_code)) == [200, 400], (
                r_switch_1.status_code,
                r_switch_1.text,
                r_bind_1.status_code,
                r_bind_1.text,
            )
            loser_1 = r_bind_1 if r_bind_1.status_code == 400 else r_switch_1
            assert loser_1.json()["error"]["code"] == "ERR_PROTOCOL_PURPOSE_MISMATCH"

            race1_prov = await db.fetchone("SELECT protocol FROM providers WHERE id = 'p_race_1'")
            race1_route = await _route_row(db, "air_judge_b")
            assert race1_prov is not None
            if race1_prov["protocol"] == "openai_chat":
                assert race1_route[0] != "p_race_1", "Stranded openai_chat provider on air_judge_b!"
            else:
                assert race1_prov["protocol"] == "decision_systemone"
                assert race1_route[:2] == ("p_race_1", "custom-judge-race-1")

            # 4) Real concurrency race (Direction B: bind-air_judge_b first, switch-to-chat second).
            r_clear_b = await api.put(
                "/api/model-routes",
                json={"purpose": "air_judge_b", "provider_id": None, "model_id": None},
            )
            assert r_clear_b.status_code == 200
            r_create_race2 = await api.post(
                "/api/providers",
                json={
                    "id": "p_race_2",
                    "name": "Race Provider 2",
                    "protocol": "decision_systemone",
                    "base_url": "https://race2.example.test/v1",
                },
            )
            assert r_create_race2.status_code == 201

            async with db._write_lock:
                bind_task_2 = asyncio.create_task(
                    api.put(
                        "/api/model-routes",
                        json={"purpose": "air_judge_b", "provider_id": "p_race_2", "model_id": "custom-judge-race-2"},
                    )
                )
                await asyncio.sleep(0.03)
                switch_task_2 = asyncio.create_task(
                    api.put("/api/providers/p_race_2", json={"protocol": "openai_chat"})
                )
                await asyncio.sleep(0.03)

            r_bind_2, r_switch_2 = await asyncio.gather(bind_task_2, switch_task_2)
            assert sorted((r_bind_2.status_code, r_switch_2.status_code)) == [200, 400], (
                r_bind_2.status_code,
                r_bind_2.text,
                r_switch_2.status_code,
                r_switch_2.text,
            )
            loser_2 = r_switch_2 if r_switch_2.status_code == 400 else r_bind_2
            assert loser_2.json()["error"]["code"] == "ERR_PROTOCOL_PURPOSE_MISMATCH"

            race2_prov = await db.fetchone("SELECT protocol FROM providers WHERE id = 'p_race_2'")
            race2_route = await _route_row(db, "air_judge_b")
            assert race2_prov is not None
            if race2_prov["protocol"] == "openai_chat":
                assert race2_route[0] != "p_race_2", "Stranded openai_chat provider on air_judge_b!"
            else:
                assert race2_prov["protocol"] == "decision_systemone"
                assert race2_route[:2] == ("p_race_2", "custom-judge-race-2")

            # 5) Concurrent apply_utility_default atomicity:
            # Start POST /api/model-routes/apply-utility-default while _write_lock is held, then commit
            # clearing utility_default before releasing _write_lock. Under pre-P2-04 code, apply-utility-default
            # cached default_row before acquiring _write_lock and still returned 200, polluting all 6 text routes.
            r_set_util = await api.put(
                "/api/model-routes",
                json={"purpose": "utility_default", "provider_id": "p_chat", "model_id": "gpt-4o-mini"},
            )
            assert r_set_util.status_code == 200

            async with db._write_lock:
                apply_util_task = asyncio.create_task(api.post("/api/model-routes/apply-utility-default"))
                await asyncio.sleep(0.05)
                await db.conn.execute("BEGIN IMMEDIATE;")
                try:
                    await db.conn.execute(
                        "UPDATE model_routes SET provider_id = NULL, provider_key_id = NULL, model_id = NULL "
                        "WHERE purpose = 'utility_default'"
                    )
                    await db.conn.execute("COMMIT;")
                except BaseException:
                    await db.conn.execute("ROLLBACK;")
                    raise

            r_apply_util = await apply_util_task
            assert r_apply_util.status_code == 400, r_apply_util.text
            assert r_apply_util.json()["error"]["code"] == "ERR_UTILITY_DEFAULT_UNCONFIGURED"
            for p_name in (
                "schedule_planner",
                "schedule_revisor",
                "memory_summarizer",
                "persona_judge",
                "backstage",
                "chat_image_prompt",
                "chat_assist",
            ):
                assert (await _route_row(db, p_name))[0] is None, p_name
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 10. 2B: Generic-Provider Decision Model Routing, Test Dispatch & Protocol Switch
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_api_2b_generic_provider_decision_routing_test_model_and_protocol_switch(
    tmp_path: Path,
) -> None:
    """Verify 2B end-to-end API contract:
    1) Generic providers (`openai_responses`, `openai_chat`, `gemini_native`) accept recognized
       decision models on `air_judge_a/b` (primary & fallback) and `test-model` (`test_mode="decision"`),
       dispatching directly to `/v1beta/decisions` (with `x-goog-api-key` + `input`) or
       `/v1/systemone` (with `Authorization: Bearer` + `state`).
    2) Ordinary chat models (`deepseek-v4.1-flash`, `gemini-4-hydrogen`, `gpt-4o`) and cross-family
       mismatches (`gemini_native` + `jev-latest`) are strictly rejected with 400
       `ERR_PROTOCOL_PURPOSE_MISMATCH` and 0 upstream calls.
    3) `PUT /api/providers/{id}` switching `decision_gemini` -> `openai_responses` allows
       `gemini-decision-2` while rejecting custom model IDs like `my-custom-judge`.
    """
    api, upstream, db, stub = await _setup_test_model_stack(tmp_path)
    try:
        # 1) Positive test-model dispatches on generic providers with test_mode="decision"
        positive_test_cases: tuple[tuple[str, str, str, str, str], ...] = (
            ("p_resp", "gemini-decision-2", "/v1beta/decisions", "x-goog-api-key", "input"),
            ("p_chat", "jev-latest", "/v1/systemone", "authorization", "state"),
            ("p_resp", "Decider-Flash -v1.3", "/v1/systemone", "authorization", "state"),
            ("p_gem", "gemini-decision-2", "/v1beta/decisions", "x-goog-api-key", "input"),
        )
        for pid, model_id, suffix, auth_header, body_key in positive_test_cases:
            stub.requests.clear()
            if suffix == "/v1beta/decisions":
                stub.queue = [
                    httpx.Response(
                        200,
                        json={
                            "answers": _DECISION_OK_BODY["answers"],
                            "usage": {
                                "total_input_tokens": 146,
                                "input_tokens_by_modality": [{"modality": "TEXT", "token_count": 146}],
                                "total_output_tokens": 0,
                                "total_tokens": 146,
                            },
                        },
                    )
                ]
            resp = await api.post(
                f"/api/providers/{pid}/test-model",
                json={"model_id": model_id, "key_id": f"{pid}_k_alt", "test_mode": "decision"},
            )
            assert resp.status_code == 200, (pid, model_id, resp.text)
            body = resp.json()
            assert set(body) == _TEST_MODEL_RESULT_KEYS
            assert body["ok"] is True
            assert body["mode"] == "decision"
            assert body["endpoint_url"].endswith(suffix)
            assert body["reply_preview"] == "choice=yes (p=0.94), noul=0.88"
            assert len(stub.requests) == 1
            sent = stub.requests[0]
            assert sent.url.path.endswith(suffix)
            expected_auth = f"sk-{pid}-alt" if auth_header == "x-goog-api-key" else f"Bearer sk-{pid}-alt"
            assert sent.headers.get(auth_header) == expected_auth
            sent_json = json.loads(sent.content.decode("utf-8"))
            assert body_key in sent_json
            other_key = "state" if body_key == "input" else "input"
            assert other_key not in sent_json

        # Default test_mode="auto" on generic providers remains chat (zero regression)
        stub.requests.clear()
        r_auto = await api.post(
            "/api/providers/p_resp/test-model",
            json={"model_id": "gpt-4.1-mini", "test_mode": "auto"},
        )
        assert r_auto.status_code == 200 and r_auto.json()["mode"] == "chat"
        assert stub.requests[0].url.path.endswith("/responses")

        # 2) Reverse guardrails on test-model (test_mode="decision"): 400 before any HTTP call
        stub.requests.clear()
        for pid, bad_model in (
            ("p_resp", "deepseek-v4.1-flash"),
            ("p_resp", "gemini-4-hydrogen"),
            ("p_chat", "gpt-4o"),
            ("p_gem", "jev-latest"),
            ("p_gem", "gemini-4-hydrogen"),
            ("p_emb", "gemini-decision-2"),
            ("p_rr", "jev-latest"),
        ):
            r_bad_tm = await api.post(
                f"/api/providers/{pid}/test-model",
                json={"model_id": bad_model, "test_mode": "decision"},
            )
            assert r_bad_tm.status_code == 400, (pid, bad_model, r_bad_tm.text)
            assert r_bad_tm.json()["error"]["code"] == "ERR_PROTOCOL_PURPOSE_MISMATCH"
        assert stub.requests == []

        # 3) PUT /api/model-routes accepts recognized decision models on generic providers
        #    (primary + fallback) and rejects ordinary chat / cross-family mismatches.
        for purpose, pid, model_id, fb_pid, fb_mid in (
            ("air_judge_a", "p_resp", "gemini-decision-2", "p_chat", "jev-latest"),
            ("air_judge_b", "p_gem", "models/gemini-decision-2", "p_resp", "Decider-Flash -v1.3"),
        ):
            r_ok = await api.put(
                "/api/model-routes",
                json={
                    "purpose": purpose,
                    "provider_id": pid,
                    "model_id": model_id,
                    "fallback_provider_id": fb_pid,
                    "fallback_model_id": fb_mid,
                },
            )
            assert r_ok.status_code == 200, (purpose, pid, model_id, r_ok.text)
            assert await _route_row(db, purpose) == (pid, model_id, fb_pid, fb_mid)

        # Saved generic air_judge_a route connectivity test routes to /v1beta/decisions
        stub.requests.clear()
        r_rt_ok = await api.post("/api/model-routes/air_judge_a/test")
        assert r_rt_ok.status_code == 200, r_rt_ok.text
        rt_body = r_rt_ok.json()
        assert rt_body["ok"] is True
        assert rt_body["protocol"] == "decision_gemini"
        assert rt_body["endpoint_url"].endswith("/v1beta/decisions")
        assert len(stub.requests) == 1

        # Draft route test with ordinary chat model returns ok=False + ERR_PROTOCOL_PURPOSE_MISMATCH, 0 HTTP calls
        stub.requests.clear()
        r_rt_bad = await api.post(
            "/api/model-routes/air_judge_a/test",
            json={"provider_id": "p_resp", "model_id": "deepseek-v4.1-flash"},
        )
        assert r_rt_bad.status_code == 200
        rt_bad_body = r_rt_bad.json()
        assert rt_bad_body["ok"] is False
        assert rt_bad_body["error_code"] == "ERR_PROTOCOL_PURPOSE_MISMATCH"
        assert stub.requests == []

        # Reverse guardrail on PUT /api/model-routes (primary & fallback)
        saved_a_before = await _route_row(db, "air_judge_a")
        for bad_payload in (
            {"purpose": "air_judge_a", "provider_id": "p_resp", "model_id": "deepseek-v4.1-flash"},
            {"purpose": "air_judge_a", "provider_id": "p_resp", "model_id": "gemini-4-hydrogen"},
            {"purpose": "air_judge_a", "provider_id": "p_chat", "model_id": "gpt-4o"},
            {"purpose": "air_judge_a", "provider_id": "p_gem", "model_id": "jev-latest"},
            {"purpose": "air_judge_a", "provider_id": "p_resp", "model_id": None},
            {"purpose": "air_judge_a", "provider_id": "p_emb", "model_id": "gemini-decision-2"},
            {"purpose": "air_judge_a", "provider_id": "p_rr", "model_id": "jev-latest"},
            {
                "purpose": "air_judge_a",
                "provider_id": "p_resp",
                "model_id": "gemini-decision-2",
                "fallback_provider_id": "p_resp",
                "fallback_model_id": "deepseek-v4.1-flash",
            },
            {
                "purpose": "air_judge_a",
                "provider_id": "p_resp",
                "model_id": "gemini-decision-2",
                "fallback_provider_id": "p_gem",
                "fallback_model_id": "jev-latest",
            },
        ):
            r_rej = await api.put("/api/model-routes", json=bad_payload)
            assert r_rej.status_code == 400, (bad_payload, r_rej.text)
            assert r_rej.json()["error"]["code"] == "ERR_PROTOCOL_PURPOSE_MISMATCH"
        assert await _route_row(db, "air_judge_a") == saved_a_before

        # 4) PUT /api/providers/{id}: switching decision_gemini -> openai_responses depends on bound model ID
        r_bind_gem2 = await api.put(
            "/api/model-routes",
            json={
                "purpose": "air_judge_a",
                "provider_id": "p_dgem",
                "model_id": "gemini-decision-2",
                "fallback_provider_id": None,
                "fallback_model_id": None,
            },
        )
        assert r_bind_gem2.status_code == 200
        r_sw_allow = await api.put("/api/providers/p_dgem", json={"protocol": "openai_responses"})
        assert r_sw_allow.status_code == 200, r_sw_allow.text
        assert r_sw_allow.json()["protocol"] == "openai_responses"

        # Switch back to decision_gemini, bind custom name `my-custom-judge` -> switching to openai_responses MUST 400
        assert (await api.put("/api/providers/p_dgem", json={"protocol": "decision_gemini"})).status_code == 200
        assert (
            await api.put(
                "/api/model-routes",
                json={"purpose": "air_judge_a", "provider_id": "p_dgem", "model_id": "my-custom-judge"},
            )
        ).status_code == 200
        r_sw_deny = await api.put("/api/providers/p_dgem", json={"protocol": "openai_responses"})
        assert r_sw_deny.status_code == 400, r_sw_deny.text
        assert r_sw_deny.json()["error"]["code"] == "ERR_PROTOCOL_PURPOSE_MISMATCH"
        p_dgem_row = await db.fetchone("SELECT protocol FROM providers WHERE id = 'p_dgem'")
        assert p_dgem_row is not None and p_dgem_row["protocol"] == "decision_gemini"

        # 5) apply-utility-default still strictly skips air_judge_a/b even when bound to generic-compatible routes
        assert (
            await api.put(
                "/api/model-routes",
                json={"purpose": "utility_default", "provider_id": "p_chat", "model_id": "gpt-4o-mini"},
            )
        ).status_code == 200
        r_apply = await api.post("/api/model-routes/apply-utility-default")
        assert r_apply.status_code == 200
        assert (await _route_row(db, "air_judge_a"))[:2] == ("p_dgem", "my-custom-judge")
        assert (await _route_row(db, "air_judge_b"))[:2] == ("p_gem", "models/gemini-decision-2")

        assert await _trace_count(db) == 0
    finally:
        await api.aclose()
        await upstream.aclose()
        await db.close()
