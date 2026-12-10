"""Tests for Embedding/Rerank proxy_url passthrough and POST /api/model-routes/{purpose}/test."""

from __future__ import annotations

import json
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
from app.db.migrations import run_migrations
from app.llm.client import LLMClient
from app.llm.wire_inspector import WireInspector
from app.memory.retriever import EmbeddingClient, MemoryRetriever
from app.runtime import AppContainer


async def _setup_stack(
    tmp_path: Path,
    *,
    attach_memory_retriever: bool = True,
) -> tuple[FastAPI, AppContainer, Database, SecretManager]:
    cfg = Settings(data_dir=tmp_path / "data")
    cfg.ensure_data_dirs()
    db = Database(cfg.db_path)
    await db.connect()
    await run_migrations(db)
    secrets = SecretManager(cfg.secret_path)
    wire = WireInspector(db=db, settings=cfg)
    llm_client = LLMClient(db=db, secrets=secrets, wire_inspector=wire, settings=cfg)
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
