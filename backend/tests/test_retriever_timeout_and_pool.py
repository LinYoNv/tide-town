"""Tests for EmbeddingClient per-request timeouts, dedicated pool self-healing, and app lifespan wiring."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.db.crypto import SecretManager
from app.db.database import Database, utc_now_iso
from app.db.migrations import run_migrations
from app.main import (
    SHARED_HTTP_KEEPALIVE_EXPIRY_S,
    SHARED_HTTP_MAX_CONNECTIONS,
    SHARED_HTTP_MAX_KEEPALIVE_CONNECTIONS,
    create_app,
)
from app.memory.retriever import (
    EMBEDDING_HTTP_KEEPALIVE_EXPIRY_S,
    EMBEDDING_HTTP_MAX_CONNECTIONS,
    EMBEDDING_HTTP_MAX_KEEPALIVE_CONNECTIONS,
    EMBEDDING_POOL_CONNECT_ERROR_RECYCLE_THRESHOLD,
    EmbeddingClient,
    MemoryRetriever,
    _build_request_timeout,
    build_embedding_http_client,
)


async def _setup_db(tmp_path: Path) -> tuple[Database, Settings, SecretManager]:
    cfg = Settings(data_dir=tmp_path / "data")
    cfg.ensure_data_dirs()
    db = Database(cfg.db_path)
    await db.connect()
    await run_migrations(db)
    secrets = SecretManager(cfg.secret_path)
    return db, cfg, secrets


async def _seed_routes(
    db: Database,
    secrets: SecretManager,
    *,
    emb_params: dict[str, Any] | None = None,
    rerank_params: dict[str, Any] | None = None,
) -> None:
    now = utc_now_iso()
    enc = secrets.encrypt("sk-pool-test-secret")
    await db.execute_write(
        """
        INSERT INTO providers
          (id, name, protocol, base_url, api_key_enc, enabled, created_at, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(id) DO UPDATE SET
          base_url = excluded.base_url,
          api_key_enc = excluded.api_key_enc,
          enabled = excluded.enabled,
          updated_at = excluded.updated_at
        """,
        (
            "prov_pool_test",
            "Pool Test Provider",
            "openai_chat",
            "https://pool.example.test/v1",
            enc,
            1,
            now,
            now,
        ),
    )
    await db.execute_write(
        """
        INSERT INTO model_routes (purpose, provider_id, provider_key_id, model_id, params_json, updated_at)
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(purpose) DO UPDATE SET
          provider_id = excluded.provider_id,
          model_id = excluded.model_id,
          params_json = excluded.params_json,
          updated_at = excluded.updated_at
        """,
        ("embedding", "prov_pool_test", None, "text-embedding-3-small", json.dumps(emb_params or {}), now),
    )
    await db.execute_write(
        """
        INSERT INTO model_routes (purpose, provider_id, provider_key_id, model_id, params_json, updated_at)
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(purpose) DO UPDATE SET
          provider_id = excluded.provider_id,
          model_id = excluded.model_id,
          params_json = excluded.params_json,
          updated_at = excluded.updated_at
        """,
        ("rerank", "prov_pool_test", None, "BAAI/bge-reranker-v2-m3", json.dumps(rerank_params or {}), now),
    )


def _ok_response_for_request(request: httpx.Request) -> httpx.Response:
    if request.url.path.endswith("/embeddings"):
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.6, 0.8]}]})
    if request.url.path.endswith("/rerank"):
        return httpx.Response(
            200,
            json={
                "results": [
                    {"index": 0, "relevance_score": 0.92},
                    {"index": 1, "relevance_score": 0.41},
                ]
            },
        )
    raise AssertionError(f"Unexpected request URL: {request.url}")


# ---------------------------------------------------------------------------
# 1. Explicit per-request timeout overrides shared 120s pool timeout
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_per_request_timeouts_override_shared_120s_pool_and_respect_route_params(
    tmp_path: Path,
) -> None:
    db, cfg, secrets = await _setup_db(tmp_path)
    try:
        await _seed_routes(db, secrets)

        seen_timeouts: list[tuple[str, dict[str, Any]]] = []

        def _handler(request: httpx.Request) -> httpx.Response:
            seen_timeouts.append((request.url.path, dict(request.extensions["timeout"])))
            return _ok_response_for_request(request)

        shared_client = httpx.AsyncClient(
            transport=httpx.MockTransport(_handler),
            timeout=httpx.Timeout(120.0, connect=10.0),
        )
        try:
            emb_client = EmbeddingClient(
                db=db,
                settings=cfg,
                secrets=secrets,
                http_client=shared_client,
                owns_http_client=False,
            )

            emb_res = await emb_client.embed_texts(["默认超时检查"])
            assert emb_res is not None
            rr_res = await emb_client.rerank("咖啡馆", ["拿铁", "书架"])
            assert rr_res == {0: pytest.approx(0.92), 1: pytest.approx(0.41)}
            test_emb_res = await emb_client.test_embedding()
            assert test_emb_res["ok"] is True
            test_rr_res = await emb_client.test_rerank()
            assert test_rr_res["ok"] is True

            assert seen_timeouts == [
                ("/v1/embeddings", {"connect": 5.0, "read": 10.0, "write": 10.0, "pool": 3.0}),
                ("/v1/rerank", {"connect": 3.0, "read": 5.0, "write": 5.0, "pool": 3.0}),
                ("/v1/embeddings", {"connect": 5.0, "read": 10.0, "write": 10.0, "pool": 3.0}),
                ("/v1/rerank", {"connect": 3.0, "read": 8.0, "write": 8.0, "pool": 3.0}),
            ]
            for _, timeout_ext in seen_timeouts:
                assert timeout_ext["read"] != 120.0
                assert timeout_ext["connect"] != 10.0

            # Custom route_params["timeout_s"] overrides defaults and caps connect/pool cleanly
            seen_timeouts.clear()
            await _seed_routes(
                db,
                secrets,
                emb_params={"timeout_s": 6.5},
                rerank_params={"timeout_s": 2.0},
            )
            assert await emb_client.embed_texts(["自定义超时 6.5s"]) is not None
            assert await emb_client.rerank("咖啡馆", ["拿铁", "书架"]) is not None

            await _seed_routes(
                db,
                secrets,
                emb_params={"timeout_s": 1.8},
                rerank_params={"timeout_s": 4.5},
            )
            assert await emb_client.embed_texts(["小超时截断 connect/pool"]) is not None
            assert await emb_client.rerank("咖啡馆", ["拿铁", "书架"]) is not None

            assert seen_timeouts == [
                ("/v1/embeddings", {"connect": 5.0, "read": 6.5, "write": 6.5, "pool": 3.0}),
                ("/v1/rerank", {"connect": 2.0, "read": 2.0, "write": 2.0, "pool": 2.0}),
                ("/v1/embeddings", {"connect": 1.8, "read": 1.8, "write": 1.8, "pool": 1.8}),
                ("/v1/rerank", {"connect": 3.0, "read": 4.5, "write": 4.5, "pool": 3.0}),
            ]

            # Floor clamp guard in _build_request_timeout
            clamped = _build_request_timeout(0.1, connect_cap=5.0, pool_cap=3.0)
            assert clamped.read == 0.5
            assert clamped.connect == 0.5
            assert clamped.pool == 0.5
        finally:
            await shared_client.aclose()
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 2. PoolTimeout self-healing (single retry, bounded degradation, concurrency safety)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("method_name", ["embed_texts", "rerank", "test_embedding", "test_rerank"])
async def test_pool_timeout_recycles_owned_pool_and_retries_once_successfully(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    method_name: str,
) -> None:
    db, cfg, secrets = await _setup_db(tmp_path)
    try:
        await _seed_routes(db, secrets)
        created_clients: list[httpx.AsyncClient] = []
        retry_timeouts: list[dict[str, Any]] = []

        def _pool_timeout_handler(request: httpx.Request) -> httpx.Response:
            raise httpx.PoolTimeout("simulated pool exhaustion", request=request)

        def _healthy_handler(request: httpx.Request) -> httpx.Response:
            retry_timeouts.append(dict(request.extensions["timeout"]))
            return _ok_response_for_request(request)

        initial_client = httpx.AsyncClient(
            transport=httpx.MockTransport(_pool_timeout_handler),
            timeout=httpx.Timeout(120.0, connect=10.0),
        )

        def _factory() -> httpx.AsyncClient:
            fresh = httpx.AsyncClient(
                transport=httpx.MockTransport(_healthy_handler),
                timeout=httpx.Timeout(120.0, connect=10.0),
            )
            created_clients.append(fresh)
            return fresh

        emb_client = EmbeddingClient(
            db=db,
            settings=cfg,
            secrets=secrets,
            http_client=initial_client,
            owns_http_client=True,
            http_client_factory=_factory,
        )
        try:
            with caplog.at_level(logging.WARNING, logger="app.memory.retriever"):
                if method_name == "embed_texts":
                    res = await emb_client.embed_texts(["自愈向量"])
                    assert res is not None and res[0] == "text-embedding-3-small"
                    expected_timeout = {"connect": 5.0, "read": 10.0, "write": 10.0, "pool": 3.0}
                elif method_name == "rerank":
                    res = await emb_client.rerank("咖啡馆", ["拿铁", "书架"])
                    assert res == {0: pytest.approx(0.92), 1: pytest.approx(0.41)}
                    expected_timeout = {"connect": 3.0, "read": 5.0, "write": 5.0, "pool": 3.0}
                elif method_name == "test_embedding":
                    res = await emb_client.test_embedding()
                    assert res["ok"] is True and res["dimensions"] == 2
                    expected_timeout = {"connect": 5.0, "read": 10.0, "write": 10.0, "pool": 3.0}
                else:
                    res = await emb_client.test_rerank()
                    assert res["ok"] is True and res["scored_count"] == 2
                    expected_timeout = {"connect": 3.0, "read": 8.0, "write": 8.0, "pool": 3.0}

            assert len(created_clients) == 1
            assert initial_client.is_closed is True
            assert emb_client._http_client is created_clients[0]
            assert created_clients[0].is_closed is False
            assert retry_timeouts == [expected_timeout]
            assert any("PoolTimeout" in r.message for r in caplog.records)
            assert any("Recycled dedicated embedding HTTP pool" in r.message for r in caplog.records)
        finally:
            await emb_client.aclose()
            if not initial_client.is_closed:
                await initial_client.aclose()
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_pool_timeout_retry_is_bounded_and_non_owned_pool_is_not_recycled(
    tmp_path: Path,
) -> None:
    db, cfg, secrets = await _setup_db(tmp_path)
    try:
        await _seed_routes(db, secrets)

        # (a) Owned pool: both initial pool and freshly recycled pool raise PoolTimeout -> stops after 1 retry
        call_count = 0
        factory_calls = 0

        def _always_pool_timeout(request: httpx.Request) -> httpx.Response:
            nonlocal call_count
            call_count += 1
            raise httpx.PoolTimeout(f"still exhausted #{call_count}", request=request)

        pool_1 = httpx.AsyncClient(transport=httpx.MockTransport(_always_pool_timeout))

        def _factory() -> httpx.AsyncClient:
            nonlocal factory_calls
            factory_calls += 1
            return httpx.AsyncClient(transport=httpx.MockTransport(_always_pool_timeout))

        emb_owned = EmbeddingClient(
            db=db,
            settings=cfg,
            secrets=secrets,
            http_client=pool_1,
            owns_http_client=True,
            http_client_factory=_factory,
        )
        try:
            assert await emb_owned.embed_texts(["连续池超时"]) is None
            assert factory_calls == 1
            assert call_count == 2
            assert pool_1.is_closed is True
            pool_2 = emb_owned._http_client
            assert pool_2 is not None and pool_2 is not pool_1 and pool_2.is_closed is False

            # test_embedding / test_rerank also degrade cleanly without raising
            probe_emb = await emb_owned.test_embedding()
            assert probe_emb["ok"] is False
            assert "PoolTimeout" in (probe_emb["error"] or "")
            assert factory_calls == 2
            assert call_count == 4

            probe_rr = await emb_owned.test_rerank()
            assert probe_rr["ok"] is False
            assert "PoolTimeout" in (probe_rr["error"] or "")
            assert factory_calls == 3
            assert call_count == 6
        finally:
            await emb_owned.aclose()

        # (b) External shared pool (owns_http_client=False) must NOT be closed or recycled on PoolTimeout
        shared_calls = 0
        shared_factory_calls = 0

        def _shared_pool_timeout(request: httpx.Request) -> httpx.Response:
            nonlocal shared_calls
            shared_calls += 1
            raise httpx.PoolTimeout("shared timeout", request=request)

        def _unused_factory() -> httpx.AsyncClient:
            nonlocal shared_factory_calls
            shared_factory_calls += 1
            return httpx.AsyncClient(transport=httpx.MockTransport(_ok_response_for_request))

        shared_pool = httpx.AsyncClient(transport=httpx.MockTransport(_shared_pool_timeout))
        try:
            emb_shared = EmbeddingClient(
                db=db,
                settings=cfg,
                secrets=secrets,
                http_client=shared_pool,
                owns_http_client=False,
                http_client_factory=_unused_factory,
            )
            assert await emb_shared.embed_texts(["外部共享池不自建"]) is None
            assert shared_calls == 1
            assert shared_factory_calls == 0
            assert shared_pool.is_closed is False
            assert emb_shared._http_client is shared_pool
        finally:
            await shared_pool.aclose()
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_concurrent_pool_timeouts_recycle_pool_only_once(tmp_path: Path) -> None:
    db, cfg, secrets = await _setup_db(tmp_path)
    try:
        await _seed_routes(db, secrets)
        entered = 0
        both_entered = asyncio.Event()

        async def _concurrent_timeout(request: httpx.Request) -> httpx.Response:
            nonlocal entered
            entered += 1
            if entered == 2:
                both_entered.set()
            await both_entered.wait()
            raise httpx.PoolTimeout("concurrent saturation", request=request)

        factory_calls = 0
        fresh_clients: list[httpx.AsyncClient] = []

        def _factory() -> httpx.AsyncClient:
            nonlocal factory_calls
            factory_calls += 1
            c = httpx.AsyncClient(transport=httpx.MockTransport(_ok_response_for_request))
            fresh_clients.append(c)
            return c

        initial_pool = httpx.AsyncClient(transport=httpx.MockTransport(_concurrent_timeout))
        emb_client = EmbeddingClient(
            db=db,
            settings=cfg,
            secrets=secrets,
            http_client=initial_pool,
            owns_http_client=True,
            http_client_factory=_factory,
        )
        try:
            res_a, res_b = await asyncio.gather(
                emb_client.embed_texts(["并发 A"]),
                emb_client.embed_texts(["并发 B"]),
            )
            assert res_a is not None
            assert res_b is not None
            assert factory_calls == 1
            assert initial_pool.is_closed is True
            assert emb_client._http_client is fresh_clients[0]
        finally:
            await emb_client.aclose()
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 3. Consecutive ConnectError/ConnectTimeout threshold & aclose ownership
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_consecutive_connect_errors_recycle_on_threshold_and_reset_on_success(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    assert EMBEDDING_POOL_CONNECT_ERROR_RECYCLE_THRESHOLD == 3
    db, cfg, secrets = await _setup_db(tmp_path)
    try:
        await _seed_routes(db, secrets)

        # Sequence on pool_1: ConnectError, ConnectError, 200 OK (reset!), ConnectError, ConnectTimeout, ConnectError (3rd -> recycle!)
        pool1_actions: list[str] = [
            "connect_error",
            "connect_error",
            "ok",
            "connect_error",
            "connect_timeout",
            "connect_error",
        ]

        def _pool1_handler(request: httpx.Request) -> httpx.Response:
            action = pool1_actions.pop(0)
            if action == "connect_error":
                raise httpx.ConnectError("broken pipe", request=request)
            if action == "connect_timeout":
                raise httpx.ConnectTimeout("syn timeout", request=request)
            return _ok_response_for_request(request)

        pool_1 = httpx.AsyncClient(transport=httpx.MockTransport(_pool1_handler))
        created_pools: list[httpx.AsyncClient] = []

        def _factory() -> httpx.AsyncClient:
            fresh = httpx.AsyncClient(transport=httpx.MockTransport(_ok_response_for_request))
            created_pools.append(fresh)
            return fresh

        emb_client = EmbeddingClient(
            db=db,
            settings=cfg,
            secrets=secrets,
            http_client=pool_1,
            owns_http_client=True,
            http_client_factory=_factory,
        )
        try:
            with caplog.at_level(logging.WARNING, logger="app.memory.retriever"):
                # 2 consecutive ConnectErrors -> below threshold, NO recycle
                assert await emb_client.embed_texts(["err 1"]) is None
                assert await emb_client.embed_texts(["err 2"]) is None
                assert emb_client._consecutive_connect_errors == 2
                assert len(created_pools) == 0
                assert emb_client._http_client is pool_1
                assert pool_1.is_closed is False

                # 1 successful response -> resets consecutive error counter to 0
                ok_res = await emb_client.embed_texts(["healthy"])
                assert ok_res is not None
                assert emb_client._consecutive_connect_errors == 0
                assert len(created_pools) == 0
                assert emb_client._http_client is pool_1

                # 2 more connect failures -> still below threshold (proves counter actually reset!)
                assert await emb_client.embed_texts(["err 3a"]) is None
                assert await emb_client.embed_texts(["err 3b"]) is None
                assert emb_client._consecutive_connect_errors == 2
                assert len(created_pools) == 0
                assert pool_1.is_closed is False

                # 3rd consecutive connect error -> triggers recycle immediately and still degrades cleanly
                assert await emb_client.embed_texts(["err 3c"]) is None
                assert len(created_pools) == 1
                assert pool_1.is_closed is True
                assert emb_client._http_client is created_pools[0]
                assert emb_client._consecutive_connect_errors == 0
                assert any("consecutive ConnectError" in r.message for r in caplog.records)

                # Subsequent call uses the recycled healthy pool
                recovered = await emb_client.embed_texts(["recovered"])
                assert recovered is not None
                assert created_pools[0].is_closed is False
        finally:
            await emb_client.aclose()
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_aclose_only_closes_owned_http_client(tmp_path: Path) -> None:
    db, cfg, secrets = await _setup_db(tmp_path)
    try:
        external_shared = httpx.AsyncClient(transport=httpx.MockTransport(_ok_response_for_request))
        dedicated_owned = build_embedding_http_client()
        try:
            emb_external = EmbeddingClient(
                db=db,
                settings=cfg,
                secrets=secrets,
                http_client=external_shared,
                owns_http_client=False,
            )
            retriever_external = MemoryRetriever(
                db=db,
                settings=cfg,
                embedding_client=emb_external,
            )
            await retriever_external.aclose()
            assert external_shared.is_closed is False
            assert emb_external._http_client is external_shared

            emb_owned = EmbeddingClient(
                db=db,
                settings=cfg,
                secrets=secrets,
                http_client=dedicated_owned,
                owns_http_client=True,
                http_client_factory=build_embedding_http_client,
            )
            retriever_owned = MemoryRetriever(
                db=db,
                settings=cfg,
                embedding_client=emb_owned,
            )
            await retriever_owned.aclose()
            assert dedicated_owned.is_closed is True
            assert emb_owned._http_client is None

            # Idempotent second close
            await retriever_owned.aclose()
            assert dedicated_owned.is_closed is True
        finally:
            if not external_shared.is_closed:
                await external_shared.aclose()
            if not dedicated_owned.is_closed:
                await dedicated_owned.aclose()
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 4. Real create_app() lifespan wiring & shutdown cleanup
# ---------------------------------------------------------------------------


def test_app_lifespan_isolates_embedding_pool_sets_keepalive_expiry_and_closes_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RP_TOWN_DISABLE_SCHEDULER", "1")
    app_settings = Settings(data_dir=tmp_path / "app_lifespan_pool", admin_password="PoolPass!2026")
    app = create_app(app_settings)

    with TestClient(app) as client:
        assert client.get("/api/health").status_code == 200
        shared_client: httpx.AsyncClient = app.state.shared_http_client
        retriever: MemoryRetriever = app.state.container.memory_retriever
        emb_client: EmbeddingClient = retriever.embedding_client
        emb_pool: httpx.AsyncClient | None = emb_client._http_client

        assert emb_pool is not None
        assert emb_pool is not shared_client
        assert emb_client._owns_http_client is True
        assert emb_client._http_client_factory is build_embedding_http_client
        assert emb_pool.is_closed is False
        assert shared_client.is_closed is False

        shared_pool_impl = shared_client._transport._pool  # type: ignore[attr-defined]
        assert shared_pool_impl._max_connections == SHARED_HTTP_MAX_CONNECTIONS == 64
        assert shared_pool_impl._max_keepalive_connections == SHARED_HTTP_MAX_KEEPALIVE_CONNECTIONS == 24
        assert shared_pool_impl._keepalive_expiry == SHARED_HTTP_KEEPALIVE_EXPIRY_S == 30.0

        emb_pool_impl = emb_pool._transport._pool  # type: ignore[attr-defined]
        assert emb_pool_impl._max_connections == EMBEDDING_HTTP_MAX_CONNECTIONS == 24
        assert emb_pool_impl._max_keepalive_connections == EMBEDDING_HTTP_MAX_KEEPALIVE_CONNECTIONS == 12
        assert emb_pool_impl._keepalive_expiry == EMBEDDING_HTTP_KEEPALIVE_EXPIRY_S == 30.0

    # After lifespan exit, both dedicated embedding pool and shared pool must be closed
    assert emb_pool.is_closed is True
    assert emb_client._http_client is None
    assert shared_client.is_closed is True
