"""Tests for Plan A retriever optimizations:
- `MemoryRetriever.embed_texts` chunked batch wrapper
- Cross-character query embedding TTL+LRU cache + parallel singleflight coalescing
- Character-scoped rerank short-TTL cache + parallel singleflight coalescing
- Empty-vector skip (zero wasted `/embeddings` calls + preserved FTS5 short-query expansion)
- `recall(..., use_cache=False)` & `/api/memories/recall-test` live-upstream bypass
- Backward compatibility with default `use_cache=False` on `EmbeddingClient` and custom stubs
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api import auth as auth_api
from app.api import memory as memory_api
from app.auth.service import AuthService
from app.config import Settings
from app.db.crypto import SecretManager
from app.db.database import Database, utc_now_iso
from app.db.migrations import run_migrations
from app.llm.wire_inspector import WireInspector
from app.memory.classifier import tokenize_zh
from app.memory.retriever import (
    EMBEDDING_QUERY_CACHE_MAX_SIZE,
    EMBEDDING_QUERY_CACHE_TTL_S,
    RERANK_CACHE_MAX_SIZE,
    RERANK_CACHE_TTL_S,
    EmbeddingClient,
    MemoryRetriever,
    _BoundedTTLCache,
)
from app.runtime import AppContainer


class _FakeClock:
    """Deterministic monotonic clock for TTL tests (zero sleep)."""

    def __init__(self, start: float = 1000.0) -> None:
        self.now = float(start)

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += float(seconds)


async def _setup_env(
    tmp_path: Path,
) -> tuple[Database, Settings, SecretManager, WireInspector]:
    cfg = Settings(data_dir=tmp_path / "data")
    cfg.ensure_data_dirs()
    db = Database(cfg.db_path)
    await db.connect()
    await run_migrations(db)
    secrets = SecretManager(cfg.secret_path)
    wire = WireInspector(db=db, settings=cfg)

    now = utc_now_iso()
    for cid, name in (("char_a", "林晚"), ("char_b", "苏清"), ("char_c", "顾舟")):
        await db.execute_write(
            """
            INSERT OR IGNORE INTO characters (id, name, persona_text, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (cid, name, f"你是{name}。", now, now),
        )
        await db.execute_write(
            """
            INSERT OR IGNORE INTO character_states (character_id, mood_updated_at, updated_at)
            VALUES (?, ?, ?)
            """,
            (cid, now, now),
        )
    return db, cfg, secrets, wire


async def _configure_route(
    db: Database,
    secrets: SecretManager,
    *,
    purpose: str,
    provider_id: str = "prov_cache",
    base_url: str = "https://cache-emb.example.test/v1",
    protocol: str = "openai_chat",
    model_id: str = "bge-m3",
    params: dict[str, Any] | None = None,
    enabled: int = 1,
    api_key: str = "sk-cache-test-secret",
) -> None:
    now = utc_now_iso()
    await db.execute_write(
        """
        INSERT INTO providers (id, name, protocol, base_url, api_key_enc, enabled, created_at, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(id) DO UPDATE SET
          protocol = excluded.protocol,
          base_url = excluded.base_url,
          api_key_enc = excluded.api_key_enc,
          enabled = excluded.enabled,
          updated_at = excluded.updated_at
        """,
        (provider_id, provider_id, protocol, base_url, secrets.encrypt(api_key), enabled, now, now),
    )
    await db.execute_write(
        """
        INSERT INTO model_routes (purpose, provider_id, model_id, params_json, updated_at)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(purpose) DO UPDATE SET
          provider_id = excluded.provider_id,
          model_id = excluded.model_id,
          params_json = excluded.params_json,
          updated_at = excluded.updated_at
        """,
        (purpose, provider_id, model_id, json.dumps(params or {}, ensure_ascii=False), now),
    )


async def _insert_memory(
    db: Database,
    *,
    character_id: str,
    content: str,
    importance: float = 0.8,
) -> int:
    ts = utc_now_iso()
    return await db.execute_write(
        """
        INSERT INTO memories (
          character_id, tier, atom_type, durability, imprint_level, diary_date,
          subject, polarity, content, evidence_excerpt, tokenized_content,
          topics_json, importance, salience, reinforcement_count, mention_policy,
          event_time, status, created_at, updated_at
        )
        VALUES (?, 'atom', 'factual', 'durable', 'normal', NULL,
                '', 'affirm', ?, NULL, ?, '[]', ?, ?, 0, 'direct',
                NULL, 'active', ?, ?)
        """,
        (character_id, content, tokenize_zh(content), importance, importance, ts, ts),
    )


# ---------------------------------------------------------------------------
# 1. Constants & _BoundedTTLCache unit invariants
# ---------------------------------------------------------------------------


def test_cache_constants_and_bounded_ttl_lru_invariants() -> None:
    assert EMBEDDING_QUERY_CACHE_TTL_S == 300.0
    assert EMBEDDING_QUERY_CACHE_MAX_SIZE == 128
    assert RERANK_CACHE_TTL_S == 120.0
    assert RERANK_CACHE_MAX_SIZE == 128

    clock = _FakeClock(100.0)
    cache = _BoundedTTLCache(max_size=2, ttl_s=10.0, clock=clock)

    cache.set("k1", "v1")
    cache.set("k2", "v2")
    assert len(cache) == 2

    # Reading k1 promotes k1 to MRU; inserting k3 must evict k2 (LRU)
    assert cache.get("k1") == "v1"
    cache.set("k3", "v3")
    assert cache.get("k2") is None
    assert cache.get("k1") == "v1"
    assert cache.get("k3") == "v3"

    # TTL expiration at exact boundary (clock >= expires_at)
    clock.advance(9.99)
    assert cache.get("k1") == "v1"
    clock.advance(0.01)
    assert cache.get("k1") is None
    assert cache.get("k3") is None

    cache.set("k4", "v4")
    cache.clear()
    assert len(cache) == 0
    assert cache.get("k4") is None


# ---------------------------------------------------------------------------
# 2. MemoryRetriever.embed_texts batching & chunking
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_retriever_embed_texts_batches_and_chunks_cleanly(tmp_path: Path) -> None:
    db, cfg, secrets, wire = await _setup_env(tmp_path)
    try:
        await _configure_route(db, secrets, purpose="embedding", model_id="bge-m3")

        observed_batches: list[list[str]] = []
        fail_on_call: int | None = None

        def _handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            inputs = list(body["input"])
            observed_batches.append(inputs)
            if fail_on_call is not None and len(observed_batches) == fail_on_call:
                return httpx.Response(503, text="overloaded")
            data = [
                {"index": idx, "embedding": [float(idx + 1), float(len(txt)), 0.0, 1.0]}
                for idx, txt in enumerate(inputs)
            ]
            return httpx.Response(200, json={"data": data})

        async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as http_client:
            emb_client = EmbeddingClient(
                db=db,
                settings=cfg,
                secrets=secrets,
                wire_inspector=wire,
                http_client=http_client,
            )
            retriever = MemoryRetriever(db=db, settings=cfg, embedding_client=emb_client)

            # Empty or blank-containing inputs return None with 0 HTTP calls
            assert await retriever.embed_texts([]) is None
            assert await retriever.embed_texts(["有效文本", "   "]) is None
            assert observed_batches == []

            # 4 texts within default batch_size=32 -> strictly 1 HTTP POST
            res_single = await retriever.embed_texts(
                ["海边书店", "橘子汽水", "天台晚风", "冰美式"],
                character_id="char_a",
            )
            assert res_single is not None
            mid, vecs = res_single
            assert mid == "bge-m3"
            assert len(vecs) == 4
            assert len(observed_batches) == 1
            assert observed_batches[0] == ["海边书店", "橘子汽水", "天台晚风", "冰美式"]

            # 5 texts with batch_size=2 -> chunks [2, 2, 1] across 3 HTTP POSTs
            observed_batches.clear()
            res_chunked = await retriever.embed_texts(
                ["t1", "t2", "t3", "t4", "t5"],
                character_id="char_a",
                batch_size=2,
            )
            assert res_chunked is not None
            assert res_chunked[0] == "bge-m3"
            assert len(res_chunked[1]) == 5
            assert observed_batches == [["t1", "t2"], ["t3", "t4"], ["t5"]]

            # Partial chunk failure -> returns None cleanly
            observed_batches.clear()
            fail_on_call = 2
            assert await retriever.embed_texts(["a", "b", "c"], batch_size=2) is None
            assert len(observed_batches) == 2
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 3. Query embedding cache across characters + defensive copy + TTL/LRU/route-switch
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_query_embedding_cache_shared_across_characters_and_copy_isolated(tmp_path: Path) -> None:
    db, cfg, secrets, wire = await _setup_env(tmp_path)
    try:
        await _configure_route(db, secrets, purpose="embedding", model_id="bge-m3")
        clock = _FakeClock(500.0)
        http_calls: list[dict[str, Any]] = []

        def _handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            http_calls.append(body)
            return httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.6, 0.8, 0.0, 0.0]}]})

        async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as http_client:
            emb_client = EmbeddingClient(
                db=db,
                settings=cfg,
                secrets=secrets,
                wire_inspector=wire,
                http_client=http_client,
                cache_clock=clock,
            )
            retriever = MemoryRetriever(db=db, settings=cfg, embedding_client=emb_client)

            # Seed one active memory + vector per character (distinct content, matching vector)
            mem_ids: dict[str, int] = {}
            for cid, note in (
                ("char_a", "林晚在灯塔栈桥捡到一枚贝壳"),
                ("char_b", "苏清在咖啡馆试了新的手冲滤杯"),
                ("char_c", "顾舟在码头记下了今晚的潮汐表"),
            ):
                mid = await _insert_memory(db, character_id=cid, content=note)
                mem_ids[cid] = mid
                await retriever.vector_store.persist_vector(db, cid, mid, "bge-m3", [0.6, 0.8, 0.0, 0.0])

            shared_query = "今晚海风好舒服，大家都在忙什么呀"
            r_a = await retriever.recall("char_a", shared_query)
            r_b = await retriever.recall("char_b", shared_query)
            r_c = await retriever.recall("char_c", shared_query)

            # Strictly 1 upstream /embeddings HTTP POST and 1 WireInspector trace across all 3 characters!
            assert len(http_calls) == 1
            traces = await wire.list_traces(purpose="embedding", limit=10)
            assert len(traces) == 1

            # Each character recalled strictly its own isolated memory via vector channel
            assert r_a.degraded_to_fts is False and mem_ids["char_a"] in r_a.recalled_ids
            assert r_b.degraded_to_fts is False and mem_ids["char_b"] in r_b.recalled_ids
            assert r_c.degraded_to_fts is False and mem_ids["char_c"] in r_c.recalled_ids
            assert "vector" in r_b.recalled[0]["channels"]
            assert "vector" in r_c.recalled[0]["channels"]

            # Defensive copy isolation: mutating returned vector MUST NOT corrupt cache!
            v1 = await emb_client.embed_text(shared_query, character_id="char_a", use_cache=True)
            assert v1 is not None
            original_copy = v1[1].copy()
            v1[1][0] = -999.0
            v2 = await emb_client.embed_text(shared_query, character_id="char_b", use_cache=True)
            assert v2 is not None
            assert np.allclose(v2[1], original_copy)
            assert len(http_calls) == 1

            # Backward compatibility: default use_cache=False hits upstream directly
            v_uncached = await emb_client.embed_text(shared_query, character_id="char_a")
            assert v_uncached is not None
            assert len(http_calls) == 2
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_query_embedding_cache_ttl_lru_error_non_caching_and_route_switch(tmp_path: Path) -> None:
    db, cfg, secrets, wire = await _setup_env(tmp_path)
    try:
        await _configure_route(
            db,
            secrets,
            purpose="embedding",
            provider_id="prov_1",
            base_url="https://emb1.example.test/v1",
            model_id="bge-v1",
            params={"dimensions": 4},
        )
        clock = _FakeClock(1000.0)
        call_urls: list[str] = []
        fail_next = False

        def _handler(request: httpx.Request) -> httpx.Response:
            call_urls.append(str(request.url))
            if fail_next:
                return httpx.Response(503, text="temporary outage")
            return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0, 0.0, 0.0, 0.0]}]})

        async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as http_client:
            emb_client = EmbeddingClient(
                db=db,
                settings=cfg,
                secrets=secrets,
                wire_inspector=wire,
                http_client=http_client,
                query_embed_cache_ttl_s=300.0,
                query_embed_cache_max_size=2,
                cache_clock=clock,
            )

            # 1) Error 503 is NEVER cached -> next call retries upstream and succeeds
            fail_next = True
            assert await emb_client.embed_text("故障不缓存", use_cache=True) is None
            assert len(call_urls) == 1
            fail_next = False
            ok = await emb_client.embed_text("故障不缓存", use_cache=True)
            assert ok is not None and ok[0] == "bge-v1"
            assert len(call_urls) == 2

            # 2) TTL: hit at +299.5s, miss at +300.0s
            clock.advance(299.5)
            assert await emb_client.embed_text("故障不缓存", use_cache=True) is not None
            assert len(call_urls) == 2
            clock.advance(0.5)
            assert await emb_client.embed_text("故障不缓存", use_cache=True) is not None
            assert len(call_urls) == 3

            # 3) LRU eviction (max_size=2): keep q1 hot, insert q2 & q3 -> q2 evicted, q1 retained
            emb_client.clear_caches()
            call_urls.clear()
            assert await emb_client.embed_text("q1", use_cache=True) is not None
            assert await emb_client.embed_text("q2", use_cache=True) is not None
            assert await emb_client.embed_text("q1", use_cache=True) is not None  # Hit -> promotes q1
            assert await emb_client.embed_text("q3", use_cache=True) is not None  # Evicts q2
            assert len(call_urls) == 3
            assert await emb_client.embed_text("q1", use_cache=True) is not None  # Still cached!
            assert len(call_urls) == 3
            assert await emb_client.embed_text("q2", use_cache=True) is not None  # Evicted -> miss!
            assert len(call_urls) == 4

            # 4) Route sensitivity: switching model_id, base_url, or params MUST miss automatically
            assert await emb_client.embed_text("route_key_q", use_cache=True) is not None
            calls_before = len(call_urls)

            # Model switch
            await _configure_route(
                db, secrets, purpose="embedding", provider_id="prov_1",
                base_url="https://emb1.example.test/v1", model_id="bge-v2", params={"dimensions": 4},
            )
            res_m2 = await emb_client.embed_text("route_key_q", use_cache=True)
            assert res_m2 is not None and res_m2[0] == "bge-v2"
            assert len(call_urls) == calls_before + 1

            # Base URL switch
            await _configure_route(
                db, secrets, purpose="embedding", provider_id="prov_1",
                base_url="https://emb2.example.test/v1", model_id="bge-v2", params={"dimensions": 4},
            )
            assert await emb_client.embed_text("route_key_q", use_cache=True) is not None
            assert len(call_urls) == calls_before + 2
            assert call_urls[-1].startswith("https://emb2.example.test/v1")

            # Route params switch
            await _configure_route(
                db, secrets, purpose="embedding", provider_id="prov_1",
                base_url="https://emb2.example.test/v1", model_id="bge-v2", params={"dimensions": 8},
            )
            assert await emb_client.embed_text("route_key_q", use_cache=True) is not None
            assert len(call_urls) == calls_before + 3

            # Disabling provider NEVER returns stale cache!
            await _configure_route(
                db, secrets, purpose="embedding", provider_id="prov_1",
                base_url="https://emb2.example.test/v1", model_id="bge-v2", params={"dimensions": 8},
                enabled=0,
            )
            assert await emb_client.embed_text("route_key_q", use_cache=True) is None
            assert len(call_urls) == calls_before + 3
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 4. Parallel singleflight coalescing + waiter & leader cancellation safety
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_query_embedding_parallel_singleflight_and_cancellation_safety(tmp_path: Path) -> None:
    db, cfg, secrets, wire = await _setup_env(tmp_path)
    try:
        await _configure_route(db, secrets, purpose="embedding", model_id="bge-m3")

        request_started = asyncio.Event()
        release_upstream = asyncio.Event()
        http_count = 0

        async def _slow_handler(request: httpx.Request) -> httpx.Response:
            nonlocal http_count
            http_count += 1
            request_started.set()
            await release_upstream.wait()
            return httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.0, 1.0, 0.0, 0.0]}]})

        async with httpx.AsyncClient(transport=httpx.MockTransport(_slow_handler)) as http_client:
            emb_client = EmbeddingClient(
                db=db,
                settings=cfg,
                secrets=secrets,
                wire_inspector=wire,
                http_client=http_client,
            )
            retriever = MemoryRetriever(db=db, settings=cfg, embedding_client=emb_client)

            mem_ids: dict[str, int] = {}
            for cid, text in (
                ("char_a", "林晚的专属星辰书签"),
                ("char_b", "苏清的专属雨夜歌单"),
                ("char_c", "顾舟的专属木船模型"),
            ):
                mid = await _insert_memory(db, character_id=cid, content=text)
                mem_ids[cid] = mid
                await retriever.vector_store.persist_vector(db, cid, mid, "bge-m3", [0.0, 1.0, 0.0, 0.0])

            # (a) 3 concurrent room recalls for same query -> strictly 1 upstream HTTP POST!
            q_room = "大家一起聊聊珍藏的小物件吧"
            tasks = [
                asyncio.create_task(retriever.recall("char_a", q_room)),
                asyncio.create_task(retriever.recall("char_b", q_room)),
                asyncio.create_task(retriever.recall("char_c", q_room)),
            ]
            await asyncio.wait_for(request_started.wait(), timeout=2.0)
            # Yield briefly so sibling tasks also attach as singleflight waiters
            await asyncio.sleep(0.02)
            release_upstream.set()
            r_a, r_b, r_c = await asyncio.gather(*tasks)

            assert http_count == 1
            assert mem_ids["char_a"] in r_a.recalled_ids
            assert mem_ids["char_b"] in r_b.recalled_ids
            assert mem_ids["char_c"] in r_c.recalled_ids
            assert emb_client._inflight_query_embeds == {}

            # (b) Waiter cancellation does NOT disrupt leader or sibling waiter
            http_count = 0
            request_started.clear()
            release_upstream.clear()
            q_waiter_cancel = "取消其中一个等待者测试"

            t_leader = asyncio.create_task(
                emb_client.embed_text(q_waiter_cancel, character_id="char_a", use_cache=True)
            )
            await asyncio.wait_for(request_started.wait(), timeout=2.0)
            t_waiter_cancel = asyncio.create_task(
                emb_client.embed_text(q_waiter_cancel, character_id="char_b", use_cache=True)
            )
            t_waiter_keep = asyncio.create_task(
                emb_client.embed_text(q_waiter_cancel, character_id="char_c", use_cache=True)
            )
            await asyncio.sleep(0.02)

            t_waiter_cancel.cancel()
            with pytest.raises(asyncio.CancelledError):
                await t_waiter_cancel

            release_upstream.set()
            res_leader, res_keep = await asyncio.gather(t_leader, t_waiter_keep)
            assert http_count == 1
            assert res_leader is not None and res_keep is not None
            assert np.allclose(res_leader[1], res_keep[1])
            assert res_leader[1] is not res_keep[1]
            assert emb_client._inflight_query_embeds == {}

            # (c) Leader cancellation cleanly wakes waiter via _FLIGHT_CANCELLED to run fresh attempt
            http_count = 0
            request_started.clear()
            release_upstream.clear()
            q_leader_cancel = "取消领航者后等待者自动接力"

            t_leader2 = asyncio.create_task(
                emb_client.embed_text(q_leader_cancel, character_id="char_a", use_cache=True)
            )
            await asyncio.wait_for(request_started.wait(), timeout=2.0)
            t_waiter2 = asyncio.create_task(
                emb_client.embed_text(q_leader_cancel, character_id="char_b", use_cache=True)
            )
            await asyncio.sleep(0.02)

            # Release upstream for the retry attempt, then cancel the original leader
            t_leader2.cancel()
            with pytest.raises(asyncio.CancelledError):
                await t_leader2
            release_upstream.set()

            res_waiter2 = await asyncio.wait_for(t_waiter2, timeout=2.0)
            assert res_waiter2 is not None and res_waiter2[0] == "bge-m3"
            assert http_count == 2
            assert emb_client._inflight_query_embeds == {}
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 5. Rerank short-TTL cache, scoping, error non-caching & singleflight
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_rerank_cache_scoping_ttl_errors_and_singleflight(tmp_path: Path) -> None:
    db, cfg, secrets, wire = await _setup_env(tmp_path)
    try:
        await _configure_route(db, secrets, purpose="rerank", model_id="bge-reranker")
        clock = _FakeClock(2000.0)
        rerank_calls: list[dict[str, Any]] = []
        fail_rerank = False
        slow_event: asyncio.Event | None = None
        started_event = asyncio.Event()

        async def _handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            rerank_calls.append(body)
            started_event.set()
            if slow_event is not None:
                await slow_event.wait()
            if fail_rerank:
                return httpx.Response(503, text="rerank unavailable")
            return httpx.Response(
                200,
                json={
                    "results": [
                        {"index": 0, "relevance_score": 0.91},
                        {"index": 1, "relevance_score": 0.37},
                    ]
                },
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as http_client:
            emb_client = EmbeddingClient(
                db=db,
                settings=cfg,
                secrets=secrets,
                wire_inspector=wire,
                http_client=http_client,
                rerank_cache_ttl_s=120.0,
                cache_clock=clock,
            )

            docs = ["海边咖啡馆的焦糖拿铁", "图书馆顶楼的旧画册"]

            # 1) Repeated (char_a, same query, same docs) -> strictly 1 upstream HTTP POST + 1 trace
            s1 = await emb_client.rerank("拿铁", docs, character_id="char_a", use_cache=True)
            assert s1 == {0: pytest.approx(0.91), 1: pytest.approx(0.37)}
            assert len(rerank_calls) == 1

            # Defensive copy isolation: mutating returned dict does NOT poison cache
            s1[0] = 0.0
            s1[99] = 1.0
            s2 = await emb_client.rerank("拿铁", docs, character_id="char_a", use_cache=True)
            assert s2 == {0: pytest.approx(0.91), 1: pytest.approx(0.37)}
            assert len(rerank_calls) == 1
            assert len(await wire.list_traces(purpose="rerank", limit=10)) == 1

            # 2) Cache MISS on different character_id (strictly character-scoped)
            s_char_b = await emb_client.rerank("拿铁", docs, character_id="char_b", use_cache=True)
            assert s_char_b is not None
            assert len(rerank_calls) == 2

            # 3) Cache MISS on different documents or order
            s_reordered = await emb_client.rerank(
                "拿铁", [docs[1], docs[0]], character_id="char_a", use_cache=True
            )
            assert s_reordered is not None
            assert len(rerank_calls) == 3

            # 4) TTL expiration (120s via injectable clock — zero sleep)
            clock.advance(119.5)
            assert await emb_client.rerank("拿铁", docs, character_id="char_a", use_cache=True) is not None
            assert len(rerank_calls) == 3
            clock.advance(0.5)
            assert await emb_client.rerank("拿铁", docs, character_id="char_a", use_cache=True) is not None
            assert len(rerank_calls) == 4

            # 5) Error 503 is NEVER cached -> next call succeeds
            fail_rerank = True
            assert await emb_client.rerank("故障重排", docs, character_id="char_a", use_cache=True) is None
            assert len(rerank_calls) == 5
            fail_rerank = False
            assert await emb_client.rerank("故障重排", docs, character_id="char_a", use_cache=True) is not None
            assert len(rerank_calls) == 6

            # 6) Parallel singleflight coalescing for rerank
            started_event.clear()
            slow_event = asyncio.Event()
            before_sf = len(rerank_calls)
            sf_tasks = [
                asyncio.create_task(
                    emb_client.rerank("并发重排", docs, character_id="char_a", use_cache=True)
                )
                for _ in range(3)
            ]
            await asyncio.wait_for(started_event.wait(), timeout=2.0)
            await asyncio.sleep(0.02)
            slow_event.set()
            sf_results = await asyncio.gather(*sf_tasks)
            slow_event = None

            assert len(rerank_calls) == before_sf + 1
            assert all(r == {0: pytest.approx(0.91), 1: pytest.approx(0.37)} for r in sf_results)
            assert sf_results[0] is not sf_results[1]
            assert emb_client._inflight_reranks == {}

            # 7) Default use_cache=False continues hitting upstream every time
            before_default = len(rerank_calls)
            assert await emb_client.rerank("并发重排", docs, character_id="char_a") is not None
            assert len(rerank_calls) == before_default + 1
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 6. Empty-vector skip + short-query FTS5 preservation + activation after persist
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_empty_vector_skip_preserves_fts5_and_activates_once_vector_persisted(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    db, cfg, secrets, wire = await _setup_env(tmp_path)
    try:
        await _configure_route(db, secrets, purpose="embedding", model_id="bge-m3")
        embed_calls = 0

        def _handler(request: httpx.Request) -> httpx.Response:
            nonlocal embed_calls
            embed_calls += 1
            return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0, 0.0, 0.0, 0.0]}]})

        async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as http_client:
            emb_client = EmbeddingClient(
                db=db,
                settings=cfg,
                secrets=secrets,
                wire_inspector=wire,
                http_client=http_client,
            )
            retriever = MemoryRetriever(db=db, settings=cfg, embedding_client=emb_client)

            m_book = await _insert_memory(
                db,
                character_id="char_a",
                content="上周在 海边书店 买了一本 蓝皮诗集",
                importance=0.85,
            )

            # Character has 0 persisted vectors -> 0 upstream /embeddings calls, FTS5 still works!
            with caplog.at_level(logging.DEBUG, logger="app.memory.retriever"):
                r_fts = await retriever.recall("char_a", "海边书店 蓝皮诗集")
            assert embed_calls == 0
            assert r_fts.degraded_to_fts is True
            assert m_book in r_fts.recalled_ids
            assert any("Skipping query embedding" in rec.message for rec in caplog.records)

            # Short query (<=8 chars) preserves FTS5 previous-turn expansion with 0 HTTP calls!
            r_short = await retriever.recall(
                "char_a",
                "那个呢？",
                prev_user_text="上次去 海边书店 买的 蓝皮诗集",
            )
            assert embed_calls == 0
            assert r_short.degraded_to_fts is True
            assert m_book in r_short.recalled_ids

            # Once a vector is persisted for char_a, subsequent recall invokes /embeddings normally!
            await retriever.vector_store.persist_vector(db, "char_a", m_book, "bge-m3", [1.0, 0.0, 0.0, 0.0])
            r_vec = await retriever.recall("char_a", "完全不重合的抽象语义查询")
            assert embed_calls == 1
            assert r_vec.degraded_to_fts is False
            assert m_book in r_vec.recalled_ids
            assert "vector" in r_vec.recalled[0]["channels"]
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 7. recall(use_cache=False) bypass, /api/memories/recall-test bypass & stub compat
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_recall_use_cache_false_bypasses_both_caches_and_stub_compat(tmp_path: Path) -> None:
    db, cfg, secrets, wire = await _setup_env(tmp_path)
    try:
        await _configure_route(db, secrets, purpose="embedding", model_id="bge-m3")
        await _configure_route(db, secrets, purpose="rerank", model_id="bge-reranker")

        embed_calls = 0
        rerank_calls = 0

        def _handler(request: httpx.Request) -> httpx.Response:
            nonlocal embed_calls, rerank_calls
            if request.url.path.endswith("/embeddings"):
                embed_calls += 1
                return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0, 0.0, 0.0, 0.0]}]})
            if request.url.path.endswith("/rerank"):
                rerank_calls += 1
                return httpx.Response(
                    200,
                    json={
                        "results": [
                            {"index": 0, "relevance_score": 0.90},
                            {"index": 1, "relevance_score": 0.70},
                        ]
                    },
                )
            raise AssertionError(f"Unexpected request: {request.url}")

        async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as http_client:
            emb_client = EmbeddingClient(
                db=db,
                settings=cfg,
                secrets=secrets,
                wire_inspector=wire,
                http_client=http_client,
            )
            retriever = MemoryRetriever(db=db, settings=cfg, embedding_client=emb_client)

            m1 = await _insert_memory(db, character_id="char_a", content="天台的 橘子汽水 很好喝")
            m2 = await _insert_memory(db, character_id="char_a", content="天台的 晚风 吹得很舒服")
            await retriever.vector_store.persist_vector(db, "char_a", m1, "bge-m3", [1.0, 0.0, 0.0, 0.0])
            await retriever.vector_store.persist_vector(db, "char_a", m2, "bge-m3", [0.95, 0.05, 0.0, 0.0])

            # 1st recall (use_cache=True default): warms both caches (1 embed + 1 rerank)
            r1 = await retriever.recall("char_a", "天台")
            assert r1.degraded_to_fts is False
            assert embed_calls == 1 and rerank_calls == 1

            # 2nd recall (use_cache=True default): hits BOTH caches (0 extra HTTP calls)
            r2 = await retriever.recall("char_a", "天台")
            assert r2.recalled_ids == r1.recalled_ids
            assert embed_calls == 1 and rerank_calls == 1

            # 3rd recall (use_cache=False): bypasses BOTH caches cleanly (+1 embed, +1 rerank)
            r3 = await retriever.recall("char_a", "天台", use_cache=False)
            assert r3.degraded_to_fts is False
            assert embed_calls == 2 and rerank_calls == 2

        # Custom stub EmbeddingClient without `use_cache` parameter stays 100% compatible
        class _LegacyStubEmbeddingClient:
            def __init__(self) -> None:
                self.embed_calls = 0
                self.rerank_calls = 0

            async def embed_text(
                self, text: str, *, character_id: str | None = None
            ) -> tuple[str, np.ndarray] | None:
                self.embed_calls += 1
                return "bge-m3", np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

            async def rerank(
                self,
                query: str,
                documents: list[str],
                *,
                character_id: str | None = None,
                top_n: int | None = None,
            ) -> dict[int, float] | None:
                self.rerank_calls += 1
                return {0: 0.9, 1: 0.5}

        legacy_stub = _LegacyStubEmbeddingClient()
        retriever_stub = MemoryRetriever(db=db, settings=cfg, embedding_client=legacy_stub)  # type: ignore[arg-type]
        r_stub = await retriever_stub.recall("char_a", "天台")
        assert r_stub.degraded_to_fts is False
        assert legacy_stub.embed_calls == 1
        assert legacy_stub.rerank_calls == 1
    finally:
        await db.close()


def test_recall_test_api_endpoint_bypasses_cache_for_live_diagnostics(tmp_path: Path) -> None:
    cfg = Settings(
        data_dir=tmp_path / "api_data",
        admin_password="RecallTestPass!2026",
        system_timezone="Asia/Shanghai",
    )
    cfg.ensure_data_dirs()

    embed_calls = 0
    rerank_calls = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal embed_calls, rerank_calls
        if request.url.path.endswith("/embeddings"):
            embed_calls += 1
            return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0, 0.0, 0.0, 0.0]}]})
        if request.url.path.endswith("/rerank"):
            rerank_calls += 1
            return httpx.Response(
                200,
                json={"results": [{"index": 0, "relevance_score": 0.9}, {"index": 1, "relevance_score": 0.6}]},
            )
        raise AssertionError(f"Unexpected request: {request.url}")

    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def _lifespan(app: FastAPI):
        db = Database(cfg.db_path)
        await db.connect()
        await run_migrations(db)
        secrets = SecretManager(cfg.secret_path)
        auth_service = AuthService(db=db, settings=cfg)
        await auth_service.ensure_password_initialized()
        now = utc_now_iso()
        await db.execute_write(
            "INSERT INTO characters (id, name, persona_text, created_at, updated_at) VALUES ('char_a', '林晚', '你是林晚。', ?, ?)",
            (now, now),
        )
        await db.execute_write(
            "INSERT INTO character_states (character_id, mood_updated_at, updated_at) VALUES ('char_a', ?, ?)",
            (now, now),
        )
        await _configure_route(db, secrets, purpose="embedding", model_id="bge-m3")
        await _configure_route(db, secrets, purpose="rerank", model_id="bge-reranker")

        http_client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
        emb_client = EmbeddingClient(
            db=db,
            settings=cfg,
            secrets=secrets,
            http_client=http_client,
            owns_http_client=True,
        )
        retriever = MemoryRetriever(db=db, settings=cfg, embedding_client=emb_client)
        m1 = await _insert_memory(db, character_id="char_a", content="海边 咖啡馆 冰美式")
        m2 = await _insert_memory(db, character_id="char_a", content="海边 咖啡馆 焦糖吐司")
        await retriever.vector_store.persist_vector(db, "char_a", m1, "bge-m3", [1.0, 0.0, 0.0, 0.0])
        await retriever.vector_store.persist_vector(db, "char_a", m2, "bge-m3", [0.9, 0.1, 0.0, 0.0])

        # Warm the cache before hitting /api/memories/recall-test
        await retriever.recall("char_a", "海边 咖啡馆")
        assert embed_calls == 1 and rerank_calls == 1

        app.state.container = AppContainer(
            settings=cfg,
            db=db,
            secrets=secrets,
            auth_service=auth_service,
            memory_retriever=retriever,
        )
        try:
            yield
        finally:
            await retriever.aclose()
            await db.close()

    app = FastAPI(lifespan=_lifespan)
    app.include_router(auth_api.router)
    app.include_router(memory_api.router)

    with TestClient(app) as client:
        login = client.post("/api/auth/login", json={"password": "RecallTestPass!2026"})
        assert login.status_code == 200
        resp = client.post(
            "/api/memories/recall-test",
            json={"character_id": "char_a", "query": "海边 咖啡馆"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["degraded_to_fts"] is False
        assert len(data["recalled_ids"]) == 2
        # Cache was warm (1/1), so recall-test MUST have probed live upstream (+1/+1 -> 2/2)!
        assert embed_calls == 2
        assert rerank_calls == 2
