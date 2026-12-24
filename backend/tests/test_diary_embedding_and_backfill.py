"""Tests for daily diary automatic embedding, app wiring, and incremental missing-embedding backfill.

Covers:
1. `BackstageService.generate_daily_diary` persists `memory_embeddings` and updates `VectorStore`
   immediately (both cold and pre-loaded buckets), enabling pure-vector semantic recall of diaries,
   enforcing local 10s embedding timeout (never 120s), and staying strictly idempotent on repeat calls.
2. Graceful degradation when `memory_retriever` is None, embedding route is unconfigured, upstream
   returns HTTP 503, or embedding call times out / raises: diary still commits & broadcasts cleanly
   with clear INFO/WARNING logs and zero rollback.
3. `create_app()` / `AppContainer` (`runtime.py` & `main.py`) lifespan wiring injects the shared
   `MemoryRetriever` (with its dedicated 10s embedding HTTP pool) into `BackstageService`.
4. `backfill_missing_embeddings` (standalone and `MemoryRetriever.backfill_missing_embeddings`):
   - Backfills ONLY `status='active'` memories missing `memory_embeddings` (explicitly including
     `tier='diary'`), never overwriting existing vectors and never touching archived/superseded rows.
   - Refreshes in-memory `VectorStore` so semantic recall finds newly backfilled diaries immediately.
   - Supports character-scoped backfill, skips blank content safely with WARNING, preserves
     concurrently inserted vectors (`ON CONFLICT DO NOTHING`), and isolates per-batch failures/timeouts
     so remaining batches still succeed and reruns are cleanly idempotent.

External boundaries stubbed (explicitly marked [STUB]):
- LLM & Embedding HTTP transports (`respx` / `httpx.MockTransport` or in-process async stub).
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import numpy as np
import pytest
import respx
from fastapi.testclient import TestClient

from app.config import Settings
from app.db.crypto import SecretManager
from app.db.database import Database, utc_now_iso
from app.db.migrations import run_migrations
from app.llm.client import LLMClient
from app.llm.wire_inspector import WireInspector
from app.main import create_app
from app.memory.classifier import tokenize_zh
from app.memory.retriever import (
    EmbeddingClient,
    MemoryRetriever,
    VectorStore,
    backfill_missing_embeddings,
    decode_vector,
    encode_vector,
)
from app.world import backstage_service as backstage_mod
from app.world.backstage_service import BackstageService
from app.world.state_service import StateService

TZ = ZoneInfo("Asia/Shanghai")


def _sse_openai_text(text: str) -> bytes:
    chunks = [
        "data: "
        + json.dumps({"choices": [{"delta": {"content": text}, "finish_reason": None}]}, ensure_ascii=False)
        + "\n\n",
        "data: "
        + json.dumps(
            {
                "choices": [{"delta": {}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 40, "total_tokens": 90},
            },
            ensure_ascii=False,
        )
        + "\n\n",
        "data: [DONE]\n\n",
    ]
    return "".join(chunks).encode("utf-8")


class RecordingWSHub:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    async def broadcast(self, event_type: str, payload: dict[str, Any]) -> None:
        self.events.append((event_type, payload))


async def _setup_env(
    tmp_path: Path,
    *,
    configure_embedding: bool = True,
    emb_model_id: str = "test-embed-v1",
) -> tuple[Settings, Database, SecretManager, WireInspector, LLMClient, StateService, RecordingWSHub]:
    settings = Settings(data_dir=tmp_path / "data", admin_password="DiaryEmbedTestPassword!1")
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    await run_migrations(db)
    secrets = SecretManager(settings.secret_path)
    wire = WireInspector(db=db, settings=settings)
    llm_client = LLMClient(db=db, secrets=secrets, wire_inspector=wire, settings=settings)
    state_service = StateService(db=db, settings=settings)
    ws_hub = RecordingWSHub()

    now_iso = utc_now_iso()
    async with db.write_transaction() as conn:
        await conn.execute(
            """
            INSERT INTO providers (id, name, protocol, base_url, api_key_enc, models_json, enabled, created_at, updated_at)
            VALUES ('prov_util', 'Cheap Util', 'openai_chat', 'http://cheap-util.test/v1', ?, '["cheap-flash"]', 1, ?, ?)
            """,
            (secrets.encrypt("sk-util-test"), now_iso, now_iso),
        )
        await conn.execute(
            "UPDATE model_routes SET provider_id = 'prov_util', model_id = 'cheap-flash', updated_at = ? WHERE purpose = 'utility_default'",
            (now_iso,),
        )
        if configure_embedding:
            await conn.execute(
                """
                INSERT INTO providers (id, name, protocol, base_url, api_key_enc, models_json, enabled, created_at, updated_at)
                VALUES ('prov_emb', 'Test Embed', 'openai_embeddings', 'http://emb.test/v1', ?, ?, 1, ?, ?)
                """,
                (secrets.encrypt("sk-emb-test"), json.dumps([emb_model_id]), now_iso, now_iso),
            )
            await conn.execute(
                "UPDATE model_routes SET provider_id = 'prov_emb', model_id = ?, params_json = '{}', updated_at = ? WHERE purpose = 'embedding'",
                (emb_model_id, now_iso),
            )

        for idx, (cid, name, bio) in enumerate(
            (
                ("char_a", "林晚", "温和爱喝茶的室友"),
                ("char_b", "苏晴", "活泼爱画画的室友"),
            )
        ):
            await conn.execute(
                """
                INSERT INTO characters (id, name, short_bio, persona_text, default_routine_json, sort_order, enabled, created_at, updated_at)
                VALUES (?, ?, ?, ?, '{"wake_hour":7,"sleep_hour":23}', ?, 1, ?, ?)
                """,
                (cid, name, bio, f"{name}人设", idx, now_iso, now_iso),
            )
            await conn.execute(
                """
                INSERT INTO character_states (character_id, room_id, activity_text, sleep_state, energy, mood_joy, mood_updated_at, updated_at)
                VALUES (?, 'home_living', '在客厅休息', 'awake', 75, 7.0, ?, ?)
                """,
                (cid, now_iso, now_iso),
            )

    return settings, db, secrets, wire, llm_client, state_service, ws_hub


async def _insert_memory(
    db: Database,
    *,
    character_id: str,
    content: str,
    tier: str = "atom",
    status: str = "active",
    diary_date: str | None = None,
    evidence_excerpt: str | None = None,
) -> int:
    now_iso = utc_now_iso()
    tokenized = tokenize_zh(f"{content} {evidence_excerpt or ''}".strip())
    return await db.execute_write(
        """
        INSERT INTO memories (
          character_id, tier, atom_type, durability, imprint_level,
          diary_date, subject, polarity, content, evidence_excerpt,
          tokenized_content, topics_json, importance, salience,
          reinforcement_count, mention_policy, status, created_at, updated_at
        )
        VALUES (?, ?, 'episodic', 'normal', 'normal',
                ?, '', 'affirm', ?, ?,
                ?, '[]', 0.6, 0.6,
                0, 'direct', ?, ?, ?)
        """,
        (
            character_id,
            tier,
            diary_date,
            content,
            evidence_excerpt,
            tokenized,
            status,
            now_iso,
            now_iso,
        ),
    )


# ---------------------------------------------------------------------------
# 1. generate_daily_diary writes memory_embeddings & refreshes VectorStore
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_generate_daily_diary_persists_embedding_updates_vector_store_and_recalls(
    tmp_path: Path,
) -> None:
    settings, db, secrets, wire, llm_client, state_service, ws_hub = await _setup_env(
        tmp_path, configure_embedding=True, emb_model_id="test-embed-4d"
    )
    try:
        # Seed an existing memory and pre-load VectorStore to verify incremental update preserves
        # pre-existing vectors AND keeps _char_db_sig in sync.
        existing_mem_id = await _insert_memory(
            db,
            character_id="char_a",
            content="旧记忆：窗台上的迷迭香长得很茂盛",
            tier="atom",
        )

        # Capture httpx timeout on embedding HTTP requests to prove 10s local timeout (never 120s).
        captured_emb_timeouts: list[dict[str, Any]] = []
        diary_vec = [0.0, 1.0, 0.0, 0.0]
        existing_vec = [1.0, 0.0, 0.0, 0.0]

        def _emb_handler(request: httpx.Request) -> httpx.Response:
            timeout_ext = request.extensions.get("timeout")
            if isinstance(timeout_ext, dict):
                captured_emb_timeouts.append(dict(timeout_ext))
            return httpx.Response(200, json={"data": [{"index": 0, "embedding": diary_vec}]})

        emb_http = httpx.AsyncClient(transport=httpx.MockTransport(_emb_handler))
        emb_client = EmbeddingClient(
            db=db,
            settings=settings,
            secrets=secrets,
            wire_inspector=wire,
            http_client=emb_http,
            owns_http_client=True,
        )
        retriever = MemoryRetriever(
            db=db,
            settings=settings,
            llm_client=llm_client,
            embedding_client=emb_client,
        )
        await retriever.vector_store.persist_vector(
            db, "char_a", existing_mem_id, "test-embed-4d", existing_vec
        )
        assert await retriever.ensure_vectors_loaded("char_a") == 1

        svc = BackstageService(
            db=db,
            settings=settings,
            llm_client=llm_client,
            state_service=state_service,
            ws_hub=ws_hub,
            memory_retriever=retriever,
        )
        now_dt = datetime(2026, 12, 5, 22, 30, tzinfo=TZ)
        today = "2026-12-05"
        diary_body = "今晚窗外落了细雨，在客厅泡了一壶热桂花乌龙，听着雨滴敲窗檐觉得格外安心。"

        with respx.mock(assert_all_called=True) as mock_llm:
            llm_route = mock_llm.post("http://cheap-util.test/v1/chat/completions").mock(
                return_value=httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=_sse_openai_text(diary_body),
                )
            )
            first = await svc.generate_daily_diary("char_a", local_date=today, now=now_dt)
            # Idempotent second call must NOT trigger LLM or embedding again!
            second = await svc.generate_daily_diary("char_a", local_date=today, now=now_dt)
            assert llm_route.call_count == 1

        assert first["created"] is True
        assert first["embedding_synced"] is True
        assert second["created"] is False
        assert second["already_exists"] is True
        assert second["memory_id"] == first["memory_id"]
        diary_id = int(first["memory_id"])

        # Strictly 1 embedding request with local 10s read/write timeout (never 120s)
        assert len(captured_emb_timeouts) == 1
        assert captured_emb_timeouts[0]["read"] == pytest.approx(10.0)
        assert captured_emb_timeouts[0]["connect"] == pytest.approx(5.0)
        assert captured_emb_timeouts[0]["pool"] == pytest.approx(3.0)

        # Persisted cleanly in SQLite memory_embeddings
        emb_row = await db.fetchone(
            "SELECT memory_id, character_id, model_id, dim, vector_blob FROM memory_embeddings WHERE memory_id = ?",
            (diary_id,),
        )
        assert emb_row is not None
        assert emb_row["character_id"] == "char_a"
        assert emb_row["model_id"] == "test-embed-4d"
        assert int(emb_row["dim"]) == 4
        decoded = decode_vector(emb_row["vector_blob"], int(emb_row["dim"]))
        assert decoded is not None
        assert float(np.dot(decoded, np.asarray(diary_vec, dtype=np.float32))) >= 0.999

        # In-memory VectorStore immediately contains BOTH existing memory and new diary
        assert retriever.vector_store.count(character_id="char_a") == 2
        hits = retriever.vector_store.search("char_a", "test-embed-4d", diary_vec, top_k=5)
        assert hits[0][0] == diary_id
        assert hits[0][1] >= 0.999

        # Pure semantic recall (zero FTS keyword overlap!) retrieves the newly created diary via vector channel
        recall_res = await retriever.recall("char_a", "抽象语义检索词完全不重合", use_cache=False)
        assert recall_res.degraded_to_fts is False
        assert diary_id in recall_res.recalled_ids
        diary_recalled = next(item for item in recall_res.recalled if item["id"] == diary_id)
        assert diary_recalled["tier"] == "diary"
        assert "vector" in diary_recalled["channels"]

        await retriever.aclose()
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 2. Graceful degradation when embedding unconfigured / timeout / error
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_mode", ["no_retriever", "unconfigured_route", "http_503", "timeout", "raise"])
async def test_generate_daily_diary_degrades_cleanly_on_embedding_unavailable_timeout_or_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    failure_mode: str,
) -> None:
    configure_emb = failure_mode == "http_503"
    settings, db, secrets, wire, llm_client, state_service, ws_hub = await _setup_env(
        tmp_path, configure_embedding=configure_emb
    )
    retriever_to_close: MemoryRetriever | None = None
    try:
        memory_retriever: Any = None
        if failure_mode == "no_retriever":
            memory_retriever = None
        elif failure_mode == "unconfigured_route":
            emb_client = EmbeddingClient(db=db, settings=settings, secrets=secrets, wire_inspector=wire)
            retriever_to_close = MemoryRetriever(
                db=db, settings=settings, llm_client=llm_client, embedding_client=emb_client
            )
            memory_retriever = retriever_to_close
        elif failure_mode == "http_503":
            emb_http = httpx.AsyncClient(
                transport=httpx.MockTransport(
                    lambda _req: httpx.Response(503, text="upstream unavailable")
                )
            )
            emb_client = EmbeddingClient(
                db=db,
                settings=settings,
                secrets=secrets,
                wire_inspector=wire,
                http_client=emb_http,
                owns_http_client=True,
            )
            retriever_to_close = MemoryRetriever(
                db=db, settings=settings, llm_client=llm_client, embedding_client=emb_client
            )
            memory_retriever = retriever_to_close
        elif failure_mode == "timeout":
            monkeypatch.setattr(backstage_mod, "DIARY_EMBEDDING_TIMEOUT_SECONDS", 0.05)

            class _SlowStubRetriever:
                """[STUB: Hanging embedding client] Sleeps past local timeout."""

                async def embed_text(
                    self, text: str, *, character_id: str | None = None, timeout_s: float = 10.0
                ) -> tuple[str, np.ndarray] | None:
                    await asyncio.sleep(5.0)
                    return "never-reached", np.asarray([1.0, 0.0], dtype=np.float32)

            memory_retriever = _SlowStubRetriever()
        elif failure_mode == "raise":
            class _FailingStubRetriever:
                """[STUB: Failing embedding client] Raises unexpected runtime error."""

                async def embed_text(
                    self, text: str, *, character_id: str | None = None, timeout_s: float = 10.0
                ) -> tuple[str, np.ndarray] | None:
                    raise RuntimeError("simulated embedding crash")

            memory_retriever = _FailingStubRetriever()

        svc = BackstageService(
            db=db,
            settings=settings,
            llm_client=llm_client,
            state_service=state_service,
            ws_hub=ws_hub,
            memory_retriever=memory_retriever,
        )
        now_dt = datetime(2026, 12, 6, 22, 40, tzinfo=TZ)
        today = "2026-12-06"
        diary_body = "今晚整理了书架上的画册，窗外风很轻，早点睡个好觉。"

        with caplog.at_level(logging.INFO, logger="app.world.backstage_service"):
            with respx.mock(assert_all_called=True) as mock_llm:
                mock_llm.post("http://cheap-util.test/v1/chat/completions").mock(
                    return_value=httpx.Response(
                        200,
                        headers={"content-type": "text/event-stream"},
                        content=_sse_openai_text(diary_body),
                    )
                )
                res = await svc.generate_daily_diary("char_a", local_date=today, now=now_dt)

        # Diary MUST still succeed, persist, and broadcast even when embedding degrades!
        assert res["created"] is True
        assert res["already_exists"] is False
        assert res["embedding_synced"] is False
        assert int(res["memory_id"]) > 0

        diary_row = await db.fetchone(
            "SELECT id, tier, content, status FROM memories WHERE id = ?",
            (res["memory_id"],),
        )
        assert diary_row is not None
        assert diary_row["tier"] == "diary"
        assert diary_row["status"] == "active"
        assert diary_row["content"] == diary_body

        emb_row = await db.fetchone(
            "SELECT * FROM memory_embeddings WHERE memory_id = ?",
            (res["memory_id"],),
        )
        assert emb_row is None
        assert any(ev == "diary.created" and p["memory_id"] == res["memory_id"] for ev, p in ws_hub.events)

        # Clear degradation log recorded
        messages = [rec.getMessage() for rec in caplog.records]
        if failure_mode == "no_retriever":
            assert any("memory_retriever not configured" in m for m in messages)
        elif failure_mode in ("unconfigured_route", "http_503"):
            assert any("Daily diary embedding unavailable" in m for m in messages)
        elif failure_mode == "timeout":
            assert any("timed out" in m for m in messages)
            assert any(rec.levelno >= logging.WARNING for rec in caplog.records)
        elif failure_mode == "raise":
            assert any("Daily diary embedding failed" in m and "simulated embedding crash" in m for m in messages)
            assert any(rec.levelno >= logging.WARNING for rec in caplog.records)
    finally:
        if retriever_to_close is not None:
            await retriever_to_close.aclose()
        await db.close()


# ---------------------------------------------------------------------------
# 3. Real create_app() / AppContainer lifespan wiring verification
# ---------------------------------------------------------------------------


def test_create_app_wires_memory_retriever_into_backstage_service(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RP_TOWN_DISABLE_SCHEDULER", "1")
    app_settings = Settings(data_dir=tmp_path / "app_wiring", admin_password="WiringPass!2026")
    app = create_app(app_settings)

    with TestClient(app) as client:
        assert client.get("/api/health").status_code == 200
        container = app.state.container
        assert container.backstage_service is not None
        assert container.memory_retriever is not None
        assert container.backstage_service.memory_retriever is container.memory_retriever
        assert container.background_life.backstage_service is container.backstage_service
        # Verify dedicated embedding HTTP pool is wired (isolated from 120s shared_http_client)
        emb_pool = container.backstage_service.memory_retriever.embedding_client._http_client
        assert emb_pool is not None
        assert emb_pool is not app.state.shared_http_client


# ---------------------------------------------------------------------------
# 4. Incremental missing-embedding backfill (including diaries, no overwrite)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_backfill_missing_embeddings_only_fills_missing_active_including_diaries(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    settings, db, _secrets, _wire, llm_client, _state_service, _ws_hub = await _setup_env(
        tmp_path, configure_embedding=False
    )
    try:
        # Existing active records WITH vectors -> MUST NOT be overwritten or re-embedded!
        m_existing_atom = await _insert_memory(
            db, character_id="char_a", content="已有向量的普通记忆", tier="atom"
        )
        m_existing_diary = await _insert_memory(
            db,
            character_id="char_a",
            content="已有向量的昨日日记",
            tier="diary",
            diary_date="2026-12-01",
        )
        sentinel_ts = "2026-01-01T00:00:00.000000Z"
        sentinel_blob_a, sentinel_dim_a = encode_vector([1.0, 0.0, 0.0, 0.0])
        sentinel_blob_d, sentinel_dim_d = encode_vector([0.0, 1.0, 0.0, 0.0])
        await db.execute_write(
            """
            INSERT INTO memory_embeddings (memory_id, character_id, model_id, dim, vector_blob, updated_at)
            VALUES (?, 'char_a', 'legacy-sentinel-model', ?, ?, ?)
            """,
            (m_existing_atom, sentinel_dim_a, sentinel_blob_a, sentinel_ts),
        )
        await db.execute_write(
            """
            INSERT INTO memory_embeddings (memory_id, character_id, model_id, dim, vector_blob, updated_at)
            VALUES (?, 'char_a', 'legacy-sentinel-model', ?, ?, ?)
            """,
            (m_existing_diary, sentinel_dim_d, sentinel_blob_d, sentinel_ts),
        )

        # Missing active records (including diaries for char_a and char_b) -> MUST be backfilled!
        m_miss_diary_a = await _insert_memory(
            db,
            character_id="char_a",
            content="缺向量的十二月二日日记：傍晚一起在阳台看了粉色晚霞",
            tier="diary",
            diary_date="2026-12-02",
        )
        m_miss_atom_a = await _insert_memory(
            db,
            character_id="char_a",
            content="缺向量的偏好记忆：喜欢热可可加肉桂粉",
            tier="atom",
        )
        m_miss_diary_b = await _insert_memory(
            db,
            character_id="char_b",
            content="缺向量的苏晴日记：下午在画室调好了海蓝色水彩",
            tier="diary",
            diary_date="2026-12-02",
        )
        # Blank active memory -> skipped cleanly with WARNING, must NOT poison sibling batch!
        m_blank_a = await _insert_memory(
            db,
            character_id="char_a",
            content="   ",
            tier="atom",
        )
        # Non-active records missing vectors -> MUST NOT be backfilled!
        m_archived_a = await _insert_memory(
            db, character_id="char_a", content="已归档碎片", tier="atom", status="archived"
        )
        m_superseded_a = await _insert_memory(
            db, character_id="char_a", content="已被取代记忆", tier="atom", status="superseded"
        )

        class _SpyEmbeddingClient:
            """[STUB: Embedding HTTP] Records every batch text and returns orthogonal unit vectors."""

            def __init__(self) -> None:
                self.batch_calls: list[dict[str, Any]] = []

            async def embed_texts(
                self,
                texts: list[str],
                *,
                character_id: str | None = None,
                timeout_s: float = 10.0,
            ) -> tuple[str, list[np.ndarray]]:
                self.batch_calls.append(
                    {"texts": list(texts), "character_id": character_id, "timeout_s": timeout_s}
                )
                vecs: list[np.ndarray] = []
                for t in texts:
                    if "粉色晚霞" in t:
                        vecs.append(np.asarray([0.0, 0.0, 1.0, 0.0], dtype=np.float32))
                    elif "热可可" in t:
                        vecs.append(np.asarray([0.0, 0.0, 0.0, 1.0], dtype=np.float32))
                    else:
                        vecs.append(np.asarray([0.5, 0.5, 0.5, 0.5], dtype=np.float32))
                return "bge-backfill-4d", vecs

            async def embed_text(
                self,
                text: str,
                *,
                character_id: str | None = None,
                timeout_s: float = 10.0,
                use_cache: bool = False,
            ) -> tuple[str, np.ndarray]:
                return "bge-backfill-4d", np.asarray([0.0, 0.0, 1.0, 0.0], dtype=np.float32)

            async def rerank(self, *args: Any, **kwargs: Any) -> None:
                return None

        spy_emb = _SpyEmbeddingClient()
        retriever = MemoryRetriever(
            db=db,
            settings=settings,
            llm_client=llm_client,
            embedding_client=spy_emb,  # type: ignore[arg-type]
        )

        # (1) Scoped backfill for char_a only -> char_b remains untouched
        with caplog.at_level(logging.WARNING, logger="app.memory.retriever"):
            res_a = await retriever.backfill_missing_embeddings(character_id="char_a", batch_size=16)

        assert res_a["ok"] is True
        assert res_a["scanned_missing"] == 3  # diary_a + atom_a + blank_a
        assert res_a["backfilled"] == 2
        assert res_a["diary_backfilled"] == 1
        assert res_a["skipped_empty"] == 1
        assert res_a["failed"] == 0
        assert res_a["touched_characters"] == ["char_a"]
        assert any("skipped blank memory" in r.getMessage() for r in caplog.records)

        # Verify ONLY missing non-blank active texts for char_a were sent to embed_texts
        assert len(spy_emb.batch_calls) == 1
        assert spy_emb.batch_calls[0]["character_id"] == "char_a"
        assert spy_emb.batch_calls[0]["timeout_s"] == pytest.approx(10.0)
        assert len(spy_emb.batch_calls[0]["texts"]) == 2
        assert any("粉色晚霞" in t for t in spy_emb.batch_calls[0]["texts"])
        assert any("热可可" in t for t in spy_emb.batch_calls[0]["texts"])

        # Existing vectors MUST be untouched byte-for-byte!
        for mid, exp_blob in ((m_existing_atom, sentinel_blob_a), (m_existing_diary, sentinel_blob_d)):
            row = await db.fetchone("SELECT * FROM memory_embeddings WHERE memory_id = ?", (mid,))
            assert row is not None
            assert row["model_id"] == "legacy-sentinel-model"
            assert row["updated_at"] == sentinel_ts
            assert row["vector_blob"] == exp_blob

        # Non-active and blank rows MUST NOT have embeddings
        for mid in (m_blank_a, m_archived_a, m_superseded_a, m_miss_diary_b):
            row = await db.fetchone("SELECT * FROM memory_embeddings WHERE memory_id = ?", (mid,))
            assert row is None

        # Newly backfilled char_a diary is immediately in VectorStore and recallable via vector channel!
        recall_a = await retriever.recall("char_a", "完全不重合的语义查询", use_cache=False)
        assert m_miss_diary_a in recall_a.recalled_ids
        hit_a = next(item for item in recall_a.recalled if item["id"] == m_miss_diary_a)
        assert hit_a["tier"] == "diary"
        assert "vector" in hit_a["channels"]

        # (2) Global standalone backfill_missing_embeddings(db, spy_emb, vector_store=...) fills remaining char_b diary!
        res_all = await backfill_missing_embeddings(
            db,
            spy_emb,
            vector_store=retriever.vector_store,
            batch_size=16,
        )
        assert res_all["ok"] is True
        assert res_all["backfilled"] == 1
        assert res_all["diary_backfilled"] == 1
        assert res_all["touched_characters"] == ["char_b"]
        row_b = await db.fetchone("SELECT * FROM memory_embeddings WHERE memory_id = ?", (m_miss_diary_b,))
        assert row_b is not None
        assert row_b["character_id"] == "char_b"
        assert retriever.vector_store.count(character_id="char_b") == 1
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_backfill_missing_embeddings_isolates_batch_failures_and_preserves_concurrent_writes(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    settings, db, _secrets, _wire, _llm_client, _state_service, _ws_hub = await _setup_env(
        tmp_path, configure_embedding=False
    )
    try:
        mids: list[int] = []
        for idx in range(5):
            mid = await _insert_memory(
                db,
                character_id="char_a",
                content=f"缺失向量日记第 {idx + 1} 篇：今天散步经过海边灯塔",
                tier="diary",
                diary_date=f"2026-12-0{idx + 1}",
            )
            mids.append(mid)

        # Batch 1 (2 items): succeeds (and simulates concurrent insert on mids[0] before write!)
        # Batch 2 (2 items): fails by raising RuntimeError -> MUST NOT stop Batch 3!
        # Batch 3 (1 item): succeeds!
        concurrent_blob, concurrent_dim = encode_vector([0.0, 0.0, 0.0, 1.0])
        concurrent_ts = "2026-12-10T12:00:00.000000Z"

        class _FlakyBatchEmbeddingClient:
            """[STUB: Flaky batch embedding client] Fails on batch #2 only."""

            def __init__(self) -> None:
                self.call_num = 0
                self.fail_on_second = True

            async def embed_texts(
                self,
                texts: list[str],
                *,
                character_id: str | None = None,
                timeout_s: float = 10.0,
            ) -> tuple[str, list[np.ndarray]]:
                self.call_num += 1
                if self.call_num == 1 and self.fail_on_second:
                    # Simulate a concurrent writer inserting a vector for mids[0] mid-flight
                    await db.execute_write(
                        """
                        INSERT INTO memory_embeddings
                          (memory_id, character_id, model_id, dim, vector_blob, updated_at)
                        VALUES (?, 'char_a', 'concurrent-writer', ?, ?, ?)
                        """,
                        (mids[0], concurrent_dim, concurrent_blob, concurrent_ts),
                    )
                if self.fail_on_second and self.call_num == 2:
                    raise RuntimeError("simulated transient batch 2 outage")
                return (
                    "bge-resilient-4d",
                    [np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32) for _ in texts],
                )

        flaky = _FlakyBatchEmbeddingClient()
        vstore = VectorStore(db=db)

        with caplog.at_level(logging.WARNING, logger="app.memory.retriever"):
            res1 = await backfill_missing_embeddings(
                db,
                flaky,
                vector_store=vstore,
                character_id="char_a",
                batch_size=2,
                timeout_s=5.0,
            )

        # Batch 1 inserted mids[1] (preserved concurrent mids[0]), Batch 2 failed (2 items), Batch 3 inserted mids[4]!
        assert res1["ok"] is False
        assert res1["scanned_missing"] == 5
        assert res1["backfilled"] == 2
        assert res1["diary_backfilled"] == 2
        assert res1["skipped_existing"] == 1
        assert res1["failed"] == 2
        assert res1["failed_batches"] == 1
        assert any("simulated transient batch 2 outage" in r.getMessage() for r in caplog.records)

        # Concurrent writer's vector on mids[0] was NOT overwritten!
        row0 = await db.fetchone("SELECT * FROM memory_embeddings WHERE memory_id = ?", (mids[0],))
        assert row0 is not None
        assert row0["model_id"] == "concurrent-writer"
        assert row0["vector_blob"] == concurrent_blob

        # Batch 1's mids[1] and Batch 3's mids[4] succeeded despite Batch 2 failure
        for ok_id in (mids[1], mids[4]):
            row = await db.fetchone("SELECT * FROM memory_embeddings WHERE memory_id = ?", (ok_id,))
            assert row is not None
            assert row["model_id"] == "bge-resilient-4d"

        # Batch 2's mids[2] & mids[3] remain missing and ready for idempotent retry
        for miss_id in (mids[2], mids[3]):
            assert await db.fetchone("SELECT * FROM memory_embeddings WHERE memory_id = ?", (miss_id,)) is None

        # VectorStore refreshed with all 3 active vectors present in DB
        assert vstore.count(character_id="char_a") == 3

        # Retry after upstream recovers -> fills strictly the 2 remaining missing rows!
        flaky.fail_on_second = False
        res2 = await backfill_missing_embeddings(
            db,
            flaky,
            vector_store=vstore,
            character_id="char_a",
            batch_size=2,
        )
        assert res2["ok"] is True
        assert res2["scanned_missing"] == 2
        assert res2["backfilled"] == 2
        assert res2["diary_backfilled"] == 2
        assert res2["failed"] == 0
        assert vstore.count(character_id="char_a") == 5

        # Third call -> 0 missing rows, clean no-op
        res3 = await backfill_missing_embeddings(
            db,
            flaky,
            vector_store=vstore,
            character_id="char_a",
            batch_size=2,
        )
        assert res3["ok"] is True
        assert res3["scanned_missing"] == 0
        assert res3["backfilled"] == 0
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_backfill_missing_embeddings_isolates_batch_timeout_and_continues(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _settings, db, _secrets, _wire, _llm_client, _state_service, _ws_hub = await _setup_env(
        tmp_path, configure_embedding=False
    )
    try:
        mids: list[int] = []
        for idx in range(3):
            mids.append(
                await _insert_memory(
                    db,
                    character_id="char_a",
                    content=f"超时隔离测试日记第 {idx + 1} 篇：窗边有暖阳",
                    tier="diary",
                    diary_date=f"2026-12-1{idx + 1}",
                )
            )

        class _TimeoutFirstBatchClient:
            """[STUB: Slow batch 1 embedding client] Batch 1 hangs past timeout_s; batch 2 succeeds."""

            def __init__(self) -> None:
                self.calls = 0

            async def embed_texts(
                self,
                texts: list[str],
                *,
                character_id: str | None = None,
                timeout_s: float = 10.0,
            ) -> tuple[str, list[np.ndarray]]:
                self.calls += 1
                if self.calls == 1:
                    await asyncio.sleep(5.0)
                return (
                    "bge-timeout-test-4d",
                    [np.asarray([0.0, 1.0, 0.0, 0.0], dtype=np.float32) for _ in texts],
                )

        vstore = VectorStore(db=db)
        with caplog.at_level(logging.WARNING, logger="app.memory.retriever"):
            res = await backfill_missing_embeddings(
                db,
                _TimeoutFirstBatchClient(),
                vector_store=vstore,
                character_id="char_a",
                batch_size=2,
                timeout_s=0.05,
            )

        # Batch 1 (2 items) timed out; Batch 2 (1 item) still succeeded and refreshed VectorStore!
        assert res["ok"] is False
        assert res["scanned_missing"] == 3
        assert res["backfilled"] == 1
        assert res["diary_backfilled"] == 1
        assert res["failed"] == 2
        assert res["failed_batches"] == 1
        assert any("timed out" in r.getMessage() for r in caplog.records)
        assert await db.fetchone("SELECT * FROM memory_embeddings WHERE memory_id = ?", (mids[0],)) is None
        assert await db.fetchone("SELECT * FROM memory_embeddings WHERE memory_id = ?", (mids[1],)) is None
        assert await db.fetchone("SELECT * FROM memory_embeddings WHERE memory_id = ?", (mids[2],)) is not None
        assert vstore.count(character_id="char_a") == 1
    finally:
        await db.close()
