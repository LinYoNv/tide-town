"""Comprehensive integration tests for M3 Long-Term Memory Engine & REST API.

Covers acceptance criteria:
- Auth & mandatory `character_id` hard validation across all `/api/memories*` endpoints
- M3-06 : Async batch summarization, `imprint` verbatim excerpt & pinned durability,
          `self_experience`, polarity='negate', anti-pollution gate (hearsay/joke/transient),
          relative->absolute date normalization, cosine>=0.92 in-bucket dedup merge,
          and 1x auto-retry with concrete JSON/polarity diagnostics
- M3-06b: Recall-race fence during slow Mock LLM & post-commit compensating physical delete
          (zero ghost memories in main table/FTS5/recall, cursor never wrongly advances)
- M3-07 : 0ms turn/time routing (`skip_low_info`, `current_state_guard`, `time_window`),
          read-only `recall-test` (zero `reinforcement_count` bump), explicit reinforce on
          real PromptManifest injection, Embedding 503 degradation to FTS5 (`degraded_to_fts`),
          embedding dimension switch + reindex, and thorough physical delete with ZERO residue
          verified across full service restart
- M3-07b: Hard isolation between `char_a` and `char_b` across core cards, memories CRUD,
          FTS5, vector buckets, graph edges, recall-test, and independent shared-message cursors
- M3-07c: Core cards CRUD & permanent presence, one-sentence curation (`supersede` /
          `set_policy`) + reversible undo (via REST), and `tone_only` / `avoid_unless_asked`
          mention policy isolation
- M3-08 : Nightly consolidation condenses >30d low-importance fragments while 100% protecting
          `imprint`, `pinned`, `durable`, `diary`, and other characters' buckets
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Callable

import numpy as np
import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

from app.api import auth as auth_api
from app.api import characters as characters_api
from app.api import memory as memory_api
from app.auth.service import AuthService
from app.chat.timeline_service import TimelineService
from app.config import AppError, Settings
from app.db.crypto import SecretManager
from app.db.database import Database, utc_now_iso
from app.db.migrations import run_migrations
from app.memory.classifier import tokenize_zh
from app.memory.lifecycle import consolidate_old_memories
from app.memory.retriever import MemoryRetriever
from app.memory.summarizer import MemorySummarizer
from app.runtime import AppContainer

TEST_PASSWORD = "MemoryEngineTestPassword!2026"


# ---------------------------------------------------------------------------
# [STUB] External LLM & Embedding test doubles (only external HTTP is stubbed;
# all DB, FTS5 triggers, numpy VectorStore, FastAPI auth & services are REAL)
# ---------------------------------------------------------------------------


@dataclass
class _StubLLMResult:
    content: str
    thought_content: str = ""
    raw_reasoning: str = ""
    trace_id: str = "trace_stub"
    provider_id: str = "prov_cheap"
    model_id: str = "cheap-mini"


class ScriptedLLMClient:
    """[STUB] Deterministic async LLM double recording calls and returning scripted outputs."""

    def __init__(
        self,
        responses: list[str | Callable[..., Any]],
        *,
        delay_s: float = 0.0,
        started_event: asyncio.Event | None = None,
        release_event: asyncio.Event | None = None,
    ) -> None:
        self._responses = list(responses)
        self.delay_s = delay_s
        self.started_event = started_event
        self.release_event = release_event
        self.calls: list[dict[str, Any]] = []

    async def complete(
        self,
        *,
        purpose: str,
        system_prompt: str,
        messages: list[dict[str, Any]],
        manifest: dict[str, Any] | Any,
        character_id: str | None = None,
        params: dict[str, Any] | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> _StubLLMResult:
        call_idx = len(self.calls)
        self.calls.append(
            {
                "purpose": purpose,
                "system_prompt": system_prompt,
                "messages": [dict(m) for m in messages],
                "manifest": manifest,
                "character_id": character_id,
                "params": params,
            }
        )
        if self.started_event is not None:
            self.started_event.set()
        if self.release_event is not None:
            await self.release_event.wait()
        if self.delay_s > 0:
            await asyncio.sleep(self.delay_s)

        if cancel_event is not None and cancel_event.is_set():
            raise AppError("ERR_REQUEST_ABORTED", "请求已取消", status_code=499)

        if call_idx < len(self._responses):
            entry = self._responses[call_idx]
            content = entry(self.calls[-1]) if callable(entry) else str(entry)
        else:
            content = "{}"
        return _StubLLMResult(content=content, trace_id=f"trace_stub_{call_idx + 1}")


class DeterministicEmbeddingClient:
    """[STUB] Deterministic embedding double supporting fixed vectors, failures, and dim switches."""

    def __init__(
        self,
        *,
        model_id: str = "stub-bge-m3",
        dim: int = 64,
        fail: bool = False,
        overrides: dict[str, list[float]] | None = None,
    ) -> None:
        self.model_id = model_id
        self.dim = dim
        self.fail = fail
        self.overrides = dict(overrides or {})
        self.calls: list[str] = []

    def _vector_for(self, text: str) -> np.ndarray:
        for key, raw_vec in self.overrides.items():
            if key in text:
                arr = np.asarray(raw_vec, dtype=np.float32)
                if arr.shape[0] == self.dim:
                    norm = float(np.linalg.norm(arr))
                    return arr / norm if norm > 1e-12 else arr
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = tokenize_zh(text).split() or [text]
        for tok in tokens:
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[bucket] += sign
        norm = float(np.linalg.norm(vec))
        if norm <= 1e-12:
            vec[0] = 1.0
            norm = 1.0
        return vec / norm

    async def embed(self, text: str, *, character_id: str | None = None) -> tuple[str, np.ndarray] | None:
        self.calls.append(text)
        if self.fail:
            return None
        return self.model_id, self._vector_for(text)

    async def embed_text(self, text: str, *, character_id: str | None = None) -> tuple[str, np.ndarray] | None:
        return await self.embed(text, character_id=character_id)

    async def embed_texts(
        self,
        texts: list[str],
        *,
        character_id: str | None = None,
    ) -> tuple[str, list[np.ndarray]] | None:
        if self.fail:
            return None
        vecs = []
        for t in texts:
            self.calls.append(t)
            vecs.append(self._vector_for(t))
        return self.model_id, vecs

    async def rerank(
        self,
        query: str,
        documents: list[str],
        *,
        character_id: str | None = None,
        top_n: int | None = None,
    ) -> list[float] | None:
        return None


# ---------------------------------------------------------------------------
# App & DB test fixtures
# ---------------------------------------------------------------------------


def _build_memory_test_app(
    data_dir: Path,
    *,
    llm_client: Any = None,
    embedding_client: Any = None,
) -> FastAPI:
    cfg = Settings(
        data_dir=data_dir,
        admin_password=TEST_PASSWORD,
        system_timezone="Asia/Shanghai",
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        cfg.ensure_data_dirs()
        db = Database(cfg.db_path)
        await db.connect()
        await run_migrations(db)

        secrets = SecretManager(cfg.secret_path)
        auth_service = AuthService(db=db, settings=cfg)
        await auth_service.ensure_password_initialized()

        retriever = MemoryRetriever(
            db=db,
            settings=cfg,
            llm_client=llm_client,
            embedding_client=embedding_client,
        )
        summarizer = MemorySummarizer(
            db=db,
            settings=cfg,
            llm_client=llm_client,
            retriever=retriever,
        )

        container = AppContainer(
            settings=cfg,
            db=db,
            secrets=secrets,
            auth_service=auth_service,
            llm_client=llm_client,
        )
        container.memory_retriever = retriever  # type: ignore[attr-defined]
        container.memory_summarizer = summarizer  # type: ignore[attr-defined]
        app.state.container = container
        try:
            yield
        finally:
            await db.close()

    app = FastAPI(lifespan=lifespan)

    @app.exception_handler(AppError)
    async def _handle_app_error(_request: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content=exc.to_dict())

    app.include_router(auth_api.router)
    app.include_router(characters_api.router)
    app.include_router(memory_api.router)
    return app


def _login(client: TestClient) -> str:
    resp = client.post(
        "/api/auth/login",
        json={"password": TEST_PASSWORD, "device_name": "pytest", "issue_token": True},
    )
    assert resp.status_code == 200
    token = resp.json()["token"]
    assert isinstance(token, str) and token
    return token


def _seed_characters(client: TestClient) -> None:
    for cid, name, room_id in [
        ("char_a", "小晴", "home_char_a_bedroom"),
        ("char_b", "晚星", "cafe_window"),
    ]:
        r = client.post(
            "/api/characters",
            json={
                "id": cid,
                "name": name,
                "persona_text": f"{name}的人设原文",
                "room_id": room_id,
                "enabled": True,
            },
        )
        assert r.status_code in (200, 201), r.text


async def _init_standalone_db(tmp_path: Path) -> tuple[Database, Settings]:
    cfg = Settings(
        data_dir=tmp_path / "data",
        admin_password=TEST_PASSWORD,
        system_timezone="Asia/Shanghai",
    )
    cfg.ensure_data_dirs()
    db = Database(cfg.db_path)
    await db.connect()
    await run_migrations(db)

    now_iso = utc_now_iso()
    for idx, (cid, name, room_id) in enumerate(
        [("char_a", "小晴", "home_living"), ("char_b", "晚星", "cafe_window")],
        start=1,
    ):
        await db.execute_write(
            """
            INSERT OR IGNORE INTO characters
              (id, name, aliases_json, short_bio, persona_text, default_routine_json,
               enabled, sort_order, created_at, updated_at)
            VALUES (?, ?, '[]', '', ?, '{}', 1, ?, ?, ?)
            """,
            (cid, name, f"{name}人设", idx, now_iso, now_iso),
        )
        await db.execute_write(
            """
            INSERT OR IGNORE INTO character_states
              (character_id, room_id, activity_text, activity_basis, sleep_state,
               mood_joy, mood_anger, mood_sorrow, mood_fear, energy,
               conditions_json, input_epoch, updated_at)
            VALUES (?, ?, '休息中', 'planned', 'awake', 6.0, 6.0, 6.0, 6.0, 80, '[]', 0, ?)
            """,
            (cid, room_id, now_iso),
        )
    await db.set_config("user_persona", {"name": "林游", "description": "温柔的室友"})
    return db, cfg


async def _append_msg(
    timeline: TimelineService,
    *,
    channel: str = "phone",
    room_key: str = "phone:dm:char_a",
    sender_type: str = "user",
    sender_id: str = "user",
    visible_char_ids: list[str],
    content: str,
) -> dict[str, Any]:
    return await timeline.append_message(
        channel=channel,
        room_key=room_key,
        room_id="home_living" if channel == "in_person" else None,
        sender_type=sender_type,
        sender_id=sender_id,
        visible_char_ids=visible_char_ids,
        content=content,
    )


# ---------------------------------------------------------------------------
# 1. Auth & Mandatory character_id Enforcement
# ---------------------------------------------------------------------------


def test_memory_api_requires_auth_and_mandatory_character_id(tmp_path: Path) -> None:
    app = _build_memory_test_app(tmp_path / "data")
    with TestClient(app) as client:
        # Unauthenticated requests must 100% return 401
        for method, path, payload in [
            ("GET", "/api/memories/core-cards?character_id=char_a", None),
            ("POST", "/api/memories/core-cards", {"character_id": "char_a", "label": "k", "kind": "rule", "content": "c"}),
            ("GET", "/api/memories?character_id=char_a", None),
            ("POST", "/api/memories", {"character_id": "char_a", "content": "x"}),
            ("POST", "/api/memories/recall-test", {"character_id": "char_a", "query": "x"}),
            ("POST", "/api/memories/summarize-now", {"character_id": "char_a"}),
            ("POST", "/api/memories/reindex-embeddings", {}),
            ("POST", "/api/memories/curate-undo/cur_fake", None),
        ]:
            resp = client.request(method, path, json=payload)
            assert resp.status_code == 401, f"{method} {path} returned {resp.status_code}"

        _login(client)
        _seed_characters(client)

        # Missing character_id must be rejected
        assert client.get("/api/memories").status_code == 422
        assert client.get("/api/memories/core-cards").status_code == 422
        assert client.get("/api/memories?character_id=%20%20").status_code == 400
        assert client.delete("/api/memories/1").status_code == 422

        # Mismatched query vs body character_id on PUT must be rejected
        created = client.post(
            "/api/memories",
            json={"character_id": "char_a", "content": "测试归属校验"},
        )
        assert created.status_code == 201
        mem_id = created.json()["id"]
        mismatch = client.put(
            f"/api/memories/{mem_id}?character_id=char_a",
            json={"character_id": "char_b", "content": "篡改"},
        )
        assert mismatch.status_code == 400
        assert mismatch.json()["error"]["code"] == "ERR_CHARACTER_ID_MISMATCH"


# ---------------------------------------------------------------------------
# 2. M3-06: Batch Summarization, Imprint, Self-Experience, Anti-Pollution,
#           Polarity Retry, Relative Date Resolution & Cosine>=0.92 Dedup
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_m3_06_batch_summarize_imprint_polarity_antipollution_and_json_retry(tmp_path: Path) -> None:
    db, cfg = await _init_standalone_db(tmp_path)
    try:
        timeline = TimelineService(db=db, settings=cfg)
        emb_client = DeterministicEmbeddingClient(dim=64)
        retriever = MemoryRetriever(db=db, settings=cfg, embedding_client=emb_client)

        # Messages visible to char_a
        m1 = await _append_msg(
            timeline,
            visible_char_ids=["char_a"],
            content="如果世界末日到了，你一定要带一瓶橘子汽水去天台找我。",
        )
        m2 = await _append_msg(
            timeline,
            visible_char_ids=["char_a"],
            content="对了我不吃香菜，闻到都受不了。另外我朋友说他爱吃榴莲。",
        )
        m3 = await _append_msg(
            timeline,
            visible_char_ids=["char_a"],
            content="哈哈哈以后每句加个喵！明天下午一起去书店二楼露台看书吧。",
        )
        # Private message ONLY visible to char_b (must NEVER enter char_a's prompt or memories)
        await _append_msg(
            timeline,
            room_key="phone:dm:char_b",
            visible_char_ids=["char_b"],
            content="只有晚星知道的私密暗号紫水晶秘密。",
        )

        valid_json = json.dumps(
            {
                "summary": "今天和林游聊得很开心，我们约好明天去书店二楼露台看书，还立下了世界末日的约定。",
                "self_experience": "听着林游认真说出天台橘子汽水的约定，我心里暖烘烘的，忍不住把这句话默默记在最深处，也很期待明天的露台之约。",
                "key_facts": [
                    {
                        "subject": "林游",
                        "polarity": "affirm",
                        "content": "世界末日带一瓶橘子汽水去天台找对方",
                        "atom_type": "relational",
                        "evidence_excerpt": "如果世界末日到了，你一定要带一瓶橘子汽水去天台找我。",
                        "importance": 0.95,
                        "mention_policy": "direct",
                        "event_time": None,
                        "topics": ["世界末日", "橘子汽水", "天台"],
                    },
                    {
                        "subject": "林游",
                        "polarity": "negate",
                        "content": "林游不吃香菜",
                        "atom_type": "preference",
                        "evidence_excerpt": None,
                        "importance": 0.85,
                        "mention_policy": "direct",
                        "event_time": None,
                        "topics": ["香菜", "忌口"],
                    },
                    {
                        "subject": "朋友",
                        "polarity": "affirm",
                        "content": "我朋友说他爱吃榴莲",
                        "atom_type": "preference",
                        "evidence_excerpt": None,
                        "importance": 0.5,
                        "mention_policy": "direct",
                        "event_time": None,
                        "topics": ["榴莲"],
                    },
                    {
                        "subject": "小晴",
                        "polarity": "affirm",
                        "content": "以后每句加个喵",
                        "atom_type": "factual",
                        "evidence_excerpt": None,
                        "importance": 0.6,
                        "mention_policy": "direct",
                        "event_time": None,
                        "topics": ["口癖"],
                    },
                    {
                        "subject": "林游",
                        "polarity": "affirm",
                        "content": "明天下午一起去书店二楼露台看书",
                        "atom_type": "planned",
                        "evidence_excerpt": None,
                        "importance": 0.72,
                        "mention_policy": "direct",
                        "event_time": "明天",
                        "topics": ["书店", "露台"],
                    },
                ],
                "entities_relations": [
                    {"source": "林游", "relation": "约定", "target": "橘子汽水", "weight": 1.5},
                    {"source": "朋友", "relation": "爱吃", "target": "榴莲", "weight": 1.0},
                ],
            },
            ensure_ascii=False,
        )

        # First response is invalid JSON -> must trigger 1x retry with diagnostic error!
        llm = ScriptedLLMClient(["```json\n{invalid_json_broken", valid_json])
        summarizer = MemorySummarizer(db=db, settings=cfg, llm_client=llm, retriever=retriever)

        fixed_now = datetime(2026, 12, 1, 6, 0, 0, tzinfo=timezone.utc)  # 2026-12-01 14:00 Asia/Shanghai
        res = await summarizer.summarize_character_batch("char_a", force=True, now=fixed_now)

        assert res["ok"] is True
        assert res["retries"] == 1
        assert len(llm.calls) == 2
        assert all(c["purpose"] == "memory_summarizer" for c in llm.calls)
        # Retry message must contain concrete JSON error diagnostic
        assert "JSON" in llm.calls[1]["messages"][-1]["content"]
        # char_b's private secret must NEVER appear in char_a's prompt
        assert "紫水晶" not in llm.calls[0]["messages"][0]["content"]

        # Verify rejected anti-pollution facts (hearsay + joke command)
        rejected_reasons = {r["reason"] for r in res["rejected_facts"]}
        assert "third_party_hearsay" in rejected_reasons
        assert "chat_instruction_joke" in rejected_reasons

        # Query DB memories for char_a
        rows = await db.fetchall("SELECT * FROM memories WHERE character_id = 'char_a' ORDER BY id ASC")
        all_contents = " ".join(r["content"] for r in rows)
        assert "榴莲" not in all_contents
        assert "加个喵" not in all_contents
        assert "紫水晶" not in all_contents

        # 1. Imprint memory retains verbatim quote <=240 chars and durability='pinned'
        imprints = [r for r in rows if r["imprint_level"] == "imprint"]
        assert len(imprints) >= 1
        soda = next(r for r in imprints if "橘子汽水" in r["content"])
        assert soda["durability"] == "pinned"
        assert soda["evidence_excerpt"] is not None
        assert "橘子汽水" in soda["evidence_excerpt"]
        assert len(soda["evidence_excerpt"]) <= 240
        src_ids = json.loads(soda["source_msg_ids_json"])
        assert set(src_ids) == {m1["id"], m2["id"], m3["id"]}

        # 2. Negated preference keeps polarity='negate' and receives default date tag from base_local_date
        coriander = next(r for r in rows if "香菜" in r["content"])
        assert coriander["polarity"] == "negate"
        assert coriander["event_time"] == "2026-12-01"

        # 3. Relative date '明天' resolved to absolute '2026-12-02'
        plan = next(r for r in rows if "露台" in r["content"] and r["tier"] == "atom")
        assert "2026-12-02" in plan["content"]
        assert plan["event_time"] == "2026-12-02"

        # 4. Self-experience stored as first-person tier='self_experience' with date tag
        self_exps = [r for r in rows if r["tier"] == "self_experience"]
        assert len(self_exps) == 1
        assert 40 <= len(self_exps[0]["content"]) <= 120
        assert self_exps[0]["event_time"] == "2026-12-01"

        # 5. Graph edges: valid edge kept, hearsay edge ('榴莲') rejected
        edges = await db.fetchall("SELECT * FROM memory_graph_edges WHERE character_id = 'char_a'")
        assert any(e["target_entity"] == "橘子汽水" for e in edges)
        assert not any(e["target_entity"] == "榴莲" for e in edges)

        # 6. Cursor advanced to m3.seq strictly for char_a (char_b untouched)
        cur_a = await db.fetchone(
            "SELECT last_seen_seq FROM character_read_cursors WHERE character_id = 'char_a' AND scope_key = 'memory_summarized'"
        )
        cur_b = await db.fetchone(
            "SELECT last_seen_seq FROM character_read_cursors WHERE character_id = 'char_b' AND scope_key = 'memory_summarized'"
        )
        assert cur_a is not None and int(cur_a["last_seen_seq"]) == int(m3["seq"])
        assert cur_b is None
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_m3_06_polarity_retry_and_double_failure_logs_without_advancing_cursor(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    db, cfg = await _init_standalone_db(tmp_path)
    try:
        timeline = TimelineService(db=db, settings=cfg)
        retriever = MemoryRetriever(db=db, settings=cfg, embedding_client=DeterministicEmbeddingClient(dim=8))
        await _append_msg(timeline, visible_char_ids=["char_a"], content="我讨厌吃苦瓜，一点都不碰。")

        # Case 1: Polarity inversion caught -> retries once with concrete diagnostic -> succeeds
        bad_pol = json.dumps(
            {"key_facts": [{"subject": "林游", "polarity": "affirm", "content": "林游讨厌吃苦瓜", "importance": 0.7}]},
            ensure_ascii=False,
        )
        fixed_pol = json.dumps(
            {"key_facts": [{"subject": "林游", "polarity": "negate", "content": "林游讨厌吃苦瓜", "importance": 0.7}]},
            ensure_ascii=False,
        )
        llm1 = ScriptedLLMClient([bad_pol, fixed_pol])
        summarizer1 = MemorySummarizer(db=db, settings=cfg, llm_client=llm1, retriever=retriever)
        r1 = await summarizer1.summarize_character_batch("char_a", force=True)
        assert r1["ok"] is True
        assert r1["retries"] == 1
        assert "negate" in llm1.calls[1]["messages"][-1]["content"]
        row = await db.fetchone("SELECT polarity FROM memories WHERE character_id = 'char_a' AND content LIKE '%苦瓜%'")
        assert row is not None and row["polarity"] == "negate"

        # Case 2: Both attempts return broken JSON -> logs ERROR and does NOT advance cursor
        m_next = await _append_msg(timeline, visible_char_ids=["char_a"], content="我最喜欢桂花拿铁。")
        prev_cur = await db.fetchone(
            "SELECT last_seen_seq FROM character_read_cursors WHERE character_id = 'char_a' AND scope_key = 'memory_summarized'"
        )
        prev_seq = int(prev_cur["last_seen_seq"])

        llm2 = ScriptedLLMClient(["broken-1", "broken-2"])
        summarizer2 = MemorySummarizer(db=db, settings=cfg, llm_client=llm2, retriever=retriever)
        with caplog.at_level(logging.ERROR):
            r2 = await summarizer2.summarize_character_batch("char_a", force=True)

        assert r2["ok"] is False
        assert r2["retries"] == 1
        assert len(llm2.calls) == 2
        assert any("failed validation after 1 retry" in rec.message for rec in caplog.records)

        after_cur = await db.fetchone(
            "SELECT last_seen_seq FROM character_read_cursors WHERE character_id = 'char_a' AND scope_key = 'memory_summarized'"
        )
        assert int(after_cur["last_seen_seq"]) == prev_seq
        assert int(after_cur["last_seen_seq"]) < int(m_next["seq"])
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_m3_06_cosine_dedup_merge_reinforce_isolated_per_character(tmp_path: Path) -> None:
    db, cfg = await _init_standalone_db(tmp_path)
    try:
        timeline = TimelineService(db=db, settings=cfg)
        # Near-identical unit vectors (cosine ~ 0.995 >= 0.92) for two paraphrases
        emb_client = DeterministicEmbeddingClient(
            dim=4,
            overrides={
                "不吃香菜": [1.0, 0.0, 0.0, 0.0],
                "绝不碰香菜": [0.995, 0.099, 0.0, 0.0],
            },
        )
        retriever = MemoryRetriever(db=db, settings=cfg, embedding_client=emb_client)

        m1 = await _append_msg(timeline, visible_char_ids=["char_a"], content="我不吃香菜。")
        llm1 = ScriptedLLMClient(
            [
                json.dumps(
                    {
                        "key_facts": [
                            {"subject": "林游", "polarity": "negate", "content": "林游不吃香菜", "importance": 0.7}
                        ]
                    },
                    ensure_ascii=False,
                )
            ]
        )
        summarizer = MemorySummarizer(db=db, settings=cfg, llm_client=llm1, retriever=retriever)
        r1 = await summarizer.summarize_character_batch("char_a", force=True)
        assert r1["ok"] is True and r1["created_count"] == 1 and r1["merged_count"] == 0
        orig_id = r1["created_ids"][0]

        # Batch 2 for char_a with cosine >= 0.92 paraphrase -> MUST merge instead of inserting duplicate
        m2 = await _append_msg(timeline, visible_char_ids=["char_a"], content="再次强调我绝不碰香菜。")
        summarizer.llm_client = ScriptedLLMClient(
            [
                json.dumps(
                    {
                        "key_facts": [
                            {"subject": "林游", "polarity": "negate", "content": "林游绝不碰香菜", "importance": 0.82}
                        ]
                    },
                    ensure_ascii=False,
                )
            ]
        )
        r2 = await summarizer.summarize_character_batch("char_a", force=True)
        assert r2["ok"] is True
        assert r2["created_count"] == 0
        assert r2["merged_count"] == 1
        assert r2["merged_ids"] == [orig_id]

        rows_a = await db.fetchall("SELECT * FROM memories WHERE character_id = 'char_a'")
        assert len(rows_a) == 1
        assert set(json.loads(rows_a[0]["source_msg_ids_json"])) == {m1["id"], m2["id"]}
        assert float(rows_a[0]["importance"]) >= 0.82
        assert int(rows_a[0]["reinforcement_count"]) == 0  # never bumped outside PromptManifest

        # Batch for char_b with identical vector MUST NOT dedup against char_a's bucket!
        await _append_msg(timeline, room_key="phone:dm:char_b", visible_char_ids=["char_b"], content="我不吃香菜。")
        summarizer.llm_client = ScriptedLLMClient(
            [
                json.dumps(
                    {
                        "key_facts": [
                            {"subject": "林游", "polarity": "negate", "content": "林游不吃香菜", "importance": 0.7}
                        ]
                    },
                    ensure_ascii=False,
                )
            ]
        )
        rb = await summarizer.summarize_character_batch("char_b", force=True)
        assert rb["ok"] is True and rb["created_count"] == 1 and rb["merged_count"] == 0
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 3. M3-06b: Recall-Race Fence (In-Flight Slow LLM & Post-Commit Compensation)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_m3_06b_recall_during_slow_llm_prevents_ghost_memory(tmp_path: Path) -> None:
    db, cfg = await _init_standalone_db(tmp_path)
    try:
        timeline = TimelineService(db=db, settings=cfg)
        retriever = MemoryRetriever(db=db, settings=cfg, embedding_client=DeterministicEmbeddingClient(dim=8))

        ghost_msg = await _append_msg(
            timeline,
            visible_char_ids=["char_a"],
            content="我的秘密是幽灵暗号海王星，绝对记住哦！",
        )

        llm_started = asyncio.Event()
        llm_release = asyncio.Event()
        slow_llm = ScriptedLLMClient(
            [
                json.dumps(
                    {
                        "summary": "林游告诉我幽灵暗号海王星。",
                        "key_facts": [
                            {
                                "subject": "林游",
                                "polarity": "affirm",
                                "content": "林游的秘密是幽灵暗号海王星",
                                "importance": 0.9,
                            }
                        ],
                    },
                    ensure_ascii=False,
                )
            ],
            started_event=llm_started,
            release_event=llm_release,
        )
        summarizer = MemorySummarizer(db=db, settings=cfg, llm_client=slow_llm, retriever=retriever)

        task = asyncio.create_task(summarizer.summarize_character_batch("char_a", force=True))
        await asyncio.wait_for(llm_started.wait(), timeout=2.0)

        # User recalls message BEFORE slow summarizer returns (bumps input_epoch + sets recalled_at)
        recall_info = await timeline.recall_message(ghost_msg["id"])
        assert ghost_msg["id"] in recall_info["recalled_ids"]

        llm_release.set()
        res = await asyncio.wait_for(task, timeout=2.0)

        assert res["ok"] is False
        assert res.get("aborted_reason") is not None
        assert res["created_count"] == 0

        # Zero ghost memories in main table, FTS5, and recall
        main_cnt = await db.fetchone(
            "SELECT COUNT(*) AS cnt FROM memories WHERE content LIKE '%幽灵暗号海王星%'"
        )
        fts_cnt = await db.fetchone(
            "SELECT COUNT(*) AS cnt FROM memories_fts WHERE memories_fts MATCH '\"幽灵\" OR \"海王星\"'"
        )
        assert int(main_cnt["cnt"]) == 0
        assert int(fts_cnt["cnt"]) == 0

        recalled = await retriever.recall("char_a", "幽灵暗号海王星")
        assert "幽灵暗号海王星" not in recalled.relevant_memories_text
        assert recalled.recalled == []

        # Cursor must NOT advance
        cur = await db.fetchone(
            "SELECT last_seen_seq FROM character_read_cursors WHERE character_id = 'char_a' AND scope_key = 'memory_summarized'"
        )
        assert cur is None
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_m3_06b_post_commit_race_triggers_compensating_physical_delete(tmp_path: Path) -> None:
    db, cfg = await _init_standalone_db(tmp_path)
    try:
        timeline = TimelineService(db=db, settings=cfg)
        retriever = MemoryRetriever(db=db, settings=cfg, embedding_client=DeterministicEmbeddingClient(dim=8))

        ghost_msg = await _append_msg(
            timeline,
            visible_char_ids=["char_a"],
            content="落库瞬间撤回测试：幽灵暗号海王星二号。",
        )

        llm = ScriptedLLMClient(
            [
                json.dumps(
                    {
                        "key_facts": [
                            {
                                "subject": "林游",
                                "polarity": "affirm",
                                "content": "幽灵暗号海王星二号",
                                "importance": 0.9,
                            }
                        ],
                        "entities_relations": [
                            {"source": "林游", "relation": "暗号", "target": "海王星二号", "weight": 1.0}
                        ],
                    },
                    ensure_ascii=False,
                )
            ]
        )
        summarizer = MemorySummarizer(db=db, settings=cfg, llm_client=llm, retriever=retriever)

        async def _collide_recall_on_commit(_cid: str, _inserted_ids: list[int]) -> None:
            await timeline.recall_message(ghost_msg["id"])

        summarizer._post_commit_hook = _collide_recall_on_commit
        res = await summarizer.summarize_character_batch("char_a", force=True)

        assert res["ok"] is False
        assert len(res.get("compensated_deleted_ids") or []) == 1
        assert res["created_count"] == 0

        # Zero residue across main table, FTS5, embeddings, graph edges, and cursor
        assert int((await db.fetchone("SELECT COUNT(*) AS c FROM memories WHERE character_id = 'char_a'"))["c"]) == 0
        assert int((await db.fetchone("SELECT COUNT(*) AS c FROM memories_fts"))["c"]) == 0
        assert int((await db.fetchone("SELECT COUNT(*) AS c FROM memory_embeddings WHERE character_id = 'char_a'"))["c"]) == 0
        assert int((await db.fetchone("SELECT COUNT(*) AS c FROM memory_graph_edges WHERE character_id = 'char_a'"))["c"]) == 0
        cur = await db.fetchone(
            "SELECT last_seen_seq FROM character_read_cursors WHERE character_id = 'char_a' AND scope_key = 'memory_summarized'"
        )
        assert cur is None
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 4. M3-07: Routing, Read-Only Recall-Test, Degradation, Reindex &
#           Cross-Restart Physical Delete Zero Residue
# ---------------------------------------------------------------------------


def test_m3_07_routing_readonly_degradation_reindex_and_cross_restart_hard_delete(tmp_path: Path) -> None:
    data_dir = tmp_path / "restart_data"
    emb_client = DeterministicEmbeddingClient(model_id="embed-v1", dim=4)
    app = _build_memory_test_app(data_dir, embedding_client=emb_client)

    with TestClient(app) as client:
        _login(client)
        _seed_characters(client)

        # Create normal memory, superseded memory, expired memory, and a yesterday episodic memory
        r_active = client.post(
            "/api/memories",
            json={
                "character_id": "char_a",
                "tier": "atom",
                "content": "林游最爱喝冰美式配芝士蛋糕",
                "importance": 0.8,
            },
        )
        assert r_active.status_code == 201
        active_id = r_active.json()["id"]

        r_sup = client.post(
            "/api/memories",
            json={
                "character_id": "char_a",
                "tier": "atom",
                "content": "林游以前爱喝甜拿铁配芝士蛋糕",
                "status": "superseded",
                "importance": 0.7,
            },
        )
        assert r_sup.status_code == 201
        sup_id = r_sup.json()["id"]

        past_iso = (datetime.now(timezone.utc) - timedelta(days=5)).strftime("%Y-%m-%dT%H:%M:%SZ")
        r_exp = client.post(
            "/api/memories",
            json={
                "character_id": "char_a",
                "tier": "atom",
                "content": "芝士蛋糕限时优惠活动券",
                "valid_to": past_iso,
                "importance": 0.6,
            },
        )
        assert r_exp.status_code == 201
        exp_id = r_exp.json()["id"]

        # 1. 0ms routing checks via recall-test
        low = client.post("/api/memories/recall-test", json={"character_id": "char_a", "query": "摸摸头"})
        assert low.status_code == 200
        assert low.json()["route_layer"] == "skip_low_info"
        assert low.json()["recalled"] == []

        curr = client.post("/api/memories/recall-test", json={"character_id": "char_a", "query": "吃晚饭了吗"})
        assert curr.status_code == 200
        assert curr.json()["route_layer"] == "current_state_guard"

        tw = client.post("/api/memories/recall-test", json={"character_id": "char_a", "query": "昨天聊了啥"})
        assert tw.status_code == 200
        assert tw.json()["route_layer"] == "time_window"
        assert "昨天" in tw.json()["memory_briefing_text"]

        # 2. Call recall-test 3 times -> read-only, reinforcement_count MUST remain 0!
        for _ in range(3):
            std = client.post(
                "/api/memories/recall-test",
                json={"character_id": "char_a", "query": "芝士蛋糕 冰美式"},
            )
            assert std.status_code == 200
            body = std.json()
            assert body["route_layer"] == "standard_recall"
            recalled_ids = [item["id"] for item in body["recalled"]]
            assert active_id in recalled_ids
            assert sup_id not in recalled_ids
            assert exp_id not in recalled_ids
            blocked_by_id = {b["id"]: b["reason"] for b in body["blocked_candidates"]}
            assert blocked_by_id.get(sup_id) == "superseded"
            assert blocked_by_id.get(exp_id) == "expired"
            # Zero machine score/mode leaks into prompt text
            rel_txt = body["relevant_memories_text"]
            for forbidden in ("fts_score", "vector_score", "route_layer", "final_score"):
                assert forbidden not in rel_txt

        # Verify reinforcement_count is still 0 after 3 recall-test calls
        fetched = client.get(f"/api/memories/{active_id}?character_id=char_a")
        assert fetched.status_code == 200
        assert fetched.json()["reinforcement_count"] == 0

        # Explicit PromptManifest injection reinforcement increments reinforcement_count to 1
        container = app.state.container
        asyncio.run(container.memory_retriever.reinforce_memories("char_a", [active_id]))
        fetched2 = client.get(f"/api/memories/{active_id}?character_id=char_a")
        assert fetched2.json()["reinforcement_count"] == 1
        assert fetched2.json()["last_accessed_at"] is not None

        # 3. Embedding failure -> graceful degradation to FTS5 with degraded_to_fts=True
        emb_client.fail = True
        deg = client.post(
            "/api/memories/recall-test",
            json={"character_id": "char_a", "query": "冰美式 芝士蛋糕"},
        )
        assert deg.status_code == 200
        assert deg.json()["degraded_to_fts"] is True
        assert any(item["id"] == active_id for item in deg.json()["recalled"])

        # 4. Dimension switch (4 -> 8) does not crash + reindex-embeddings cleanly rebuilds
        emb_client.fail = False
        emb_client.model_id = "embed-v2"
        emb_client.dim = 8
        no_crash = client.post(
            "/api/memories/recall-test",
            json={"character_id": "char_a", "query": "冰美式"},
        )
        assert no_crash.status_code == 200
        reindex = client.post("/api/memories/reindex-embeddings", json={"character_id": "char_a"})
        assert reindex.status_code == 200
        assert reindex.json()["ok"] is True

        # 5. Create memory + graph edge, then hard-delete via DELETE API
        r_del_target = client.post(
            "/api/memories",
            json={
                "character_id": "char_a",
                "tier": "pinned",
                "content": "彻底销毁星云钥匙藏在阁楼",
                "importance": 0.9,
            },
        )
        assert r_del_target.status_code == 201
        del_id = r_del_target.json()["id"]

        async def _seed_edge_and_check() -> None:
            db = container.db
            await db.execute_write(
                """
                INSERT INTO memory_graph_edges
                  (character_id, source_entity, relation, target_entity, memory_id, weight, created_at)
                VALUES ('char_a', '星云钥匙', '藏在', '阁楼', ?, 1.0, ?)
                """,
                (del_id, utc_now_iso()),
            )
            assert (await db.fetchone("SELECT COUNT(*) AS c FROM memory_embeddings WHERE memory_id = ?", (del_id,)))["c"] == 1
            assert (await db.fetchone("SELECT COUNT(*) AS c FROM memory_graph_edges WHERE memory_id = ?", (del_id,)))["c"] == 1

        asyncio.run(_seed_edge_and_check())

        del_resp = client.delete(f"/api/memories/{del_id}?character_id=char_a")
        assert del_resp.status_code == 200
        assert del_resp.json()["deleted"] is True

    # Simulate FULL SERVICE RESTART against the same on-disk SQLite DB
    emb_client2 = DeterministicEmbeddingClient(model_id="embed-v2", dim=8)
    app_restarted = _build_memory_test_app(data_dir, embedding_client=emb_client2)
    with TestClient(app_restarted) as client2:
        _login(client2)

        assert client2.get(f"/api/memories/{del_id}?character_id=char_a").status_code == 404
        list_res = client2.get("/api/memories?character_id=char_a").json()["memories"]
        assert all("星云钥匙" not in m["content"] for m in list_res)

        rec_after = client2.post(
            "/api/memories/recall-test",
            json={"character_id": "char_a", "query": "星云钥匙 阁楼"},
        )
        assert rec_after.status_code == 200
        assert "星云钥匙" not in rec_after.json()["relevant_memories_text"]
        assert all(item["id"] != del_id for item in rec_after.json()["recalled"])

        async def _verify_db_zero_residue() -> None:
            db = app_restarted.state.container.db
            assert (await db.fetchone("SELECT COUNT(*) AS c FROM memories WHERE id = ?", (del_id,)))["c"] == 0
            assert (await db.fetchone("SELECT COUNT(*) AS c FROM memories_fts WHERE memories_fts MATCH '\"星云\" OR \"钥匙\"'"))["c"] == 0
            assert (await db.fetchone("SELECT COUNT(*) AS c FROM memory_embeddings WHERE memory_id = ?", (del_id,)))["c"] == 0
            assert (await db.fetchone("SELECT COUNT(*) AS c FROM memory_graph_edges WHERE memory_id = ?", (del_id,)))["c"] == 0

        asyncio.run(_verify_db_zero_residue())


# ---------------------------------------------------------------------------
# 5. M3-07b: Strict Hard Isolation Between char_a and char_b Across All Layers
# ---------------------------------------------------------------------------


def test_m3_07b_hard_isolation_across_core_cards_memories_fts_vector_graph_and_api(tmp_path: Path) -> None:
    emb_client = DeterministicEmbeddingClient(
        dim=8,
        overrides={"秘境星辰钥匙": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]},
    )
    app = _build_memory_test_app(tmp_path / "iso_data", embedding_client=emb_client)

    with TestClient(app) as client:
        _login(client)
        _seed_characters(client)

        # Seed char_a core card + pinned memory + graph edge
        card_a = client.post(
            "/api/memories/core-cards",
            json={
                "character_id": "char_a",
                "label": "exclusive_address",
                "kind": "address",
                "content": "叫我星辰专属暗号",
                "priority": 90,
                "enabled": True,
            },
        )
        assert card_a.status_code == 201
        card_a_id = card_a.json()["id"]

        mem_a = client.post(
            "/api/memories",
            json={
                "character_id": "char_a",
                "tier": "pinned",
                "content": "秘境星辰钥匙藏在灯塔二层抽屉里",
                "importance": 0.95,
            },
        )
        assert mem_a.status_code == 201
        mem_a_id = mem_a.json()["id"]

        async def _add_graph_edge() -> None:
            db = app.state.container.db
            await db.execute_write(
                """
                INSERT INTO memory_graph_edges
                  (character_id, source_entity, relation, target_entity, memory_id, weight, created_at)
                VALUES ('char_a', '秘境星辰钥匙', '藏在', '灯塔', ?, 1.0, ?)
                """,
                (mem_a_id, utc_now_iso()),
            )

        asyncio.run(_add_graph_edge())

        # Verify char_b sees ZERO of char_a's core cards, memories, FTS5, vectors, or graph
        cards_b = client.get("/api/memories/core-cards?character_id=char_b")
        assert cards_b.status_code == 200
        assert "星辰专属暗号" not in cards_b.text
        assert cards_b.json()["cards"] == []

        mems_b = client.get("/api/memories?character_id=char_b")
        assert mems_b.status_code == 200
        assert "秘境星辰钥匙" not in mems_b.text
        assert mems_b.json()["memories"] == []

        # Cross-character read/update/delete MUST be blocked with 404
        assert client.get(f"/api/memories/{mem_a_id}?character_id=char_b").status_code == 404
        assert (
            client.put(
                f"/api/memories/{mem_a_id}?character_id=char_b",
                json={"character_id": "char_b", "content": "跨角色篡改"},
            ).status_code
            == 404
        )
        assert client.delete(f"/api/memories/{mem_a_id}?character_id=char_b").status_code == 404
        assert (
            client.put(
                f"/api/memories/core-cards/{card_a_id}?character_id=char_b",
                json={"character_id": "char_b", "content": "跨角色篡改"},
            ).status_code
            == 404
        )
        assert client.delete(f"/api/memories/core-cards/{card_a_id}?character_id=char_b").status_code == 404

        # char_b recall-test for exact char_a secrets MUST return 0 occurrences
        recall_b = client.post(
            "/api/memories/recall-test",
            json={"character_id": "char_b", "query": "秘境星辰钥匙 灯塔 星辰专属暗号"},
        )
        assert recall_b.status_code == 200
        assert "秘境星辰钥匙" not in recall_b.text
        assert "星辰专属暗号" not in recall_b.text
        assert recall_b.json()["recalled"] == []
        assert recall_b.json()["core_cards"] == []

        # Meanwhile char_a's own data remains 100% intact and recallable
        recall_a = client.post(
            "/api/memories/recall-test",
            json={"character_id": "char_a", "query": "秘境星辰钥匙"},
        )
        assert recall_a.status_code == 200
        assert any(m["id"] == mem_a_id for m in recall_a.json()["recalled"])
        assert any("星辰专属暗号" in c["content"] for c in recall_a.json()["core_cards"])


# ---------------------------------------------------------------------------
# 6. M3-07c: Core Cards, One-Sentence Curation + Undo, and Mention Policies
# ---------------------------------------------------------------------------


def test_m3_07c_core_cards_curation_undo_and_mention_policies(tmp_path: Path) -> None:
    emb_client = DeterministicEmbeddingClient(dim=8)
    curation_llm = ScriptedLLMClient([])
    app = _build_memory_test_app(
        tmp_path / "curate_data",
        llm_client=curation_llm,
        embedding_client=emb_client,
    )

    with TestClient(app) as client:
        _login(client)
        _seed_characters(client)

        # 1. Core Card CRUD (including PUT with both query & body character_id per frontend contract)
        c_create = client.post(
            "/api/memories/core-cards",
            json={
                "character_id": "char_a",
                "label": "allergy_taboo",
                "kind": "profile",
                "content": "林游芒果过敏，点水果茶绝不能放芒果",
                "priority": 95,
                "enabled": True,
            },
        )
        assert c_create.status_code == 201
        card_id = c_create.json()["id"]

        # Duplicate label under same character -> 409
        c_dup = client.post(
            "/api/memories/core-cards",
            json={
                "character_id": "char_a",
                "label": "allergy_taboo",
                "kind": "profile",
                "content": "重复",
            },
        )
        assert c_dup.status_code == 409

        # PUT accepting both query & body character_id
        c_upd = client.put(
            f"/api/memories/core-cards/{card_id}?character_id=char_a",
            json={"character_id": "char_a", "priority": 99},
        )
        assert c_upd.status_code == 200
        assert c_upd.json()["priority"] == 99

        # Core card stays present even when query doesn't mention 芒果
        rec_fruit = client.post(
            "/api/memories/recall-test",
            json={"character_id": "char_a", "query": "帮我点杯水果茶"},
        )
        assert rec_fruit.status_code == 200
        assert any("芒果过敏" in c["content"] for c in rec_fruit.json()["core_cards"])

        # 2. One-sentence curation: supersede '讨厌猫' -> '领养了橘猫超喜欢', then UNDO via REST
        old_cat = client.post(
            "/api/memories",
            json={
                "character_id": "char_a",
                "tier": "atom",
                "polarity": "negate",
                "content": "林游非常讨厌猫",
                "importance": 0.8,
            },
        )
        assert old_cat.status_code == 201
        old_cat_id = old_cat.json()["id"]

        curation_llm._responses.append(
            json.dumps(
                {
                    "should_mutate": True,
                    "summary": "已更正：林游领养了橘猫并很喜欢猫",
                    "operations": [
                        {
                            "action": "supersede",
                            "target_memory_id": old_cat_id,
                            "new_content": "林游最近领养了一只橘猫，现在超喜欢猫",
                            "polarity": "affirm",
                            "atom_type": "preference",
                            "importance": 0.88,
                            "mention_policy": "direct",
                            "feedback_tag": "corrected",
                        }
                    ],
                },
                ensure_ascii=False,
            )
        )

        summarizer: MemorySummarizer = app.state.container.memory_summarizer
        cur_res = asyncio.run(
            summarizer.curate_from_correction(
                "char_a",
                "不对，我最近领养了橘猫超喜欢",
                recent_injected_ids=[old_cat_id],
            )
        )
        assert cur_res["ok"] is True and cur_res["mutated"] is True
        mutation_id = cur_res["mutation_id"]
        new_cat_id = cur_res["created_ids"][0]

        # Old memory is superseded -> excluded from active recall & listed in blocked_candidates
        old_after = client.get(f"/api/memories/{old_cat_id}?character_id=char_a").json()
        assert old_after["status"] == "superseded"
        assert old_after["superseded_by"] == new_cat_id
        assert old_after["mention_feedback"].get("corrected") == 1

        rec_cat = client.post(
            "/api/memories/recall-test",
            json={"character_id": "char_a", "query": "猫 橘猫"},
        ).json()
        recalled_ids = [m["id"] for m in rec_cat["recalled"]]
        assert new_cat_id in recalled_ids
        assert old_cat_id not in recalled_ids
        assert "讨厌猫" not in rec_cat["relevant_memories_text"]
        assert any(b["id"] == old_cat_id and b["reason"] == "superseded" for b in rec_cat["blocked_candidates"])

        # Click [撤销] -> POST /api/memories/curate-undo/{mutation_id} cleanly restores original state!
        undo_resp = client.post(f"/api/memories/curate-undo/{mutation_id}")
        assert undo_resp.status_code == 200
        assert undo_resp.json()["undone"] is True

        old_restored = client.get(f"/api/memories/{old_cat_id}?character_id=char_a").json()
        assert old_restored["status"] == "active"
        assert old_restored["superseded_by"] is None
        assert old_restored["mention_feedback"] == {}
        assert client.get(f"/api/memories/{new_cat_id}?character_id=char_a").status_code == 404

        rec_after_undo = client.post(
            "/api/memories/recall-test",
            json={"character_id": "char_a", "query": "猫"},
        ).json()
        assert any(m["id"] == old_cat_id for m in rec_after_undo["recalled"])

        # 3. Mention policies: tone_only (verbatim hidden from relevant_memories, mood hint in briefing)
        #    and avoid_unless_asked (blocked in normal chat)
        tone_mem = client.post(
            "/api/memories",
            json={
                "character_id": "char_a",
                "tier": "episodic",
                "content": "去年冬天失眠哭了一整晚的脆弱夜晚",
                "mention_policy": "tone_only",
                "importance": 0.85,
            },
        )
        assert tone_mem.status_code == 201
        tone_id = tone_mem.json()["id"]

        avoid_mem = client.post(
            "/api/memories",
            json={
                "character_id": "char_a",
                "tier": "episodic",
                "content": "失眠夜里提过的前任背叛伤疤往事",
                "mention_policy": "avoid_unless_asked",
                "importance": 0.9,
            },
        )
        assert avoid_mem.status_code == 201
        avoid_id = avoid_mem.json()["id"]

        rec_policy = client.post(
            "/api/memories/recall-test",
            json={"character_id": "char_a", "query": "最近又有点失眠夜晚好安静"},
        ).json()
        # avoid_unless_asked must be blocked and absent from prompt texts
        assert any(b["id"] == avoid_id and b["reason"] == "avoid_unless_asked" for b in rec_policy["blocked_candidates"])
        assert "前任背叛伤疤" not in rec_policy["relevant_memories_text"]
        assert "前任背叛伤疤" not in rec_policy["memory_briefing_text"]

        # tone_only verbatim content must NOT leak into relevant_memories_text; abstract cue goes to briefing
        assert "失眠哭了一整晚的脆弱夜晚" not in rec_policy["relevant_memories_text"]
        assert rec_policy["memory_briefing_text"].strip() != ""
        assert any(m["id"] == tone_id for m in rec_policy["recalled"]) or "语气" in rec_policy["memory_briefing_text"] or "分寸" in rec_policy["memory_briefing_text"] or "氛围" in rec_policy["memory_briefing_text"]


# ---------------------------------------------------------------------------
# 7. M3-08: Nightly Consolidation Protects imprint / pinned / durable / diary
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_m3_08_nightly_consolidation_protects_imprint_pinned_durable_and_other_char(tmp_path: Path) -> None:
    db, cfg = await _init_standalone_db(tmp_path)
    try:
        old_iso = (datetime.now(timezone.utc) - timedelta(days=45)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")

        async def _insert(
            cid: str,
            tier: str,
            durability: str,
            imprint_level: str,
            importance: float,
            content: str,
            *,
            topics: list[str] | None = None,
            diary_date: str | None = None,
            source_ids: list[int] | None = None,
        ) -> int:
            return await db.execute_write(
                """
                INSERT INTO memories (
                  character_id, tier, atom_type, durability, imprint_level, diary_date,
                  subject, polarity, content, evidence_excerpt, tokenized_content,
                  topics_json, importance, salience, reinforcement_count, mention_policy,
                  source_msg_ids_json, status, created_at, updated_at
                )
                VALUES (?, ?, 'episodic', ?, ?, ?,
                        '林游', 'affirm', ?, NULL, ?,
                        ?, ?, ?, 0, 'direct',
                        ?, 'active', ?, ?)
                """,
                (
                    cid,
                    tier,
                    durability,
                    imprint_level,
                    diary_date,
                    content,
                    tokenize_zh(content),
                    json.dumps(topics or [], ensure_ascii=False),
                    importance,
                    importance,
                    json.dumps(source_ids or []),
                    old_iso,
                    old_iso,
                ),
            )

        # 3 old mundane fragments for char_a (eligible for consolidation)
        f1 = await _insert("char_a", "episodic", "normal", "normal", 0.30, "早上随便吃了吐司配牛奶", topics=["早餐"], source_ids=[11])
        f2 = await _insert("char_a", "episodic", "short", "normal", 0.35, "早起烤了吐司喝了热牛奶", topics=["早餐"], source_ids=[12])
        f3 = await _insert("char_a", "atom", "ephemeral", "normal", 0.25, "早餐又吃了一片全麦吐司", topics=["早餐"], source_ids=[13])

        # Protected memories for char_a (MUST NEVER be archived/modified!)
        p_imprint = await _insert("char_a", "atom", "normal", "imprint", 0.30, "世界末日带橘子汽水去天台")
        p_pinned = await _insert("char_a", "pinned", "normal", "normal", 0.30, "置顶核心里程碑纪念日")
        p_durable = await _insert("char_a", "atom", "durable", "normal", 0.30, "林游长期对芒果严重过敏")
        p_diary = await _insert("char_a", "diary", "normal", "normal", 0.30, "今天很平静的一篇旧日记", diary_date="2026-10-15")

        # Old mundane fragments for char_b (MUST NEVER be touched when consolidating char_a!)
        b1 = await _insert("char_b", "episodic", "normal", "normal", 0.25, "晚星吃了牛角包", topics=["早餐"])
        b2 = await _insert("char_b", "episodic", "normal", "normal", 0.25, "晚星又买了牛角包", topics=["早餐"])

        llm = ScriptedLLMClient(
            [
                json.dumps(
                    {
                        "content": "那段时间我们经常早上一起吃烤吐司配热牛奶，是很平淡舒服的日常。",
                        "topics": ["早餐", "吐司"],
                        "importance": 0.42,
                    },
                    ensure_ascii=False,
                )
            ]
        )

        stats = await consolidate_old_memories(db, llm, "char_a")
        assert stats["clusters_consolidated"] == 1
        assert set(stats["archived_ids"]) == {f1, f2, f3}
        assert len(stats["created_ids"]) == 1

        # Verify fragments archived and new condensed memory has merged provenance
        for fid in (f1, f2, f3):
            row = await db.fetchone("SELECT status FROM memories WHERE id = ?", (fid,))
            assert row["status"] == "archived"

        condensed = await db.fetchone("SELECT * FROM memories WHERE id = ?", (stats["created_ids"][0],))
        assert condensed["status"] == "active"
        assert set(json.loads(condensed["source_msg_ids_json"])) == {11, 12, 13}

        # Verify ALL protected memories remain 100% untouched active
        for pid in (p_imprint, p_pinned, p_durable, p_diary):
            row = await db.fetchone("SELECT status FROM memories WHERE id = ?", (pid,))
            assert row["status"] == "active", f"Protected memory id={pid} was unexpectedly altered!"

        # Verify char_b's fragments remain 100% untouched active
        for bid in (b1, b2):
            row = await db.fetchone("SELECT status FROM memories WHERE id = ?", (bid,))
            assert row["status"] == "active"
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 8. REST summarize-now, filters, PUT FTS5 re-sync, shared-msg independent
#    buckets, cancel_pending_for_character, and cross-char curation guard
# ---------------------------------------------------------------------------


def test_rest_summarize_filters_put_fts_sync_and_cross_char_curation_guard(tmp_path: Path) -> None:
    emb_client = DeterministicEmbeddingClient(dim=8)
    llm = ScriptedLLMClient([])
    app = _build_memory_test_app(
        tmp_path / "extra_data",
        llm_client=llm,
        embedding_client=emb_client,
    )

    with TestClient(app) as client:
        _login(client)
        _seed_characters(client)

        container = app.state.container
        timeline = TimelineService(db=container.db, settings=container.settings)

        # Shared in-person message visible to BOTH char_a and char_b -> each summarizes independently
        asyncio.run(
            _append_msg(
                timeline,
                channel="in_person",
                room_key="room:home_living",
                visible_char_ids=["char_a", "char_b"],
                content="今晚客厅停电了，我们点蜡烛一起听雨声。",
            )
        )

        llm._responses.extend(
            [
                json.dumps(
                    {
                        "key_facts": [
                            {
                                "subject": "小晴",
                                "polarity": "affirm",
                                "content": "小晴视角：停电夜点蜡烛听雨声很温馨",
                                "importance": 0.75,
                            }
                        ]
                    },
                    ensure_ascii=False,
                ),
                json.dumps(
                    {
                        "key_facts": [
                            {
                                "subject": "晚星",
                                "polarity": "affirm",
                                "content": "晚星视角：停电夜在客厅点蜡烛听雨",
                                "importance": 0.75,
                            }
                        ]
                    },
                    ensure_ascii=False,
                ),
            ]
        )

        s_a = client.post("/api/memories/summarize-now", json={"character_id": "char_a", "force": True})
        assert s_a.status_code == 200 and s_a.json()["ok"] is True and s_a.json()["created_count"] == 1
        s_b = client.post("/api/memories/summarize-now", json={"character_id": "char_b", "force": True})
        assert s_b.status_code == 200 and s_b.json()["ok"] is True and s_b.json()["created_count"] == 1

        # Verify GET filters (tier / status / imprint_level) and PUT content re-syncing FTS5
        mem_a_id = s_a.json()["created_ids"][0]
        mem_b_id = s_b.json()["created_ids"][0]
        upd = client.put(
            f"/api/memories/{mem_a_id}?character_id=char_a",
            json={"character_id": "char_a", "content": "小晴视角：烛光听雨与薄荷茶香气", "tier": "pinned"},
        )
        assert upd.status_code == 200
        assert upd.json()["durability"] == "pinned"

        pinned_only = client.get("/api/memories?character_id=char_a&tier=pinned&status=active").json()["memories"]
        assert [m["id"] for m in pinned_only] == [mem_a_id]

        # FTS5 trigger updated -> recall finds the new phrase '薄荷茶香气'
        rec_mint = client.post(
            "/api/memories/recall-test",
            json={"character_id": "char_a", "query": "薄荷茶香气"},
        ).json()
        assert any(m["id"] == mem_a_id for m in rec_mint["recalled"])

        # Cross-character curation guard: if LLM hallucinates char_b's memory_id while curating char_a,
        # char_b's memory MUST remain untouched while char_a's add_pinned still works and can be undone!
        llm._responses.append(
            json.dumps(
                {
                    "should_mutate": True,
                    "summary": "尝试越权+合法置顶",
                    "operations": [
                        {"action": "set_policy", "target_memory_id": mem_b_id, "mention_policy": "avoid_unless_asked"},
                        {"action": "add_pinned", "new_content": "林游每天早上喝温水", "polarity": "affirm", "importance": 0.9},
                    ],
                },
                ensure_ascii=False,
            )
        )
        cur = asyncio.run(container.memory_summarizer.curate_from_correction("char_a", "记住我每天早上喝温水"))
        assert cur["ok"] is True and cur["mutated"] is True
        assert mem_b_id not in cur["updated_ids"]
        # char_b's memory policy is 100% unchanged!
        mem_b_after = client.get(f"/api/memories/{mem_b_id}?character_id=char_b").json()
        assert mem_b_after["mention_policy"] == "direct"

        # Undo removes the added pinned memory cleanly
        pinned_new_id = cur["created_ids"][0]
        undo_r = client.post(f"/api/memories/curate-undo/{cur['mutation_id']}")
        assert undo_r.status_code == 200 and undo_r.json()["undone"] is True
        assert client.get(f"/api/memories/{pinned_new_id}?character_id=char_a").status_code == 404


@pytest.mark.asyncio
async def test_m3_06b_cancel_pending_for_character_aborts_inflight_summary(tmp_path: Path) -> None:
    db, cfg = await _init_standalone_db(tmp_path)
    try:
        timeline = TimelineService(db=db, settings=cfg)
        retriever = MemoryRetriever(db=db, settings=cfg, embedding_client=DeterministicEmbeddingClient(dim=8))
        await _append_msg(timeline, visible_char_ids=["char_a"], content="取消信号测试暗号冥王星。")

        started = asyncio.Event()
        release = asyncio.Event()
        llm = ScriptedLLMClient(
            [json.dumps({"key_facts": [{"subject": "林游", "polarity": "affirm", "content": "暗号冥王星", "importance": 0.9}]}, ensure_ascii=False)],
            started_event=started,
            release_event=release,
        )
        summarizer = MemorySummarizer(db=db, settings=cfg, llm_client=llm, retriever=retriever)

        task = asyncio.create_task(summarizer.summarize_character_batch("char_a", force=True))
        await asyncio.wait_for(started.wait(), timeout=2.0)

        signalled = summarizer.cancel_pending_for_character("char_a")
        assert signalled == 1
        release.set()

        res = await asyncio.wait_for(task, timeout=2.0)
        assert res["ok"] is False
        assert res["aborted_reason"] == "cancelled"
        assert (await db.fetchone("SELECT COUNT(*) AS c FROM memories WHERE character_id = 'char_a'"))["c"] == 0
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_summarizer_and_curator_preserve_none_event_time_for_open_ended_planned(tmp_path: Path) -> None:
    """Open-ended planned facts must keep event_time=None (never stamped with base_local_date), while non-planned & dated plans keep dates."""
    db, cfg = await _init_standalone_db(tmp_path)
    try:
        timeline = TimelineService(db=db, settings=cfg)
        retriever = MemoryRetriever(db=db, settings=cfg, embedding_client=DeterministicEmbeddingClient(dim=16))

        await _append_msg(
            timeline,
            visible_char_ids=["char_a"],
            content="下次有空一起去海边看日落吧，顺便以后一起去灯塔听潮汐，另外约定2026-12-25去山顶看雪，我平时喜欢喝乌龙茶。",
        )

        summary_json = json.dumps(
            {
                "summary": "聊了几个未来的出游念头和喜欢的茶。",
                "self_experience": "记下了这些温柔的约定，等着下次一起实现。",
                "key_facts": [
                    {
                        "subject": "林游",
                        "polarity": "affirm",
                        "content": "下次有空一起去海边看日落",
                        "atom_type": "planned",
                        "importance": 0.8,
                        "event_time": None,
                        "topics": ["海边", "日落"],
                    },
                    {
                        "subject": "林游",
                        "polarity": "affirm",
                        "content": "下次一起去灯塔听潮汐",
                        "atom_type": None,
                        "importance": 0.75,
                        "event_time": None,
                        "topics": ["灯塔"],
                    },
                    {
                        "subject": "林游",
                        "polarity": "affirm",
                        "content": "约定2026-12-25去山顶看雪",
                        "atom_type": "planned",
                        "importance": 0.85,
                        "event_time": None,
                        "topics": ["看雪"],
                    },
                    {
                        "subject": "林游",
                        "polarity": "affirm",
                        "content": "林游平时喜欢喝乌龙茶",
                        "atom_type": "preference",
                        "importance": 0.7,
                        "event_time": None,
                        "topics": ["乌龙茶"],
                    },
                ],
                "entities_relations": [],
            },
            ensure_ascii=False,
        )

        fixed_now = datetime(2026, 12, 1, 6, 0, 0, tzinfo=timezone.utc)  # 2026-12-01 Asia/Shanghai
        llm = ScriptedLLMClient([summary_json])
        summarizer = MemorySummarizer(db=db, settings=cfg, llm_client=llm, retriever=retriever)

        res = await summarizer.summarize_character_batch("char_a", force=True, now=fixed_now)
        assert res["ok"] is True

        rows = await db.fetchall("SELECT * FROM memories WHERE character_id = 'char_a' ORDER BY id ASC")
        by_kw = {
            "海边": next(r for r in rows if "海边看日落" in r["content"] and r["tier"] == "atom"),
            "灯塔": next(r for r in rows if "灯塔听潮汐" in r["content"] and r["tier"] == "atom"),
            "看雪": next(r for r in rows if "山顶看雪" in r["content"] and r["tier"] == "atom"),
            "乌龙茶": next(r for r in rows if "乌龙茶" in r["content"] and r["tier"] == "atom"),
        }
        assert by_kw["海边"]["atom_type"] == "planned"
        assert by_kw["海边"]["event_time"] is None
        assert by_kw["灯塔"]["atom_type"] == "planned"
        assert by_kw["灯塔"]["event_time"] is None
        assert by_kw["看雪"]["atom_type"] == "planned"
        assert by_kw["看雪"]["event_time"] == "2026-12-25"
        assert by_kw["乌龙茶"]["atom_type"] == "preference"
        assert by_kw["乌龙茶"]["event_time"] == "2026-12-01"

        # Curator: supersede & add_pinned also keep event_time=None for open-ended planned, while setting date for dated/non-planned
        llm._responses.append(
            json.dumps(
                {
                    "should_mutate": True,
                    "summary": "更新并补充开放式与定日约定",
                    "operations": [
                        {
                            "action": "supersede",
                            "target_memory_id": int(by_kw["海边"]["id"]),
                            "new_content": "下次有空一起去海边看日落和晚霞",
                            "atom_type": "planned",
                            "polarity": "affirm",
                            "importance": 0.85,
                        },
                        {
                            "action": "add_pinned",
                            "new_content": "以后有空一起去天文台看星星",
                            "atom_type": "planned",
                            "polarity": "affirm",
                            "importance": 0.9,
                        },
                        {
                            "action": "add_pinned",
                            "new_content": "约定2026-12-30去温泉旅馆跨年",
                            "atom_type": "planned",
                            "polarity": "affirm",
                            "importance": 0.9,
                        },
                        {
                            "action": "add_pinned",
                            "new_content": "林游不爱吃苦瓜",
                            "atom_type": "preference",
                            "polarity": "negate",
                            "importance": 0.9,
                        },
                    ],
                },
                ensure_ascii=False,
            )
        )
        cur = await summarizer.curate_from_correction("char_a", "记住这些约定和忌口")
        assert cur["ok"] is True and cur["mutated"] is True and len(cur["created_ids"]) == 4

        curated_rows = await db.fetchall(
            f"SELECT * FROM memories WHERE id IN ({','.join('?' for _ in cur['created_ids'])})",
            tuple(cur["created_ids"]),
        )
        cur_map = {str(r["content"]): r for r in curated_rows}
        assert cur_map["下次有空一起去海边看日落和晚霞"]["event_time"] is None
        assert cur_map["以后有空一起去天文台看星星"]["event_time"] is None
        assert cur_map["约定2026-12-30去温泉旅馆跨年"]["event_time"] == "2026-12-30"
        assert cur_map["林游不爱吃苦瓜"]["event_time"] is not None
    finally:
        await db.close()


def test_memory_api_event_time_validation_and_normalization(tmp_path: Path) -> None:
    """POST /api/memories and PUT /api/memories/{id} validate & normalize event_time and reject malformed dates with 400 ERR_VALIDATION."""
    app = _build_memory_test_app(
        tmp_path / "event_time_api_data",
        llm_client=ScriptedLLMClient([]),
        embedding_client=DeterministicEmbeddingClient(dim=8),
    )

    with TestClient(app) as client:
        _login(client)
        _seed_characters(client)

        # 1. POST accepts valid YYYY-MM-DD, ISO datetime (Z and offset), and normalizes blank string to None
        r_date = client.post(
            "/api/memories",
            json={"character_id": "char_a", "content": "定日约定测试", "atom_type": "planned", "event_time": "2026-12-21"},
        )
        assert r_date.status_code == 201 and r_date.json()["event_time"] == "2026-12-21"
        mem_id = r_date.json()["id"]

        r_iso_z = client.post(
            "/api/memories",
            json={"character_id": "char_a", "content": "UTC时间约定测试", "event_time": "2026-12-20T18:00:00Z"},
        )
        assert r_iso_z.status_code == 201 and r_iso_z.json()["event_time"] == "2026-12-20T18:00:00Z"

        r_iso_off = client.post(
            "/api/memories",
            json={"character_id": "char_a", "content": "偏移时间测试", "event_time": "2026-12-21T02:00:00+08:00"},
        )
        assert r_iso_off.status_code == 201 and r_iso_off.json()["event_time"] == "2026-12-21T02:00:00+08:00"

        r_blank = client.post(
            "/api/memories",
            json={"character_id": "char_a", "content": "开放式约定留空测试", "atom_type": "planned", "event_time": "   "},
        )
        assert r_blank.status_code == 201 and r_blank.json()["event_time"] is None

        # 2. POST rejects invalid event_time with 400 ERR_VALIDATION
        for bad in ("2026/12/21", "2026-02-30", "昨天"):
            resp = client.post(
                "/api/memories",
                json={"character_id": "char_a", "content": "非法日期测试", "event_time": bad},
            )
            assert resp.status_code == 400, f"Expected 400 for event_time={bad!r}, got {resp.status_code}"
            assert resp.json()["error"]["code"] == "ERR_VALIDATION"

        # 3. PUT validates when event_time is provided, normalizes empty string to None, and rejects invalid formats
        u_iso = client.put(
            f"/api/memories/{mem_id}?character_id=char_a",
            json={"event_time": "2026-12-20T18:00:00Z"},
        )
        assert u_iso.status_code == 200 and u_iso.json()["event_time"] == "2026-12-20T18:00:00Z"

        u_clear = client.put(
            f"/api/memories/{mem_id}?character_id=char_a",
            json={"event_time": ""},
        )
        assert u_clear.status_code == 200 and u_clear.json()["event_time"] is None

        u_date = client.put(
            f"/api/memories/{mem_id}?character_id=char_a",
            json={"event_time": "2026-12-25"},
        )
        assert u_date.status_code == 200 and u_date.json()["event_time"] == "2026-12-25"

        for bad in ("2026/12/21", "2026-02-30", "昨天"):
            resp = client.put(
                f"/api/memories/{mem_id}?character_id=char_a",
                json={"event_time": bad},
            )
            assert resp.status_code == 400, f"Expected 400 on PUT for event_time={bad!r}, got {resp.status_code}"
            assert resp.json()["error"]["code"] == "ERR_VALIDATION"
            assert resp.json()["error"]["message"] == "日期标签格式无效，请使用 YYYY-MM-DD（例如 2026-12-21）"

        # 4. PUT omitting event_time preserves existing value without re-validating untouched legacy rows
        container = app.state.container
        asyncio.run(
            container.db.execute_write(
                "UPDATE memories SET event_time = '历史遗留文本' WHERE id = ? AND character_id = 'char_a'",
                (mem_id,),
            )
        )
        u_untouched = client.put(
            f"/api/memories/{mem_id}?character_id=char_a",
            json={"content": "仅修改正文不改日期标签"},
        )
        assert u_untouched.status_code == 200
        assert u_untouched.json()["event_time"] == "历史遗留文本"

