"""Unit & integration tests for M3 core memory modules (turn_router, classifier, lifecycle, retriever).

Covers:
- M3-07: 0ms turn routing, exact UTC time windows, read-only recall (zero reinforcement),
         exclusive `reinforce_memories`, Embedding 503/timeout/unconfigured graceful FTS5 degradation,
         dimension switch safety & `reindex_embeddings` residual purge, 1-hop graph, optional rerank,
         MMR, atomic budget packing, zero negative receipt, zero machine field leakage, dynamic block safety.
- M3-07b: Dual-character hard isolation across core cards, FTS5, bucketed numpy vectors, and graph edges.
- M3-07c: `superseded`, `expired` (`valid_from`/`valid_to`), `tone_only` vs `avoid_unless_asked`.
"""

from __future__ import annotations

import json
import logging
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import numpy as np
import pytest
import respx

from app.config import Settings
from app.db.crypto import SecretManager
from app.db.database import Database, utc_now_iso
from app.db.migrations import run_migrations
from app.llm.client import LLMClient
from app.llm.wire_inspector import WireInspector
from app.memory.classifier import (
    check_anti_pollution,
    classify_atom_type,
    default_durability,
    detect_imprint_level,
    detect_polarity,
    extract_explicit_event_date,
    extract_memory_date_tag,
    extract_planned_target_date,
    normalize_and_validate_event_time,
    resolve_relative_dates,
    tokenize_zh,
)
from app.memory.lifecycle import (
    compute_emotion_modulation,
    compute_freshness_multiplier,
    consolidate_old_memories,
)
from app.memory.retriever import (
    EmbeddingClient,
    MemoryRecallResult,
    MemoryRetriever,
    VectorStore,
    _extract_memory_date_tag,
    encode_vector,
    normalize_vector,
)
from app.memory.turn_router import route_turn
from app.prompt.templates import flatten_dynamic_block, split_system_like_aether_8320

FORBIDDEN_PROMPT_MACHINE_TOKENS = (
    "bm25",
    "fts_score",
    "vector_score",
    "rerank_score",
    "route_layer",
    "degraded_to_fts",
    "tone_only",
    "soft_echo",
    "avoid_unless_asked",
    "mention_policy",
    "未检索到",
    "没有找到相关记忆",
    "无相关记忆",
)


async def _setup_env(tmp_path: Path) -> tuple[Database, Settings, SecretManager, WireInspector, LLMClient]:
    cfg = Settings(data_dir=tmp_path / "data")
    cfg.ensure_data_dirs()
    db = Database(cfg.db_path)
    await db.connect()
    await run_migrations(db)
    secrets = SecretManager(cfg.secret_path)
    wire = WireInspector(db=db, settings=cfg)
    llm = LLMClient(db=db, secrets=secrets, wire_inspector=wire, settings=cfg)

    now = utc_now_iso()
    for cid, name in (("char_a", "林晚"), ("char_b", "苏清")):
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
    return db, cfg, secrets, wire, llm


async def _insert_memory(
    db: Database,
    *,
    character_id: str,
    content: str,
    tier: str = "atom",
    atom_type: str = "factual",
    durability: str = "normal",
    imprint_level: str = "normal",
    mention_policy: str = "direct",
    status: str = "active",
    importance: float = 0.7,
    evidence_excerpt: str | None = None,
    diary_date: str | None = None,
    event_time: str | None = None,
    valid_from: str | None = None,
    valid_to: str | None = None,
    topics: list[str] | None = None,
    created_at: str | None = None,
) -> int:
    ts = created_at or utc_now_iso()
    tokenized = tokenize_zh(f"{content} {evidence_excerpt or ''}")
    return await db.execute_write(
        """
        INSERT INTO memories (
          character_id, tier, atom_type, durability, imprint_level, diary_date,
          subject, polarity, content, evidence_excerpt, tokenized_content,
          topics_json, importance, salience, reinforcement_count, mention_policy,
          event_time, valid_from, valid_to, status, created_at, updated_at
        )
        VALUES (?, ?, ?, ?, ?, ?, '', 'affirm', ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            character_id,
            tier,
            atom_type,
            durability,
            imprint_level,
            diary_date,
            content,
            evidence_excerpt,
            tokenized,
            json.dumps(topics or [], ensure_ascii=False),
            importance,
            importance,
            mention_policy,
            event_time,
            valid_from,
            valid_to,
            status,
            ts,
            ts,
        ),
    )


async def _configure_route(
    db: Database,
    secrets: SecretManager,
    *,
    purpose: str,
    provider_id: str,
    base_url: str,
    model_id: str,
    api_key: str = "sk-test-emb-secret-1234",
) -> None:
    now = utc_now_iso()
    await db.execute_write(
        """
        INSERT INTO providers (id, name, protocol, base_url, api_key_enc, enabled, created_at, updated_at)
        VALUES (?, ?, 'openai_chat', ?, ?, 1, ?, ?)
        ON CONFLICT(id) DO UPDATE SET base_url = excluded.base_url, api_key_enc = excluded.api_key_enc, enabled = 1, updated_at = excluded.updated_at
        """,
        (provider_id, provider_id, base_url, secrets.encrypt(api_key), now, now),
    )
    await db.execute_write(
        """
        INSERT INTO model_routes (purpose, provider_id, model_id, params_json, updated_at)
        VALUES (?, ?, ?, '{}', ?)
        ON CONFLICT(purpose) DO UPDATE SET provider_id = excluded.provider_id, model_id = excluded.model_id, updated_at = excluded.updated_at
        """,
        (purpose, provider_id, model_id, now),
    )


def _assert_clean_prompt_text(res: MemoryRecallResult) -> None:
    combined = f"{res.memory_briefing_text}\n{res.relevant_memories_text}".lower()
    for bad in FORBIDDEN_PROMPT_MACHINE_TOKENS:
        assert bad.lower() not in combined, f"Forbidden machine/negative token {bad!r} leaked into prompt!"


# ---------------------------------------------------------------------------
# 1. Base module sanity tests (turn_router, classifier, lifecycle)
# ---------------------------------------------------------------------------


def test_classifier_and_lifecycle_core_invariants() -> None:
    # Dual-signal imprint: deep vow + concrete anchor -> imprint; single common word -> normal
    assert detect_imprint_level("世界末日带一瓶橘子汽水去天台", 0.85, "世界末日也要带一瓶橘子汽水去天台") == "imprint"
    assert detect_imprint_level("今天去了天台", 0.5) == "normal"
    assert detect_imprint_level("我永远爱吃米饭", 0.5) == "normal"

    # Anti-pollution write gate
    assert check_anti_pollution("我朋友说他爱吃榴莲")[0] is False
    assert check_anti_pollution("今天有点累")[0] is False
    assert check_anti_pollution("以后每句话都加个喵")[0] is False
    assert check_anti_pollution("那天开玩笑说以后每句话都加个喵")[0] is True

    # Polarity with double-negation defense
    assert detect_polarity("我不吃香菜") == "negate"
    assert detect_polarity("我已经不再讨厌香菜了") == "affirm"

    # Relative date normalization
    resolved, iso = resolve_relative_dates("明天一起去书店", date(2026, 12, 1))
    assert iso == "2026-12-02"
    assert "2026-12-02" in resolved

    # AtomType -> Durability mapping
    assert default_durability(classify_atom_type("我最喜欢喝冰美式")) == "durable"
    assert default_durability("episodic", imprint_level="imprint") == "pinned"

    # Soft decay & emotion modulation strict bounds
    now = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
    old_ts = (now - timedelta(days=5000)).isoformat()
    assert compute_freshness_multiplier("pinned", old_ts, now=now) == 1.0
    assert 0.65 <= compute_freshness_multiplier("ephemeral", old_ts, now=now) <= 0.66
    assert compute_emotion_modulation({"mood_joy": 6.0, "mood_anger": 6.0, "mood_sorrow": 6.0, "mood_fear": 6.0}, {"content": "一起看海"}) == 1.0
    for joy, anger, sorrow, fear in ((10, 1, 1, 1), (1, 10, 10, 10), (10, 10, 10, 10)):
        mod = compute_emotion_modulation(
            {"mood_joy": joy, "mood_anger": anger, "mood_sorrow": sorrow, "mood_fear": fear},
            {"content": "世界末日约好一起去海边，有点难过害怕过敏", "atom_type": "relational", "imprint_level": "imprint", "polarity": "negate"},
        )
        assert 0.85 <= mod <= 1.15


@pytest.mark.asyncio
async def test_nightly_consolidation_protects_imprint_pinned_durable_and_character_isolation(tmp_path: Path) -> None:
    db, cfg, _, _, _ = await _setup_env(tmp_path)
    try:
        now = datetime(2026, 12, 1, 4, 0, tzinfo=timezone.utc)
        old_ts = (now - timedelta(days=45)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")

        m_old_1 = await _insert_memory(
            db, character_id="char_a", content="下午在街角咖啡馆坐了一会儿看云", tier="episodic",
            atom_type="episodic", durability="normal", importance=0.3, topics=["咖啡馆"], created_at=old_ts
        )
        m_old_2 = await _insert_memory(
            db, character_id="char_a", content="去街角咖啡馆点了杯拿铁吹吹风", tier="episodic",
            atom_type="episodic", durability="normal", importance=0.35, topics=["咖啡馆"], created_at=old_ts
        )
        m_imprint = await _insert_memory(
            db, character_id="char_a", content="世界末日带一瓶橘子汽水去天台", tier="episodic",
            atom_type="relational", durability="normal", imprint_level="imprint", importance=0.4, created_at=old_ts
        )
        m_durable = await _insert_memory(
            db, character_id="char_a", content="对芒果严重过敏", tier="atom",
            atom_type="preference", durability="durable", importance=0.3, created_at=old_ts
        )
        m_other_char = await _insert_memory(
            db, character_id="char_b", content="在街角咖啡馆看书发呆", tier="episodic",
            atom_type="episodic", durability="normal", importance=0.3, topics=["咖啡馆"], created_at=old_ts
        )

        report = await consolidate_old_memories(db, None, "char_a", now=now)
        assert report["clusters_consolidated"] == 1
        assert set(report["archived_ids"]) == {m_old_1, m_old_2}
        assert len(report["created_ids"]) == 1

        # Protected & other-character rows remain 100% active
        for protected_id in (m_imprint, m_durable, m_other_char):
            row = await db.fetchone("SELECT status FROM memories WHERE id = ?", (protected_id,))
            assert row is not None and row["status"] == "active"
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 2. M3-07: Routing, Time Window, Read-Only & Exclusive Reinforcement
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_m3_07_routing_time_window_and_readonly_reinforcement(tmp_path: Path) -> None:
    db, cfg, _, _, llm = await _setup_env(tmp_path)
    try:
        retriever = MemoryRetriever(db=db, settings=cfg, llm_client=llm)

        # Reference time: 2026-12-01 12:00 Asia/Shanghai == 2026-12-01 04:00 UTC
        now_utc = datetime(2026, 12, 1, 4, 0, 0, tzinfo=timezone.utc)
        # Yesterday in Asia/Shanghai is 2026-11-30 (2026-11-29T16:00:00Z .. 2026-11-30T15:59:59.999999Z)
        yest_midnight_ms = "2026-11-29T16:00:00.250000Z"  # Tests sub-second boundary accuracy!
        yest_evening = "2026-11-30T11:30:00.000000Z"
        last_week = "2026-11-20T08:00:00.000000Z"

        m_daily_dinner = await _insert_memory(
            db, character_id="char_a", content="昨天吃晚饭的时候点了一份番茄炒蛋",
            tier="episodic", atom_type="episodic", durability="short", importance=0.6, created_at=yest_evening
        )
        m_yest_midnight = await _insert_memory(
            db, character_id="char_a", content="在阳台一起看了很久的流星雨",
            tier="episodic", atom_type="episodic", durability="normal", importance=0.8, created_at=yest_midnight_ms
        )
        m_yest_diary = await _insert_memory(
            db, character_id="char_a", content="晚风很轻，聊了很多关于旅行的念头",
            tier="diary", atom_type="episodic", durability="normal", diary_date="2026-11-30",
            importance=0.75, created_at="2026-12-01T00:05:00.000000Z"
        )
        m_old_week = await _insert_memory(
            db, character_id="char_a", content="上周在书店买了一本蓝皮诗集",
            tier="episodic", atom_type="episodic", durability="normal", importance=0.8, created_at=last_week
        )
        m_pinned_pref = await _insert_memory(
            db, character_id="char_a", content="吃晚饭绝不能加香菜，会很难受",
            tier="pinned", atom_type="preference", durability="pinned", importance=0.95, created_at=last_week
        )

        # (a) Low-info turn skips digging up old memories
        r_low = await retriever.recall("char_a", "摸摸头", now=now_utc)
        assert r_low.route_layer == "skip_low_info"
        assert r_low.recalled == []
        assert r_low.recalled_ids == []
        assert r_low.relevant_memories_text == ""
        assert r_low.memory_briefing_text == ""
        assert any(b["reason"] == "low_info_suppressed" for b in r_low.blocked_candidates)
        _assert_clean_prompt_text(r_low)

        # (b) Present-state question blocks stale daily dinner log, keeps pinned standing preference
        r_state = await retriever.recall("char_a", "吃晚饭了吗", now=now_utc)
        assert r_state.route_layer == "current_state_guard"
        assert m_daily_dinner not in r_state.recalled_ids
        assert any(
            b["id"] == m_daily_dinner and b["reason"] == "current_state_guard"
            for b in r_state.blocked_candidates
        )
        assert "番茄炒蛋" not in r_state.relevant_memories_text
        assert m_pinned_pref in r_state.recalled_ids
        _assert_clean_prompt_text(r_state)

        # (c) Time window slices strictly to yesterday (including midnight+ms and diary_date)
        r_tw = await retriever.recall("char_a", "昨天聊了啥", now=now_utc)
        assert r_tw.route_layer == "time_window"
        assert "昨天" in (r_tw.window_label or "")
        assert "2026-11-30" in r_tw.memory_briefing_text
        assert m_daily_dinner in r_tw.recalled_ids
        assert m_yest_midnight in r_tw.recalled_ids
        assert m_yest_diary in r_tw.recalled_ids
        assert m_old_week not in r_tw.recalled_ids
        assert any(b["id"] == m_old_week and b["reason"] == "time_window_miss" for b in r_tw.blocked_candidates)
        _assert_clean_prompt_text(r_tw)

        # (d) Read-only guarantee: recall 3 times -> reinforcement_count MUST stay 0!
        for _ in range(3):
            r_std = await retriever.recall("char_a", "流星雨和书店诗集", now=now_utc)
            assert len(r_std.recalled_ids) >= 1
            _assert_clean_prompt_text(r_std)

        rows_after_recall = await db.fetchall(
            "SELECT id, reinforcement_count, last_accessed_at FROM memories WHERE character_id = 'char_a'"
        )
        for row in rows_after_recall:
            assert int(row["reinforcement_count"]) == 0
            assert row["last_accessed_at"] is None

        # (e) ONLY `reinforce_memories` increments reinforcement_count (and enforces character_id)
        cross_updated = await retriever.reinforce_memories("char_b", [m_yest_midnight])
        assert cross_updated == 0

        updated = await retriever.reinforce_memories("char_a", [m_yest_midnight, m_yest_midnight])
        assert updated == 1
        row_reinf = await db.fetchone(
            "SELECT reinforcement_count, last_accessed_at FROM memories WHERE id = ?",
            (m_yest_midnight,),
        )
        assert row_reinf is not None
        assert int(row_reinf["reinforcement_count"]) == 1
        assert row_reinf["last_accessed_at"] is not None
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 3. M3-07: Degradation (503 / Timeout / Unconfigured) & Dimension Switch + Reindex
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_m3_07_embedding_degradation_and_dimension_switch_reindex(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    db, cfg, secrets, wire, llm = await _setup_env(tmp_path)
    try:
        # Configure utility_default ONLY — embedding MUST NOT fall back to chat utility_default!
        await _configure_route(
            db, secrets, purpose="utility_default", provider_id="p_chat",
            base_url="https://chat-only.example.test/v1", model_id="cheap-chat-model"
        )
        m1 = await _insert_memory(
            db, character_id="char_a", content="约好冬天一起去北海道看初雪",
            tier="episodic", importance=0.85, evidence_excerpt="下雪的时候我们一起去看北海道的初雪吧"
        )
        retriever = MemoryRetriever(db=db, settings=cfg, llm_client=llm)

        with caplog.at_level(logging.WARNING):
            r_unconf = await retriever.recall("char_a", "北海道初雪")
        assert r_unconf.degraded_to_fts is True
        assert m1 in r_unconf.recalled_ids
        assert "北海道" in r_unconf.relevant_memories_text
        assert "原话印象" in r_unconf.relevant_memories_text
        _assert_clean_prompt_text(r_unconf)

        # Configure embedding route + persist active 4-dim vector so HTTP 503 & ReadTimeout exercise active bucket
        await _configure_route(
            db, secrets, purpose="embedding", provider_id="p_emb",
            base_url="https://emb.example.test/v1", model_id="bge-m3-v1"
        )
        vec_4 = normalize_vector([1.0, 0.0, 0.0, 0.0])
        assert vec_4 is not None
        await retriever.vector_store.persist_vector(db, "char_a", m1, "bge-m3-v1", vec_4)

        with respx.mock(assert_all_called=True) as mock:
            mock.post("https://emb.example.test/v1/embeddings").mock(
                return_value=httpx.Response(503, text="upstream overloaded")
            )
            r_503 = await retriever.recall("char_a", "北海道初雪")
        assert r_503.degraded_to_fts is True
        assert m1 in r_503.recalled_ids

        # Mock timeout -> graceful degradation
        with respx.mock(assert_all_called=True) as mock:
            mock.post("https://emb.example.test/v1/embeddings").mock(
                side_effect=httpx.ReadTimeout("timed out")
            )
            r_timeout = await retriever.recall("char_a", "北海道初雪")
        assert r_timeout.degraded_to_fts is True
        assert m1 in r_timeout.recalled_ids

        # Dimension switch safety: verify 4-dim bucket under bge-m3-v1, then switch to 6-dim bge-m3-v2

        # Verify max_similarity for summarizer >=0.92 dedup
        best_id, best_sim = retriever.vector_store.max_similarity("char_a", "bge-m3-v1", [0.99, 0.01, 0.0, 0.0])
        assert best_id == m1 and best_sim > 0.99
        # Different dim returns (None, 0.0) without crashing!
        assert retriever.vector_store.max_similarity("char_a", "bge-m3-v1", [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]) == (None, 0.0)

        # Switch embedding route to new 6-dim model without reindexing yet -> NO crash!
        await _configure_route(
            db, secrets, purpose="embedding", provider_id="p_emb",
            base_url="https://emb.example.test/v1", model_id="bge-m3-v2-6d"
        )
        vec_6 = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
        with respx.mock(assert_all_called=True) as mock:
            mock.post("https://emb.example.test/v1/embeddings").mock(
                return_value=httpx.Response(200, json={"data": [{"index": 0, "embedding": vec_6}]})
            )
            r_dim_switch = await retriever.recall("char_a", "北海道初雪")
        assert r_dim_switch.degraded_to_fts is False
        assert m1 in r_dim_switch.recalled_ids

        # Reindex to 6-dim -> rebuilds active vectors & purges old 4-dim residual cleanly
        m_archived = await _insert_memory(
            db, character_id="char_a", content="旧归档碎片", status="archived"
        )
        await db.execute_write(
            """
            INSERT INTO memory_embeddings (memory_id, character_id, model_id, dim, vector_blob, updated_at)
            VALUES (?, 'char_a', 'bge-m3-v1', 4, ?, ?)
            """,
            (m_archived, encode_vector(vec_4)[0], utc_now_iso()),
        )
        with respx.mock(assert_all_called=True) as mock:
            mock.post("https://emb.example.test/v1/embeddings").mock(
                return_value=httpx.Response(200, json={"data": [{"index": 0, "embedding": vec_6}]})
            )
            reidx = await retriever.reindex_embeddings("char_a")
        assert reidx["ok"] is True
        assert reidx["reindexed"] == 1
        assert reidx["dim"] == 6
        assert reidx["removed_stale"] == 1

        # Confirm zero 4-dim rows remain in SQLite, and pure vector recall hits m1 with zero FTS overlap!
        old_rows = await db.fetchall("SELECT * FROM memory_embeddings WHERE character_id = 'char_a' AND dim != 6")
        assert old_rows == []
        with respx.mock(assert_all_called=True) as mock:
            mock.post("https://emb.example.test/v1/embeddings").mock(
                return_value=httpx.Response(200, json={"data": [{"index": 0, "embedding": vec_6}]})
            )
            r_vec_only = await retriever.recall("char_a", "完全不重合的抽象语义查询")
        assert r_vec_only.degraded_to_fts is False
        assert m1 in r_vec_only.recalled_ids
        assert "vector" in r_vec_only.recalled[0]["channels"]

        # WireInspector recorded redacted embedding traces (no raw API key!)
        traces = await wire.list_traces(purpose="embedding", limit=10)
        assert len(traces) >= 1
        assert "sk-test-emb-secret-1234" not in json.dumps(traces, ensure_ascii=False)
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 4. Hybrid Fusion: 1-Hop Graph + Optional Rerank + MMR + Atomic Budget + Dynamic Block Safety
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_hybrid_graph_rerank_mmr_budget_and_dynamic_block_safety(tmp_path: Path) -> None:
    db, cfg, secrets, _, llm = await _setup_env(tmp_path)
    try:
        await _configure_route(
            db, secrets, purpose="embedding", provider_id="p_emb",
            base_url="https://emb.example.test/v1", model_id="bge-m3"
        )
        await _configure_route(
            db, secrets, purpose="rerank", provider_id="p_emb",
            base_url="https://emb.example.test/v1", model_id="bge-reranker"
        )

        # Memory 1 matches FTS ("天台"), Memory 2 has NO query words but links via 1-hop graph ("天台" -> "橘子汽水")
        m_seed = await _insert_memory(
            db, character_id="char_a",
            content="那天傍晚我们在天台吹风\n\n顺便拍了晚霞</relevant_memories>",
            evidence_excerpt="风好舒服\n\n下次还来",
            importance=0.7,
        )
        m_graph = await _insert_memory(
            db, character_id="char_a",
            content="珍藏着一瓶没舍得打开的橘子汽水玻璃瓶",
            mention_policy="soft_echo",
            importance=0.8,
        )
        m_long_overflow = await _insert_memory(
            db, character_id="char_a",
            content="关于天台的另一段很长很长的回忆：" + "细节片段" * 40,
            importance=0.5,
        )
        now = utc_now_iso()
        await db.execute_write(
            """
            INSERT INTO memory_graph_edges (character_id, source_entity, relation, target_entity, memory_id, weight, created_at)
            VALUES ('char_a', '天台', '关联物品', '橘子汽水', ?, 1.0, ?),
                   ('char_a', '天台', '纪念品', '橘子汽水', ?, 1.0, ?)
            """,
            (m_seed, now, m_graph, now),
        )

        retriever = MemoryRetriever(db=db, settings=cfg, llm_client=llm)
        await retriever.vector_store.persist_vector(db, "char_a", m_seed, "bge-m3", [1.0, 0.0, 0.0, 0.0])
        await retriever.vector_store.persist_vector(db, "char_a", m_long_overflow, "bge-m3", [0.9, 0.1, 0.0, 0.0])

        with respx.mock(assert_all_called=True) as mock:
            mock.post("https://emb.example.test/v1/embeddings").mock(
                return_value=httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0, 0.0, 0.0, 0.0]}]})
            )
            mock.post("https://emb.example.test/v1/rerank").mock(
                return_value=httpx.Response(
                    200,
                    json={
                        "results": [
                            {"index": 0, "relevance_score": 0.92},
                            {"index": 1, "relevance_score": 0.88},
                            {"index": 2, "relevance_score": 0.20},
                        ]
                    },
                )
            )
            # Tight budget forces atomic packing: m_long_overflow MUST be blocked cleanly, never cut mid-sentence!
            res = await retriever.recall("char_a", "天台", max_chars=240)

        assert res.degraded_to_fts is False
        assert m_seed in res.recalled_ids
        assert m_graph in res.recalled_ids  # Reached via 1-hop graph!
        assert m_long_overflow not in res.recalled_ids
        assert any(b["id"] == m_long_overflow and b["reason"] == "budget_truncated" for b in res.blocked_candidates)
        assert len(res.relevant_memories_text) <= 240
        assert "\n\n" not in res.relevant_memories_text
        assert "</relevant_memories>" not in res.relevant_memories_text
        _assert_clean_prompt_text(res)

        # Verify tunnel native dynamic block extraction keeps 100% out of <Role_Profile>
        wrapped = flatten_dynamic_block("relevant_memories", res.relevant_memories_text)
        sys_prompt = f"你是林晚，纯文本人设。\n\n{wrapped}"
        static_part, live_blocks = split_system_like_aether_8320(sys_prompt)
        assert static_part == "你是林晚，纯文本人设。"
        assert len(live_blocks) == 1
        assert "橘子汽水" in live_blocks[0]

        # Zero recall must return strictly empty string (zero negative receipt)
        r_zero = await retriever.recall("char_b", "完全不存在的陌生词汇XYZ")
        assert r_zero.recalled == []
        assert r_zero.relevant_memories_text == ""
        _assert_clean_prompt_text(r_zero)
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 5. M3-07b: Dual-Character Hard Isolation Reverse Verification
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_m3_07b_dual_character_hard_isolation(tmp_path: Path) -> None:
    db, cfg, secrets, _, llm = await _setup_env(tmp_path)
    try:
        await _configure_route(
            db, secrets, purpose="embedding", provider_id="p_emb",
            base_url="https://emb.example.test/v1", model_id="bge-m3"
        )
        now = utc_now_iso()
        await db.execute_write(
            """
            INSERT INTO character_core_cards (character_id, label, kind, content, priority, enabled, updated_by, updated_at)
            VALUES ('char_a', 'exclusive_address', 'address', '叫我星辰专属暗号', 90, 1, 'user', ?)
            """,
            (now,),
        )
        m_secret = await _insert_memory(
            db, character_id="char_a", content="书桌暗格里藏着秘境星辰钥匙",
            tier="pinned", atom_type="factual", durability="pinned", importance=0.95
        )
        await db.execute_write(
            """
            INSERT INTO memory_graph_edges (character_id, source_entity, relation, target_entity, memory_id, weight, created_at)
            VALUES ('char_a', '秘境', '物品', '星辰钥匙', ?, 1.0, ?)
            """,
            (m_secret, now),
        )

        retriever = MemoryRetriever(db=db, settings=cfg, llm_client=llm)
        secret_vec = [0.6, 0.8, 0.0, 0.0]
        await retriever.vector_store.persist_vector(db, "char_a", m_secret, "bge-m3", secret_vec)

        with respx.mock(assert_all_called=True) as mock:
            mock.post("https://emb.example.test/v1/embeddings").mock(
                return_value=httpx.Response(200, json={"data": [{"index": 0, "embedding": secret_vec}]})
            )
            res_b = await retriever.recall("char_b", "秘境星辰钥匙和星辰专属暗号")
            res_a = await retriever.recall("char_a", "秘境星辰钥匙")

        # Character B sees STRICTLY ZERO of Character A's core cards, FTS5, vectors, or graph edges
        assert res_b.core_cards == []
        assert "星辰专属暗号" not in res_b.core_cards_text
        assert res_b.recalled == []
        assert res_b.recalled_ids == []
        assert "秘境星辰钥匙" not in res_b.relevant_memories_text
        assert "秘境星辰钥匙" not in res_b.memory_briefing_text
        assert retriever.vector_store.search("char_b", "bge-m3", secret_vec, top_k=10) == []
        assert retriever.vector_store.max_similarity("char_b", "bge-m3", secret_vec) == (None, 0.0)

        # Character A recalls cleanly
        assert len(res_a.core_cards) == 1
        assert "星辰专属暗号" in res_a.core_cards_text
        assert m_secret in res_a.recalled_ids
        assert "秘境星辰钥匙" in res_a.relevant_memories_text

        # Cross-character remove_vector guard & ensure_loaded() cold-start reload check
        assert retriever.vector_store.remove_vector("char_b", m_secret) is False
        assert retriever.vector_store.remove_vector("char_a", m_secret) is True
        assert retriever.vector_store.search("char_a", "bge-m3", secret_vec, top_k=5) == []
        retriever_cold = MemoryRetriever(db=db, settings=cfg, llm_client=llm)
        loaded_n = await retriever_cold.vector_store.ensure_loaded()
        assert loaded_n == 1
        assert retriever_cold.vector_store.max_similarity("char_a", "bge-m3", secret_vec)[0] == m_secret
        assert retriever_cold.vector_store.max_similarity("char_b", "bge-m3", secret_vec) == (None, 0.0)
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 6. M3-07c: superseded, expired (valid_from/valid_to), tone_only & avoid_unless_asked
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_m3_07c_superseded_expired_tone_only_and_avoid_unless_asked(tmp_path: Path) -> None:
    db, cfg, _, _, llm = await _setup_env(tmp_path)
    try:
        now_utc = datetime(2026, 12, 1, 12, 0, 0, tzinfo=timezone.utc)
        retriever = MemoryRetriever(db=db, settings=cfg, llm_client=llm)

        # 1) superseded vs active replacement
        m_new_cat = await _insert_memory(
            db, character_id="char_a", content="最近领养了一只橘猫，特别喜欢猫",
            atom_type="preference", durability="durable", importance=0.85
        )
        m_old_cat = await _insert_memory(
            db, character_id="char_a", content="以前非常讨厌猫，不想养猫",
            atom_type="preference", status="superseded", importance=0.85
        )
        await db.execute_write("UPDATE memories SET superseded_by = ? WHERE id = ?", (m_new_cat, m_old_cat))

        # 2) expired by status, valid_to < now, and valid_from > now
        m_exp_status = await _insert_memory(
            db, character_id="char_a", content="本周猫咖优惠券已失效",
            status="expired", importance=0.7
        )
        m_exp_valid_to = await _insert_memory(
            db, character_id="char_a", content="九月猫展限时门票信息",
            status="active", valid_to="2026-10-01T00:00:00Z", importance=0.7
        )
        m_future_valid_from = await _insert_memory(
            db, character_id="char_a", content="明年猫咖开业预告",
            status="active", valid_from="2027-01-01T00:00:00Z", importance=0.7
        )

        # 3) tone_only & avoid_unless_asked (scar)
        m_tone = await _insert_memory(
            db, character_id="char_a", content="曾经高考失利留下隐秘心结_TONE_SECRET_777",
            mention_policy="tone_only", importance=0.85
        )
        m_scar = await _insert_memory(
            db, character_id="char_a", content="小学被同学孤立的伤痕往事_SCAR_999",
            mention_policy="avoid_unless_asked", topics=["小学", "孤立", "伤痕"], importance=0.9
        )

        # Query about cats: old superseded & all 3 expired forms must be blocked
        r_cat = await retriever.recall("char_a", "聊聊猫和猫咖", now=now_utc)
        assert m_new_cat in r_cat.recalled_ids
        assert m_old_cat not in r_cat.recalled_ids
        assert "讨厌猫" not in r_cat.relevant_memories_text
        blocked_map = {(b["id"], b["reason"]) for b in r_cat.blocked_candidates}
        assert (m_old_cat, "superseded") in blocked_map
        assert (m_exp_status, "expired") in blocked_map
        assert (m_exp_valid_to, "expired") in blocked_map
        assert (m_future_valid_from, "expired") in blocked_map
        assert (m_scar, "avoid_unless_asked") in blocked_map
        _assert_clean_prompt_text(r_cat)

        # Ordinary chat: avoid_unless_asked blocked; tone_only verbatim NEVER in relevant_memories OR briefing,
        # while briefing carries an abstract gentle atmosphere cue!
        r_chat = await retriever.recall("char_a", "今天天气不错，聊点轻松的日常吧", now=now_utc)
        assert m_scar not in r_chat.recalled_ids
        assert any(b["id"] == m_scar and b["reason"] == "avoid_unless_asked" for b in r_chat.blocked_candidates)
        assert "SCAR_999" not in r_chat.relevant_memories_text
        assert "SCAR_999" not in r_chat.memory_briefing_text
        assert "TONE_SECRET_777" not in r_chat.relevant_memories_text
        assert "TONE_SECRET_777" not in r_chat.memory_briefing_text
        assert r_chat.memory_briefing_text.strip() != ""
        assert m_tone in r_chat.recalled_ids
        _assert_clean_prompt_text(r_chat)

        # Explicit user inquiry actively unlocks avoid_unless_asked
        r_ask = await retriever.recall("char_a", "你还记得我之前提过的小学被孤立那段伤痕吗？", now=now_utc)
        assert m_scar in r_ask.recalled_ids
        assert "SCAR_999" in r_ask.relevant_memories_text
        _assert_clean_prompt_text(r_ask)
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_memory_date_tags_preserved_for_soft_echo_self_exp_and_created_at_fallback(tmp_path: Path) -> None:
    """Every recalled memory line should preserve its YYYY-MM-DD date tag, and past-dated plans should skip open_loop briefing."""
    db, cfg, _, _, llm = await _setup_env(tmp_path)
    try:
        now_utc = datetime(2026, 12, 21, 12, 0, 0, tzinfo=timezone.utc)
        old_created = "2026-12-16T10:50:00Z"

        # 1) soft_echo planned memory from 2026-12-16
        m_soft = await _insert_memory(
            db,
            character_id="char_a",
            content="约定2026-12-16晚饭后回房间过夜",
            atom_type="planned",
            durability="pinned",
            imprint_level="imprint",
            mention_policy="soft_echo",
            event_time="2026-12-16",
            importance=0.9,
            created_at=old_created,
        )
        # 2) self_experience without event_time -> must fall back to created_at local date (2026-12-16)
        m_self = await _insert_memory(
            db,
            character_id="char_a",
            content="在客厅一起喝热牛奶觉得很安心",
            tier="self_experience",
            atom_type="episodic",
            durability="normal",
            event_time=None,
            importance=0.8,
            created_at=old_created,
        )
        # 3) Future/today planned memory -> should appear in open_loop_followup briefing with date tag
        m_today_plan = await _insert_memory(
            db,
            character_id="char_a",
            content="约定今晚一起在客厅看新电影",
            atom_type="planned",
            durability="short",
            event_time="2026-12-21",
            importance=0.75,
            created_at=now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        )

        retriever = MemoryRetriever(db=db, settings=cfg, llm_client=llm)

        r_soft = await retriever.recall("char_a", "回房间过夜", now=now_utc)
        assert m_soft in r_soft.recalled_ids
        assert "（2026-12-16）心里顺带记着一点" in r_soft.relevant_memories_text

        r_self = await retriever.recall("char_a", "客厅热牛奶", now=now_utc)
        assert m_self in r_self.recalled_ids
        assert "（2026-12-16）自己的印象：" in r_self.relevant_memories_text

        r_loop = await retriever.recall("char_a", "我们之前约好了什么还没做吗？", now=now_utc)
        assert m_today_plan in r_loop.recalled_ids
        assert "（2026-12-21）约定今晚一起在客厅看新电影" in r_loop.memory_briefing_text
        assert "2026-12-16晚饭后回房间过夜" not in r_loop.memory_briefing_text
    finally:
        await db.close()


def test_canonical_memory_date_helpers_timezone_and_validation() -> None:
    """Verify single-source date helpers in classifier.py: timezone consistency, validation, and no created_at bleed."""
    assert _extract_memory_date_tag is extract_memory_date_tag

    sh_tz = ZoneInfo("Asia/Shanghai")
    utc_tz = ZoneInfo("UTC")

    # 1. Timezone consistency: '2026-12-20T18:00:00Z' -> '2026-12-21' for both local_tz=None and Asia/Shanghai
    utc_row = {"event_time": "2026-12-20T18:00:00Z", "created_at": "2026-12-10T01:00:00Z", "content": "夜聊"}
    assert extract_explicit_event_date(utc_row, local_tz=None) == "2026-12-21"
    assert extract_explicit_event_date(utc_row, local_tz=sh_tz) == "2026-12-21"
    assert extract_explicit_event_date(utc_row, local_tz=utc_tz) == "2026-12-20"
    assert extract_planned_target_date(utc_row, local_tz=None) == "2026-12-21"
    assert extract_planned_target_date(utc_row, local_tz=sh_tz) == "2026-12-21"
    assert extract_memory_date_tag(utc_row, local_tz=None) == "2026-12-21"
    assert extract_memory_date_tag(utc_row, local_tz=sh_tz) == "2026-12-21"

    # 2. Invalid calendar dates rejected; extract_explicit_event_date NEVER falls back to created_at
    for bad_ev in ("2026-02-30", "2026-99-99", "2026-02-29", "昨天", None, "   "):
        row_bad = {"event_time": bad_ev, "created_at": "2026-12-16T10:50:00Z", "content": "下次有空一起去海边看日落"}
        assert extract_explicit_event_date(row_bad) == ""
        assert extract_planned_target_date(row_bad) == ""
        # Display helper safely falls back to created_at local date
        assert extract_memory_date_tag(row_bad) == "2026-12-16"

    # 3. Legacy planned content date scanning picks max valid date and ignores invalid dates
    legacy_single = {"event_time": None, "created_at": "2026-12-10T01:00:00Z", "content": "2026-12-16晚饭后回房间过夜"}
    assert extract_explicit_event_date(legacy_single) == ""
    assert extract_planned_target_date(legacy_single) == "2026-12-16"

    legacy_multi = {"event_time": None, "created_at": "2026-12-10T01:00:00Z", "content": "2026-12-16约定2026-12-25去看雪"}
    assert extract_planned_target_date(legacy_multi) == "2026-12-25"

    legacy_invalid_content = {"event_time": None, "created_at": "2026-12-16T01:00:00Z", "content": "2026-02-30去火星"}
    assert extract_planned_target_date(legacy_invalid_content) == ""

    # 4. Display priority: diary_date (only when tier=='diary' & valid) -> event_time -> created_at
    diary_row = {
        "tier": "diary",
        "diary_date": "2026-11-30",
        "event_time": "2026-12-01",
        "created_at": "2026-12-02T01:00:00Z",
    }
    assert extract_memory_date_tag(diary_row) == "2026-11-30"
    non_diary_row = {**diary_row, "tier": "atom"}
    assert extract_memory_date_tag(non_diary_row) == "2026-12-01"
    bad_diary_row = {**diary_row, "diary_date": "2026-02-30"}
    assert extract_memory_date_tag(bad_diary_row) == "2026-12-01"

    # 5. normalize_and_validate_event_time
    assert normalize_and_validate_event_time(None) is None
    assert normalize_and_validate_event_time("") is None
    assert normalize_and_validate_event_time("   ") is None
    assert normalize_and_validate_event_time("2026-12-21") == "2026-12-21"
    assert normalize_and_validate_event_time("2026-12-20T18:00:00Z") == "2026-12-20T18:00:00Z"
    assert normalize_and_validate_event_time("2026-12-21T02:00:00+08:00") == "2026-12-21T02:00:00+08:00"
    for invalid in ("2026/12/21", "2026-02-30", "2026-99-99", "昨天", "20261221", "2026-12-20 18:00:00"):
        with pytest.raises(ValueError, match="YYYY-MM-DD"):
            normalize_and_validate_event_time(invalid)


@pytest.mark.asyncio
async def test_open_loop_followup_keeps_open_ended_plans_and_skips_many_expired_plans(tmp_path: Path) -> None:
    """Open-ended planned promises must survive open_loop_followup; >8 expired plans must not crowd out valid plans."""
    db, cfg, _, _, llm = await _setup_env(tmp_path)
    try:
        now_utc = datetime(2026, 12, 21, 12, 0, 0, tzinfo=timezone.utc)
        old_created = "2026-12-16T10:50:00Z"

        # Seed 12 high-importance EXPIRED planned memories (>8): half explicit event_time, half legacy content-only date
        expired_ids: list[int] = []
        for i in range(12):
            if i % 2 == 0:
                mid = await _insert_memory(
                    db,
                    character_id="char_a",
                    content=f"约定2026-12-16去旧码头看船编号{i:02d}",
                    atom_type="planned",
                    durability="pinned",
                    imprint_level="imprint",
                    event_time="2026-12-16",
                    importance=0.99 - i * 0.005,
                    created_at=old_created,
                )
            else:
                mid = await _insert_memory(
                    db,
                    character_id="char_a",
                    content=f"2026-12-16晚饭后回房间过夜编号{i:02d}",
                    atom_type="planned",
                    durability="pinned",
                    imprint_level="imprint",
                    event_time=None,
                    importance=0.99 - i * 0.005,
                    created_at=old_created,
                )
            expired_ids.append(mid)

        # Open-ended promise created 5 days ago (event_time=None, no explicit date in content, lower importance)
        m_open = await _insert_memory(
            db,
            character_id="char_a",
            content="下次有空一起去海边看日落",
            atom_type="planned",
            durability="short",
            event_time=None,
            importance=0.62,
            created_at=old_created,
        )

        # Today's active plan (lower importance than all 12 expired plans)
        m_today = await _insert_memory(
            db,
            character_id="char_a",
            content="约定今晚一起在客厅拼拼图",
            atom_type="planned",
            durability="short",
            event_time="2026-12-21",
            importance=0.60,
            created_at=now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        )

        retriever = MemoryRetriever(db=db, settings=cfg, llm_client=llm)

        # 1. open_loop_followup: skips all 12 expired plans, surfaces BOTH open-ended and today plans with date tags
        r_loop = await retriever.recall("char_a", "我们之前约好了什么还没做吗？", now=now_utc)
        assert r_loop.route_layer == "open_loop_followup"
        assert m_open in r_loop.recalled_ids
        assert m_today in r_loop.recalled_ids
        assert "（2026-12-16）下次有空一起去海边看日落" in r_loop.memory_briefing_text
        assert "（2026-12-21）约定今晚一起在客厅拼拼图" in r_loop.memory_briefing_text
        assert "旧码头看船" not in r_loop.memory_briefing_text
        assert "回房间过夜" not in r_loop.memory_briefing_text
        _assert_clean_prompt_text(r_loop)

        # 2. Standard topic recall still finds past events (both explicit event_time & legacy content-date) with date tag
        r_dock = await retriever.recall("char_a", "旧码头看船编号00", now=now_utc)
        assert expired_ids[0] in r_dock.recalled_ids
        assert "（2026-12-16）" in r_dock.relevant_memories_text
        assert "旧码头看船编号00" in r_dock.relevant_memories_text

        r_legacy = await retriever.recall("char_a", "回房间过夜编号01", now=now_utc)
        assert expired_ids[1] in r_legacy.recalled_ids
        assert "（2026-12-16）" in r_legacy.relevant_memories_text
        assert "回房间过夜编号01" in r_legacy.relevant_memories_text
    finally:
        await db.close()

