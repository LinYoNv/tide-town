"""Targeted tests for batched memory write embeddings in `MemorySummarizer`.

Covers:
1. `summarize_character_batch` with 6 candidates (`4 key_facts + summary + self_experience`):
   - `retriever.embed_texts` is called strictly once with all 6 candidate texts; `embed_text` 0 times.
   - All 6 embeddings persist to SQLite `memory_embeddings` and update `VectorStore`.
   - Cosine >= 0.92 dedup (both existing-bucket merge and in-batch duplicate skip) works identically.
2. `summarize_character_batch` when `embed_texts` returns `None` or raises `RuntimeError`:
   - Strictly 1 attempt (zero N-call fallback storm to `embed_text`).
   - Clean degradation to 2-gram Jaccard dedup & FTS5 memory persistence.
3. Legacy retriever stub exposing ONLY `embed_text` (no `embed_texts`):
   - Transparently falls back to per-item `embed_text` without error.
   - Single non-empty candidate on a batch-capable retriever still uses 1 `embed_text` call.
4. `curate_from_correction` with 2+ `supersede` / `add_pinned` operations (mixed with `set_policy`):
   - `embed_texts` called strictly once with only the write-operation texts.
   - All newly created memories persist embeddings to `memory_embeddings` and `VectorStore`.
5. `_embed_candidates_batch` alignment & defensive edge cases:
   - Empty/whitespace entries preserve 1-to-1 positional alignment.
   - `embed_texts` stub without `character_id` kwarg falls back via `TypeError` handling.
   - Length mismatch logs warning and returns all `None` without N-call retry.
   - Zero / NaN / `None` vector affects only its own slot while valid sibling vectors survive.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from app.chat.timeline_service import TimelineService
from app.config import Settings
from app.db.database import Database, utc_now_iso
from app.db.migrations import run_migrations
from app.memory.classifier import tokenize_zh
from app.memory.retriever import VectorStore, decode_vector
from app.memory.summarizer import MemorySummarizer

TEST_PASSWORD = "BatchEmbedTestPassword!2026"


@dataclass
class _StubLLMResult:
    content: str
    thought_content: str = ""
    raw_reasoning: str = ""
    trace_id: str = "trace_batch_embed"
    provider_id: str = "prov_stub"
    model_id: str = "stub-mini"


class _ScriptedLLM:
    """[STUB: LLM] Deterministic async LLM double returning scripted JSON payloads."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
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
        idx = len(self.calls)
        self.calls.append(
            {
                "purpose": purpose,
                "character_id": character_id,
                "manifest": manifest,
                "params": params,
            }
        )
        content = self._responses[idx] if idx < len(self._responses) else "{}"
        return _StubLLMResult(content=content, trace_id=f"trace_batch_{idx + 1}")


def _deterministic_vec(text: str, dim: int, overrides: dict[str, list[float]]) -> np.ndarray:
    for key, raw in overrides.items():
        if key in text:
            arr = np.asarray(raw, dtype=np.float32)
            norm = float(np.linalg.norm(arr))
            return arr / norm if norm > 1e-12 else arr
    vec = np.zeros(dim, dtype=np.float32)
    tokens = tokenize_zh(text).split() or [text]
    for tok in tokens:
        digest = hashlib.sha256(tok.encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:4], "big") % dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[bucket] += sign
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-12:
        vec[0] = 1.0
        norm = 1.0
    return vec / norm


class _BatchSpyRetriever:
    """[STUB: Embedding HTTP only] Real `VectorStore` + spy `embed_texts` & `embed_text`."""

    def __init__(
        self,
        db: Database,
        *,
        model_id: str = "stub-batch-embed",
        dim: int = 8,
        overrides: dict[str, list[float]] | None = None,
        batch_mode: str = "ok",  # "ok" | "none" | "raise" | "short_mismatch"
    ) -> None:
        self.vector_store = VectorStore(db=db)
        self.model_id = model_id
        self.dim = dim
        self.overrides = dict(overrides or {})
        self.batch_mode = batch_mode
        self.embed_texts_calls: list[dict[str, Any]] = []
        self.embed_text_calls: list[dict[str, Any]] = []

    async def embed_texts(
        self,
        texts: list[str],
        *,
        character_id: str | None = None,
        batch_size: int = 32,
    ) -> tuple[str, list[np.ndarray]] | None:
        self.embed_texts_calls.append(
            {"texts": list(texts), "character_id": character_id, "batch_size": batch_size}
        )
        if self.batch_mode == "none":
            return None
        if self.batch_mode == "raise":
            raise RuntimeError("simulated upstream 503 during batch embedding")
        vecs = [_deterministic_vec(t, self.dim, self.overrides) for t in texts]
        if self.batch_mode == "short_mismatch":
            return self.model_id, vecs[:-1]
        return self.model_id, vecs

    async def embed_text(
        self,
        text: str,
        *,
        character_id: str | None = None,
    ) -> tuple[str, np.ndarray] | None:
        self.embed_text_calls.append({"text": text, "character_id": character_id})
        if self.batch_mode == "none":
            return None
        if self.batch_mode == "raise":
            raise RuntimeError("simulated upstream 503 during single embedding")
        return self.model_id, _deterministic_vec(text, self.dim, self.overrides)


class _LegacySingleOnlyRetriever:
    """[STUB: Legacy retriever] Exposes ONLY `embed_text` (no `embed_texts` attribute)."""

    def __init__(self, db: Database, *, model_id: str = "stub-legacy-single", dim: int = 8) -> None:
        self.vector_store = VectorStore(db=db)
        self.model_id = model_id
        self.dim = dim
        self.embed_text_calls: list[dict[str, Any]] = []

    async def embed_text(
        self,
        text: str,
        *,
        character_id: str | None = None,
    ) -> tuple[str, np.ndarray] | None:
        self.embed_text_calls.append({"text": text, "character_id": character_id})
        return self.model_id, _deterministic_vec(text, self.dim, {})


async def _init_db(tmp_path: Path) -> tuple[Database, Settings]:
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
    await db.execute_write(
        """
        INSERT OR IGNORE INTO characters
          (id, name, aliases_json, short_bio, persona_text, default_routine_json,
           enabled, sort_order, created_at, updated_at)
        VALUES ('char_linwan', '林晚', '[]', '', '林晚的温柔日常人设', '{}', 1, 1, ?, ?)
        """,
        (now_iso, now_iso),
    )
    await db.execute_write(
        """
        INSERT OR IGNORE INTO character_states
          (character_id, room_id, activity_text, activity_basis, sleep_state,
           mood_joy, mood_anger, mood_sorrow, mood_fear, energy,
           conditions_json, input_epoch, updated_at)
        VALUES ('char_linwan', 'home_living', '在客厅看书', 'planned', 'awake',
                6.0, 6.0, 6.0, 6.0, 80, '[]', 0, ?)
        """,
        (now_iso,),
    )
    await db.set_config("user_persona", {"name": "小星", "description": "一起合租的朋友"})
    return db, cfg


async def _append_user_msg(timeline: TimelineService, content: str) -> dict[str, Any]:
    return await timeline.append_message(
        channel="phone",
        room_key="phone:dm:char_linwan",
        room_id=None,
        sender_type="user",
        sender_id="user",
        visible_char_ids=["char_linwan"],
        content=content,
    )


@pytest.mark.asyncio
async def test_summarize_batch_embeds_six_candidates_in_one_call_and_preserves_cosine_dedup(
    tmp_path: Path,
) -> None:
    db, cfg = await _init_db(tmp_path)
    try:
        timeline = TimelineService(db=db, settings=cfg)
        # Orthogonal basis vectors for the 6 batch-1 candidates, plus near-identical (>=0.92 cosine)
        # variants for both existing-bucket merge and in-batch dedup in batch 2.
        overrides = {
            "蓝莓司康": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "芒果严重过敏": [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "周三晚上去游泳": [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "养了一只橘猫": [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            "聊了很多生活习惯": [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            "觉得记住这些小细节很安心": [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            # Batch 2:
            # - Existing bucket paraphrase of "蓝莓司康" (cosine ~ 0.995 >= 0.92) -> merge_target_id
            "最爱吃蓝莓口味的司康": [0.995, 0.099, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            # - Brand new fact B + in-batch duplicate C (cosine ~ 0.996 >= 0.92) -> skip_in_batch_dup
            "下个月计划去海边看日出": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            "打算下月去海岸边看日出": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.996, 0.089],
            # - Brand new summary
            "一起讨论了海边旅行计划": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        }
        retriever = _BatchSpyRetriever(db=db, dim=8, overrides=overrides)

        m1 = await _append_user_msg(
            timeline,
            "我最喜欢蓝莓司康，对芒果严重过敏，平时周三晚上去游泳，家里养了一只橘猫叫团子。",
        )
        batch1_payload = {
            "summary": "林晚和小星聊了很多生活习惯与饮食偏好。",
            "self_experience": "林晚觉得记住这些小细节很安心。",
            "key_facts": [
                {"subject": "小星", "polarity": "affirm", "content": "小星最喜欢吃蓝莓司康", "importance": 0.72},
                {"subject": "小星", "polarity": "negate", "content": "小星对芒果严重过敏，不能碰芒果", "importance": 0.85},
                {"subject": "小星", "polarity": "affirm", "content": "小星习惯在周三晚上去游泳", "importance": 0.65},
                {"subject": "小星", "polarity": "affirm", "content": "小星家里养了一只橘猫叫团子", "importance": 0.70},
            ],
        }
        summarizer = MemorySummarizer(
            db=db,
            settings=cfg,
            llm_client=_ScriptedLLM([json.dumps(batch1_payload, ensure_ascii=False)]),
            retriever=retriever,
        )

        r1 = await summarizer.summarize_character_batch("char_linwan", force=True)
        assert r1["ok"] is True
        assert r1["created_count"] == 6
        assert r1["merged_count"] == 0
        assert len(r1["created_ids"]) == 6

        # Strictly 1 batch call with all 6 candidate texts, 0 single embed_text calls
        assert len(retriever.embed_texts_calls) == 1
        assert len(retriever.embed_text_calls) == 0
        call_1 = retriever.embed_texts_calls[0]
        assert call_1["character_id"] == "char_linwan"
        assert call_1["texts"] == [
            "小星最喜欢吃蓝莓司康",
            "小星对芒果严重过敏，不能碰芒果",
            "小星习惯在周三晚上去游泳",
            "小星家里养了一只橘猫叫团子",
            "林晚和小星聊了很多生活习惯与饮食偏好。",
            "林晚觉得记住这些小细节很安心。",
        ]

        # All 6 embeddings persisted to memory_embeddings and valid when decoded
        emb_rows = await db.fetchall(
            "SELECT memory_id, character_id, model_id, dim, vector_blob FROM memory_embeddings "
            "WHERE character_id = 'char_linwan' ORDER BY memory_id ASC"
        )
        assert [int(r["memory_id"]) for r in emb_rows] == sorted(r1["created_ids"])
        for row in emb_rows:
            assert row["model_id"] == "stub-batch-embed"
            assert int(row["dim"]) == 8
            vec = decode_vector(row["vector_blob"], int(row["dim"]))
            assert vec is not None
            assert abs(float(np.linalg.norm(vec)) - 1.0) < 1e-4
            best_id, best_sim = retriever.vector_store.max_similarity("char_linwan", "stub-batch-embed", vec)
            assert best_id == int(row["memory_id"])
            assert best_sim >= 0.999

        scone_row = await db.fetchone(
            "SELECT id FROM memories WHERE character_id = 'char_linwan' AND content = '小星最喜欢吃蓝莓司康'"
        )
        assert scone_row is not None
        scone_mem_id = int(scone_row["id"])

        # Batch 2: verify existing-bucket cosine merge AND in-batch duplicate skip in one batched call
        m2 = await _append_user_msg(
            timeline,
            "对了，我真的最爱吃蓝莓口味的司康，另外下个月计划去海边看日出。",
        )
        batch2_payload = {
            "summary": "林晚和小星一起讨论了海边旅行计划。",
            "key_facts": [
                {"subject": "小星", "polarity": "affirm", "content": "小星最爱吃蓝莓口味的司康", "importance": 0.84},
                {"subject": "小星", "polarity": "affirm", "content": "小星下个月计划去海边看日出", "importance": 0.76},
                {"subject": "小星", "polarity": "affirm", "content": "小星打算下月去海岸边看日出", "importance": 0.71},
            ],
        }
        summarizer.llm_client = _ScriptedLLM([json.dumps(batch2_payload, ensure_ascii=False)])
        r2 = await summarizer.summarize_character_batch("char_linwan", force=True)

        assert r2["ok"] is True
        assert r2["merged_count"] == 1
        assert r2["merged_ids"] == [scone_mem_id]
        # 4 candidates -> 1 merged against existing bucket, 1 skipped as in-batch dup, 2 inserted
        assert r2["created_count"] == 2
        assert len(retriever.embed_texts_calls) == 2  # +1 single batch call for batch 2
        assert len(retriever.embed_text_calls) == 0
        assert len(retriever.embed_texts_calls[1]["texts"]) == 4

        # Verify merged row provenance & updated importance
        merged_row = await db.fetchone("SELECT * FROM memories WHERE id = ?", (scone_mem_id,))
        assert set(json.loads(merged_row["source_msg_ids_json"])) == {m1["id"], m2["id"]}
        assert float(merged_row["importance"]) >= 0.84

        # Total persisted embeddings: 6 from batch 1 + 2 newly created from batch 2
        total_emb = await db.fetchone(
            "SELECT COUNT(*) AS cnt FROM memory_embeddings WHERE character_id = 'char_linwan'"
        )
        assert int(total_emb["cnt"]) == 8
        # In-batch duplicate text was NOT inserted
        dup_row = await db.fetchone(
            "SELECT id FROM memories WHERE character_id = 'char_linwan' AND content = '小星打算下月去海岸边看日出'"
        )
        assert dup_row is None
    finally:
        await db.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("batch_mode", ["none", "raise"])
async def test_summarize_batch_failure_makes_single_attempt_and_degrades_to_jaccard_and_fts5(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    batch_mode: str,
) -> None:
    db, cfg = await _init_db(tmp_path)
    try:
        timeline = TimelineService(db=db, settings=cfg)
        now_iso = utc_now_iso()
        # Seed an active existing memory so 2-gram Jaccard dedup against existing DB is exercised
        existing_content = "小星每天早上习惯喝黑咖啡不加糖"
        await db.execute_write(
            """
            INSERT INTO memories (
              character_id, tier, atom_type, durability, imprint_level,
              subject, polarity, content, tokenized_content, topics_json,
              importance, salience, reinforcement_count, mention_policy,
              source_msg_ids_json, status, created_at, updated_at
            )
            VALUES ('char_linwan', 'atom', 'preference', 'normal', 'normal',
                    '小星', 'affirm', ?, ?, '[]',
                    0.7, 0.7, 0, 'direct', '[]', 'active', ?, ?)
            """,
            (existing_content, tokenize_zh(existing_content), now_iso, now_iso),
        )

        await _append_user_msg(
            timeline,
            "我每天早上习惯喝黑咖啡不加糖，周末喜欢去城南公园慢跑五公里。",
        )
        payload = {
            "summary": "林晚和小星聊了早餐喝黑咖啡以及周末去城南公园慢跑的习惯。",
            "key_facts": [
                {"subject": "小星", "polarity": "affirm", "content": "小星每天早上习惯喝黑咖啡不加糖", "importance": 0.7},
                {"subject": "小星", "polarity": "affirm", "content": "小星周末喜欢去城南公园慢跑五公里", "importance": 0.72},
                {"subject": "小星", "polarity": "affirm", "content": "小星周末喜欢去城南公园慢跑五公里呀", "importance": 0.68},
            ],
        }
        retriever = _BatchSpyRetriever(db=db, dim=8, batch_mode=batch_mode)
        summarizer = MemorySummarizer(
            db=db,
            settings=cfg,
            llm_client=_ScriptedLLM([json.dumps(payload, ensure_ascii=False)]),
            retriever=retriever,
        )

        with caplog.at_level(logging.WARNING, logger="app.memory.summarizer"):
            res = await summarizer.summarize_character_batch("char_linwan", force=True)

        assert res["ok"] is True
        # Strictly 1 batch attempt; MUST NOT hammer upstream with per-item embed_text fallback
        assert len(retriever.embed_texts_calls) == 1
        assert len(retriever.embed_texts_calls[0]["texts"]) == 4
        assert len(retriever.embed_text_calls) == 0

        # 4 candidates -> 1 skipped by existing-DB Jaccard, 1 skipped by in-batch Jaccard, 2 inserted
        assert res["created_count"] == 2
        assert res["merged_count"] == 0

        # No embeddings persisted, but FTS5 search finds the newly persisted memory cleanly
        emb_cnt = await db.fetchone(
            "SELECT COUNT(*) AS cnt FROM memory_embeddings WHERE character_id = 'char_linwan'"
        )
        assert int(emb_cnt["cnt"]) == 0

        fts_rows = await db.fetchall(
            """
            SELECT m.id, m.content
            FROM memories_fts f
            JOIN memories m ON m.id = f.rowid
            WHERE memories_fts MATCH ? AND m.character_id = 'char_linwan'
            """,
            (tokenize_zh("城南公园慢跑"),),
        )
        assert any("城南公园慢跑五公里" in str(r["content"]) for r in fts_rows)

        if batch_mode == "raise":
            assert any(
                "Batch embedding failed during memory write (continuing with FTS5 only)" in rec.message
                for rec in caplog.records
            )
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_summarize_batch_legacy_single_only_retriever_and_single_item_write(tmp_path: Path) -> None:
    db, cfg = await _init_db(tmp_path)
    try:
        timeline = TimelineService(db=db, settings=cfg)

        # Part A: legacy stub exposing ONLY embed_text (no embed_texts)
        await _append_user_msg(timeline, "我最近在学手冲咖啡，也喜欢听爵士乐。")
        payload_multi = {
            "summary": "林晚和小星交流了手冲咖啡与爵士乐爱好。",
            "key_facts": [
                {"subject": "小星", "polarity": "affirm", "content": "小星最近在学习手冲咖啡", "importance": 0.7},
                {"subject": "小星", "polarity": "affirm", "content": "小星喜欢听轻松的爵士乐", "importance": 0.68},
            ],
        }
        legacy_retriever = _LegacySingleOnlyRetriever(db=db, dim=8)
        assert not hasattr(legacy_retriever, "embed_texts")
        summarizer = MemorySummarizer(
            db=db,
            settings=cfg,
            llm_client=_ScriptedLLM([json.dumps(payload_multi, ensure_ascii=False)]),
            retriever=legacy_retriever,
        )

        r_legacy = await summarizer.summarize_character_batch("char_linwan", force=True)
        assert r_legacy["ok"] is True
        assert r_legacy["created_count"] == 3
        assert len(legacy_retriever.embed_text_calls) == 3

        emb_rows = await db.fetchall(
            "SELECT memory_id, model_id FROM memory_embeddings WHERE character_id = 'char_linwan'"
        )
        assert {int(r["memory_id"]) for r in emb_rows} == set(r_legacy["created_ids"])
        assert all(r["model_id"] == "stub-legacy-single" for r in emb_rows)

        # Part B: single non-empty candidate on batch-capable retriever uses single embed_text (1 call)
        await _append_user_msg(timeline, "我下周五要参加合唱团排练。")
        payload_single = {
            "key_facts": [
                {"subject": "小星", "polarity": "affirm", "content": "小星计划参加合唱团排练", "importance": 0.72},
            ],
        }
        batch_retriever = _BatchSpyRetriever(db=db, dim=8)
        summarizer.retriever = batch_retriever
        summarizer.llm_client = _ScriptedLLM([json.dumps(payload_single, ensure_ascii=False)])

        r_single = await summarizer.summarize_character_batch("char_linwan", force=True)
        assert r_single["ok"] is True
        assert r_single["created_count"] == 1
        assert len(batch_retriever.embed_texts_calls) == 0
        assert len(batch_retriever.embed_text_calls) == 1
        assert batch_retriever.embed_text_calls[0]["character_id"] == "char_linwan"
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_curate_from_correction_batches_multiple_write_operations_into_single_call(
    tmp_path: Path,
) -> None:
    db, cfg = await _init_db(tmp_path)
    try:
        now_iso = utc_now_iso()
        old_drink_id = await db.execute_write(
            """
            INSERT INTO memories (
              character_id, tier, atom_type, durability, imprint_level,
              subject, polarity, content, tokenized_content, topics_json,
              importance, salience, reinforcement_count, mention_policy,
              source_msg_ids_json, status, created_at, updated_at
            )
            VALUES ('char_linwan', 'atom', 'preference', 'normal', 'normal',
                    '小星', 'affirm', '小星喜欢喝甜豆浆', ?, '["饮品"]',
                    0.75, 0.75, 0, 'direct', '[]', 'active', ?, ?)
            """,
            (tokenize_zh("小星喜欢喝甜豆浆"), now_iso, now_iso),
        )
        old_topic_id = await db.execute_write(
            """
            INSERT INTO memories (
              character_id, tier, atom_type, durability, imprint_level,
              subject, polarity, content, tokenized_content, topics_json,
              importance, salience, reinforcement_count, mention_policy,
              source_msg_ids_json, status, created_at, updated_at
            )
            VALUES ('char_linwan', 'episodic', 'episodic', 'normal', 'normal',
                    '小星', 'affirm', '小星去年冬天通宵加班很辛苦', ?, '["工作"]',
                    0.70, 0.70, 0, 'direct', '[]', 'active', ?, ?)
            """,
            (tokenize_zh("小星去年冬天通宵加班很辛苦"), now_iso, now_iso),
        )

        curation_plan = {
            "should_mutate": True,
            "summary": "更新小星的饮品偏好、记住花生过敏并避免主动提通宵加班",
            "operations": [
                {
                    "action": "set_policy",
                    "target_memory_id": old_topic_id,
                    "mention_policy": "avoid_unless_asked",
                    "feedback_tag": "awkward",
                },
                {
                    "action": "supersede",
                    "target_memory_id": old_drink_id,
                    "new_content": "小星现在只喝无糖燕麦拿铁",
                    "polarity": "affirm",
                    "atom_type": "preference",
                    "importance": 0.86,
                    "mention_policy": "direct",
                    "feedback_tag": "corrected",
                },
                {
                    "action": "add_pinned",
                    "subject": "小星",
                    "new_content": "小星对花生严重过敏，点餐必须避开花生",
                    "polarity": "negate",
                    "importance": 0.95,
                    "mention_policy": "direct",
                },
            ],
        }
        retriever = _BatchSpyRetriever(db=db, dim=8)
        summarizer = MemorySummarizer(
            db=db,
            settings=cfg,
            llm_client=_ScriptedLLM([json.dumps(curation_plan, ensure_ascii=False)]),
            retriever=retriever,
        )

        res = await summarizer.curate_from_correction(
            "char_linwan",
            "你记错了，我现在只喝无糖燕麦拿铁；另外请一定记住我对花生严重过敏，以后也别主动提去年通宵加班的事。",
        )

        assert res["ok"] is True
        assert res["mutated"] is True
        assert len(res["created_ids"]) == 2

        # Strictly 1 batch call containing ONLY supersede + add_pinned texts (not set_policy)
        assert len(retriever.embed_texts_calls) == 1
        assert len(retriever.embed_text_calls) == 0
        assert retriever.embed_texts_calls[0]["character_id"] == "char_linwan"
        assert retriever.embed_texts_calls[0]["texts"] == [
            "小星现在只喝无糖燕麦拿铁",
            "小星对花生严重过敏，点餐必须避开花生",
        ]

        # Both created memories received persisted vectors in SQLite and in VectorStore
        emb_rows = await db.fetchall(
            "SELECT memory_id, model_id, dim, vector_blob FROM memory_embeddings "
            "WHERE character_id = 'char_linwan' ORDER BY memory_id ASC"
        )
        assert [int(r["memory_id"]) for r in emb_rows] == sorted(res["created_ids"])
        for row in emb_rows:
            assert row["model_id"] == "stub-batch-embed"
            vec = decode_vector(row["vector_blob"], int(row["dim"]))
            assert vec is not None
            assert abs(float(np.linalg.norm(vec)) - 1.0) < 1e-4
            best_id, best_sim = retriever.vector_store.max_similarity("char_linwan", "stub-batch-embed", vec)
            assert best_id == int(row["memory_id"])
            assert best_sim >= 0.999

        # Verify target rows updated properly
        old_drink = await db.fetchone("SELECT status, superseded_by FROM memories WHERE id = ?", (old_drink_id,))
        assert old_drink["status"] == "superseded"
        assert int(old_drink["superseded_by"]) in res["created_ids"]

        old_topic = await db.fetchone("SELECT mention_policy FROM memories WHERE id = ?", (old_topic_id,))
        assert old_topic["mention_policy"] == "avoid_unless_asked"
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_embed_candidates_batch_alignment_kwarg_fallback_mismatch_and_invalid_slots(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    db, cfg = await _init_db(tmp_path)
    try:
        # 1. Positional alignment with empty/whitespace entries + stub without character_id kwarg
        class _NoKwargBatchRetriever:
            def __init__(self) -> None:
                self.calls: list[list[str]] = []

            async def embed_texts(self, texts: list[str]) -> tuple[str, list[Any]]:
                self.calls.append(list(texts))
                return "no-kwarg-model", [
                    np.array([3.0, 4.0], dtype=np.float32),
                    np.array([0.0, 0.0], dtype=np.float32),  # zero vector -> None for this slot only
                    np.array([float("nan"), 1.0], dtype=np.float32),  # NaN -> None for this slot only
                    np.array([0.0, 5.0], dtype=np.float32),
                ]

        no_kwarg_ret = _NoKwargBatchRetriever()
        summarizer = MemorySummarizer(db=db, settings=cfg, llm_client=None, retriever=no_kwarg_ret)

        out = await summarizer._embed_candidates_batch(
            ["", "  文本一  ", "   ", "零向量文本", "坏向量文本", "文本四"],
            character_id="char_linwan",
        )
        assert len(no_kwarg_ret.calls) == 1
        assert no_kwarg_ret.calls[0] == ["文本一", "零向量文本", "坏向量文本", "文本四"]
        assert len(out) == 6
        assert out[0] is None
        assert out[1] is not None and out[1][0] == "no-kwarg-model"
        assert np.allclose(out[1][1], np.array([0.6, 0.8], dtype=np.float32), atol=1e-5)
        assert out[2] is None
        assert out[3] is None
        assert out[4] is None
        assert out[5] is not None and out[5][0] == "no-kwarg-model"
        assert np.allclose(out[5][1], np.array([0.0, 1.0], dtype=np.float32), atol=1e-5)

        # 2. Vector length mismatch logs warning and returns all None without falling back to embed_text
        mismatch_ret = _BatchSpyRetriever(db=db, dim=4, batch_mode="short_mismatch")
        summarizer.retriever = mismatch_ret
        with caplog.at_level(logging.WARNING, logger="app.memory.summarizer"):
            out_mismatch = await summarizer._embed_candidates_batch(
                ["候选甲", "候选乙", "候选丙"],
                character_id="char_linwan",
            )
        assert out_mismatch == [None, None, None]
        assert len(mismatch_ret.embed_texts_calls) == 1
        assert len(mismatch_ret.embed_text_calls) == 0
        assert any("mismatched vector count" in rec.message for rec in caplog.records)

        # 3. Retriever is None or all-whitespace inputs
        summarizer.retriever = None
        assert await summarizer._embed_candidates_batch(["甲", "乙"]) == [None, None]
        summarizer.retriever = mismatch_ret
        assert await summarizer._embed_candidates_batch(["", "   "]) == [None, None]
        assert await summarizer._embed_candidates_batch([]) == []
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_e2e_real_summarizer_and_retriever_batch_write_then_cached_recall(tmp_path: Path) -> None:
    """Assembly integration test: real MemorySummarizer -> real MemoryRetriever -> real EmbeddingClient."""
    import httpx

    from app.db.crypto import SecretManager
    from app.memory.retriever import EmbeddingClient, MemoryRetriever

    db, cfg = await _init_db(tmp_path)
    try:
        secrets = SecretManager(cfg.secret_path)
        now_iso = utc_now_iso()
        await db.execute_write(
            """
            INSERT INTO providers (id, name, protocol, base_url, api_key_enc, enabled, created_at, updated_at)
            VALUES ('prov_e2e', 'E2E', 'openai_chat', 'https://e2e-emb.example.test/v1', ?, 1, ?, ?)
            """,
            (secrets.encrypt("sk-e2e-secret"), now_iso, now_iso),
        )
        await db.execute_write(
            """
            INSERT INTO model_routes (purpose, provider_id, model_id, params_json, updated_at)
            VALUES ('embedding', 'prov_e2e', 'bge-m3', '{}', ?)
            ON CONFLICT(purpose) DO UPDATE SET
              provider_id = excluded.provider_id,
              model_id = excluded.model_id,
              params_json = excluded.params_json,
              updated_at = excluded.updated_at
            """,
            (now_iso,),
        )

        observed_http_inputs: list[list[str]] = []

        def _handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            inputs = list(body["input"])
            observed_http_inputs.append(inputs)
            data = []
            for idx, _ in enumerate(inputs):
                vec = [0.0] * 8
                vec[idx % 8] = 1.0
                data.append({"index": idx, "embedding": vec})
            return httpx.Response(200, json={"data": data})

        async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as http_client:
            emb_client = EmbeddingClient(
                db=db,
                settings=cfg,
                secrets=secrets,
                http_client=http_client,
            )
            retriever = MemoryRetriever(db=db, settings=cfg, embedding_client=emb_client)
            timeline = TimelineService(db=db, settings=cfg)
            await _append_user_msg(
                timeline,
                "我喜欢喝乌龙茶，平时周六上午去爬山，对虾仁过敏，计划秋天去京都看枫叶。",
            )
            payload = {
                "summary": "林晚和小星聊了饮茶、爬山习惯和秋天旅行打算。",
                "self_experience": "林晚把小星的饮食禁忌和周末习惯认真记了下来。",
                "key_facts": [
                    {"subject": "小星", "polarity": "affirm", "content": "小星喜欢喝乌龙茶", "importance": 0.72},
                    {"subject": "小星", "polarity": "affirm", "content": "小星周六上午习惯去爬山", "importance": 0.70},
                    {"subject": "小星", "polarity": "negate", "content": "小星对虾仁过敏，不能吃虾", "importance": 0.90},
                    {"subject": "小星", "polarity": "affirm", "content": "小星计划秋天去京都看枫叶", "importance": 0.76},
                ],
            }
            summarizer = MemorySummarizer(
                db=db,
                settings=cfg,
                llm_client=_ScriptedLLM([json.dumps(payload, ensure_ascii=False)]),
                retriever=retriever,
            )

            res = await summarizer.summarize_character_batch("char_linwan", force=True)
            assert res["ok"] is True
            assert res["created_count"] == 6
            # Real end-to-end HTTP check: 6 memories embedded in strictly 1 HTTP POST!
            assert len(observed_http_inputs) == 1
            assert len(observed_http_inputs[0]) == 6

            # Now recall twice with same query -> strictly 1 query embedding HTTP POST total (2nd hits cache)
            r1 = await retriever.recall("char_linwan", "周末爬山和京都枫叶")
            r2 = await retriever.recall("char_linwan", "周末爬山和京都枫叶")
            assert r1.degraded_to_fts is False
            assert r2.degraded_to_fts is False
            assert len(r1.recalled_ids) >= 1
            assert r2.recalled_ids == r1.recalled_ids
            assert len(observed_http_inputs) == 2  # 1 write batch + 1 cached query
    finally:
        await db.close()
