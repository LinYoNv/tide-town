"""Character-isolated Long-Term Memory & Core Cards REST API.

All routes require authentication (`Depends(require_auth)`) and enforce strict
`character_id` isolation across core cards, memories, recall testing, curation undo,
batch summarization, and embedding reindexing.
"""

from __future__ import annotations

import inspect
import json
import logging
import sqlite3
from typing import Any

import numpy as np
from fastapi import APIRouter, Body, Depends, Query, Request
from pydantic import BaseModel, ConfigDict, Field

from app.auth.deps import get_container, require_auth
from app.config import AppError
from app.db.database import Database, utc_now_iso
from app.memory.classifier import (
    VALID_ATOM_TYPES,
    VALID_DURABILITIES,
    VALID_IMPRINT_LEVELS,
    VALID_POLARITIES,
    clamp_evidence_excerpt,
    classify_atom_type,
    default_durability,
    detect_imprint_level,
    detect_polarity,
    normalize_and_validate_event_time,
    tokenize_zh,
)
from app.memory.retriever import MemoryRetriever
from app.memory.summarizer import (
    VALID_MENTION_POLICIES,
    VALID_TIERS,
    MemorySummarizer,
)

logger = logging.getLogger(__name__)

VALID_CORE_CARD_KINDS = frozenset({"address", "profile", "boundary", "relationship", "promise", "rule"})
VALID_CORE_CARD_UPDATERS = frozenset({"user", "auto_accepted", "curator"})
VALID_MEMORY_STATUSES = frozenset({"active", "superseded", "expired", "archived", "forgotten"})

router = APIRouter(
    prefix="/api",
    dependencies=[Depends(require_auth)],
    tags=["memory"],
)


# ---------------------------------------------------------------------------
# Request Schemas
# ---------------------------------------------------------------------------


class CoreCardCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    character_id: str
    label: str
    kind: str = "profile"
    content: str
    priority: int = Field(default=50, ge=0, le=100)
    enabled: bool = True
    updated_by: str = "user"


class CoreCardUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    character_id: str | None = None
    label: str | None = None
    kind: str | None = None
    content: str | None = None
    priority: int | None = Field(default=None, ge=0, le=100)
    enabled: bool | None = None
    updated_by: str | None = None


class MemoryCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    character_id: str
    tier: str = "atom"
    atom_type: str | None = None
    durability: str | None = None
    imprint_level: str | None = None
    diary_date: str | None = None
    subject: str = ""
    polarity: str | None = None
    content: str
    evidence_excerpt: str | None = None
    topics: list[str] = Field(default_factory=list)
    importance: float = Field(default=0.5, ge=0.0, le=1.0)
    salience: float | None = Field(default=None, ge=0.0, le=1.0)
    mention_policy: str = "direct"
    event_time: str | None = None
    valid_from: str | None = None
    valid_to: str | None = None
    source_msg_ids: list[int] = Field(default_factory=list)
    status: str = "active"


class MemoryUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    character_id: str | None = None
    tier: str | None = None
    atom_type: str | None = None
    durability: str | None = None
    imprint_level: str | None = None
    diary_date: str | None = None
    subject: str | None = None
    polarity: str | None = None
    content: str | None = None
    evidence_excerpt: str | None = None
    topics: list[str] | None = None
    importance: float | None = Field(default=None, ge=0.0, le=1.0)
    salience: float | None = Field(default=None, ge=0.0, le=1.0)
    mention_policy: str | None = None
    event_time: str | None = None
    valid_from: str | None = None
    valid_to: str | None = None
    status: str | None = None


class RecallTestRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    character_id: str
    query: str
    max_chars: int | None = Field(default=None, ge=100, le=20000)
    include_briefing: bool = True


class SummarizeNowRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    character_id: str
    force: bool = True


class ReindexEmbeddingsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    character_id: str | None = None


# ---------------------------------------------------------------------------
# Dependency & Serialization Helpers
# ---------------------------------------------------------------------------


def _get_memory_retriever(request: Request) -> MemoryRetriever:
    container = get_container(request)
    retriever = getattr(container, "memory_retriever", None)
    if isinstance(retriever, MemoryRetriever):
        return retriever

    cached = getattr(request.app.state, "memory_retriever", None)
    if isinstance(cached, MemoryRetriever) and cached.db is container.db:
        return cached

    retriever = MemoryRetriever(
        db=container.db,
        settings=container.settings,
        llm_client=getattr(container, "llm_client", None),
    )
    request.app.state.memory_retriever = retriever
    return retriever


def _get_memory_summarizer(request: Request) -> MemorySummarizer:
    container = get_container(request)
    summarizer = getattr(container, "memory_summarizer", None)
    if isinstance(summarizer, MemorySummarizer):
        return summarizer

    cached = getattr(request.app.state, "memory_summarizer", None)
    if isinstance(cached, MemorySummarizer) and cached.db is container.db:
        return cached

    retriever = _get_memory_retriever(request)
    summarizer = MemorySummarizer(
        db=container.db,
        settings=container.settings,
        llm_client=getattr(container, "llm_client", None),
        retriever=retriever,
        ws_hub=getattr(container, "ws_hub", None),
    )
    request.app.state.memory_summarizer = summarizer
    return summarizer


def _require_non_empty_cid(raw: str | None) -> str:
    cid = (raw or "").strip()
    if not cid:
        raise AppError("ERR_CHARACTER_ID_REQUIRED", "必须提供有效的 character_id", status_code=400)
    return cid


def _resolve_put_cid(query_cid: str | None, body_cid: str | None) -> str:
    q = (query_cid or "").strip()
    b = (body_cid or "").strip()
    if q and b and q != b:
        raise AppError(
            "ERR_CHARACTER_ID_MISMATCH",
            "请求参数与请求体中的 character_id 不一致",
            status_code=400,
            detail={"query_character_id": q, "body_character_id": b},
        )
    cid = q or b
    if not cid:
        raise AppError("ERR_CHARACTER_ID_REQUIRED", "必须提供有效的 character_id", status_code=400)
    return cid


async def _ensure_character_exists(db: Database, character_id: str) -> None:
    row = await db.fetchone("SELECT id FROM characters WHERE id = ?", (character_id,))
    if row is None:
        raise AppError(
            "ERR_CHARACTER_NOT_FOUND",
            f"角色不存在：{character_id}",
            status_code=404,
            detail={"character_id": character_id},
        )


def _safe_json_list(raw: Any) -> list[Any]:
    if isinstance(raw, list):
        return raw
    if not raw:
        return []
    try:
        val = json.loads(str(raw))
        return val if isinstance(val, list) else []
    except Exception:
        return []


def _safe_json_dict(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if not raw:
        return {}
    try:
        val = json.loads(str(raw))
        return val if isinstance(val, dict) else {}
    except Exception:
        return {}


def _serialize_core_card(row: Any) -> dict[str, Any]:
    return {
        "id": int(row["id"]),
        "character_id": str(row["character_id"]),
        "label": str(row["label"]),
        "kind": str(row["kind"]),
        "content": str(row["content"]),
        "priority": int(row["priority"]),
        "enabled": bool(row["enabled"]),
        "updated_by": str(row["updated_by"]),
        "updated_at": str(row["updated_at"]),
    }


def _serialize_memory(row: Any) -> dict[str, Any]:
    return {
        "id": int(row["id"]),
        "character_id": str(row["character_id"]),
        "tier": str(row["tier"]),
        "atom_type": str(row["atom_type"]),
        "durability": str(row["durability"]),
        "imprint_level": str(row["imprint_level"]),
        "diary_date": row["diary_date"],
        "subject": str(row["subject"] or ""),
        "polarity": str(row["polarity"]),
        "content": str(row["content"]),
        "evidence_excerpt": row["evidence_excerpt"],
        "topics": [str(t) for t in _safe_json_list(row["topics_json"])],
        "importance": float(row["importance"]),
        "salience": float(row["salience"]),
        "reinforcement_count": int(row["reinforcement_count"]),
        "mention_policy": str(row["mention_policy"]),
        "event_time": row["event_time"],
        "valid_from": row["valid_from"],
        "valid_to": row["valid_to"],
        "superseded_by": int(row["superseded_by"]) if row["superseded_by"] is not None else None,
        "mention_feedback": _safe_json_dict(row["mention_feedback_json"]),
        "source_msg_ids": [int(x) for x in _safe_json_list(row["source_msg_ids_json"]) if isinstance(x, int) or str(x).isdigit()],
        "status": str(row["status"]),
        "last_accessed_at": row["last_accessed_at"],
        "created_at": str(row["created_at"]),
        "updated_at": str(row["updated_at"]),
    }


async def _best_effort_sync_embedding(
    db: Database,
    retriever: MemoryRetriever,
    *,
    character_id: str,
    memory_id: int,
    content: str,
) -> None:
    """Best-effort embed & persist vector for manually created/updated memories; never fails CRUD."""
    embed_fn = getattr(retriever, "embed_text", None)
    if not callable(embed_fn) or not content.strip():
        return
    try:
        try:
            res = await embed_fn(content, character_id=character_id)
        except TypeError:
            res = await embed_fn(content)
        if res is None:
            return
        model_id, vec = res
        arr = np.asarray(vec, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(arr))
        if norm <= 1e-12:
            return
        norm_vec = arr / norm
        blob = norm_vec.astype("<f4", copy=False).tobytes()
        now_iso = utc_now_iso()
        await db.execute_write(
            """
            INSERT OR REPLACE INTO memory_embeddings
              (memory_id, character_id, model_id, dim, vector_blob, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (memory_id, character_id, str(model_id), int(norm_vec.shape[0]), blob, now_iso),
        )
        vstore = getattr(retriever, "vector_store", None)
        upsert_fn = getattr(vstore, "upsert_vector", None) if vstore is not None else None
        if callable(upsert_fn):
            upsert_fn(character_id, str(model_id), memory_id, norm_vec)
    except Exception as exc:
        logger.warning(
            "Best-effort embedding sync failed for char=%s memory_id=%d: %s",
            character_id,
            memory_id,
            exc,
        )


# ---------------------------------------------------------------------------
# 1. Character Core Cards CRUD (strictly isolated by character_id)
# ---------------------------------------------------------------------------


@router.get("/memories/core-cards")
async def list_core_cards(
    request: Request,
    character_id: str = Query(..., min_length=1),
    enabled_only: bool = Query(default=False),
) -> dict[str, Any]:
    cid = _require_non_empty_cid(character_id)
    db = get_container(request).db
    sql = "SELECT * FROM character_core_cards WHERE character_id = ?"
    params: list[Any] = [cid]
    if enabled_only:
        sql += " AND enabled = 1"
    sql += " ORDER BY priority DESC, id ASC"
    rows = await db.fetchall(sql, params)
    cards = [_serialize_core_card(r) for r in rows]
    return {"cards": cards, "total": len(cards)}


@router.post("/memories/core-cards", status_code=201)
async def create_core_card(
    body: CoreCardCreateRequest,
    request: Request,
) -> dict[str, Any]:
    cid = _require_non_empty_cid(body.character_id)
    label = body.label.strip()
    if not label:
        raise AppError("ERR_VALIDATION", "核心人物卡 label 不能为空", status_code=400)
    if not body.content.strip():
        raise AppError("ERR_VALIDATION", "核心人物卡 content 不能为空", status_code=400)
    if body.kind not in VALID_CORE_CARD_KINDS:
        raise AppError(
            "ERR_VALIDATION",
            f"无效的核心人物卡类型：{body.kind}",
            status_code=400,
            detail={"allowed": sorted(VALID_CORE_CARD_KINDS)},
        )
    if body.updated_by not in VALID_CORE_CARD_UPDATERS:
        raise AppError("ERR_VALIDATION", f"无效的 updated_by：{body.updated_by}", status_code=400)

    db = get_container(request).db
    await _ensure_character_exists(db, cid)
    now_iso = utc_now_iso()

    try:
        card_id = await db.execute_write(
            """
            INSERT INTO character_core_cards
              (character_id, label, kind, content, priority, enabled, updated_by, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                cid,
                label,
                body.kind,
                body.content,
                int(body.priority),
                1 if body.enabled else 0,
                body.updated_by,
                now_iso,
            ),
        )
    except sqlite3.IntegrityError as exc:
        raise AppError(
            "ERR_CORE_CARD_DUPLICATE",
            f"该角色已存在同名核心人物卡 label：{label}",
            status_code=409,
            detail={"character_id": cid, "label": label},
        ) from exc

    row = await db.fetchone(
        "SELECT * FROM character_core_cards WHERE id = ? AND character_id = ?",
        (card_id, cid),
    )
    return _serialize_core_card(row)


@router.put("/memories/core-cards/{card_id}")
async def update_core_card(
    card_id: int,
    body: CoreCardUpdateRequest,
    request: Request,
    character_id: str | None = Query(default=None),
) -> dict[str, Any]:
    cid = _resolve_put_cid(character_id, body.character_id)
    db = get_container(request).db

    existing = await db.fetchone(
        "SELECT * FROM character_core_cards WHERE id = ? AND character_id = ?",
        (card_id, cid),
    )
    if existing is None:
        raise AppError(
            "ERR_CORE_CARD_NOT_FOUND",
            f"核心人物卡不存在或不属于该角色：{card_id}",
            status_code=404,
            detail={"card_id": card_id, "character_id": cid},
        )

    patch = body.model_dump(exclude_unset=True)
    patch.pop("character_id", None)

    label = str(existing["label"])
    if "label" in patch and patch["label"] is not None:
        label = str(patch["label"]).strip()
        if not label:
            raise AppError("ERR_VALIDATION", "核心人物卡 label 不能为空", status_code=400)

    kind = str(existing["kind"])
    if "kind" in patch and patch["kind"] is not None:
        kind = str(patch["kind"])
        if kind not in VALID_CORE_CARD_KINDS:
            raise AppError("ERR_VALIDATION", f"无效的核心人物卡类型：{kind}", status_code=400)

    content = str(existing["content"])
    if "content" in patch and patch["content"] is not None:
        if not str(patch["content"]).strip():
            raise AppError("ERR_VALIDATION", "核心人物卡 content 不能为空", status_code=400)
        content = str(patch["content"])

    priority = int(patch["priority"]) if "priority" in patch and patch["priority"] is not None else int(existing["priority"])
    enabled = int(bool(patch["enabled"])) if "enabled" in patch and patch["enabled"] is not None else int(existing["enabled"])

    updated_by = str(existing["updated_by"])
    if "updated_by" in patch and patch["updated_by"] is not None:
        updated_by = str(patch["updated_by"])
        if updated_by not in VALID_CORE_CARD_UPDATERS:
            raise AppError("ERR_VALIDATION", f"无效的 updated_by：{updated_by}", status_code=400)

    now_iso = utc_now_iso()
    try:
        await db.execute_write(
            """
            UPDATE character_core_cards
            SET label = ?, kind = ?, content = ?, priority = ?, enabled = ?, updated_by = ?, updated_at = ?
            WHERE id = ? AND character_id = ?
            """,
            (label, kind, content, priority, enabled, updated_by, now_iso, card_id, cid),
        )
    except sqlite3.IntegrityError as exc:
        raise AppError(
            "ERR_CORE_CARD_DUPLICATE",
            f"该角色已存在同名核心人物卡 label：{label}",
            status_code=409,
            detail={"character_id": cid, "label": label},
        ) from exc

    updated = await db.fetchone(
        "SELECT * FROM character_core_cards WHERE id = ? AND character_id = ?",
        (card_id, cid),
    )
    return _serialize_core_card(updated)


@router.delete("/memories/core-cards/{card_id}")
async def delete_core_card(
    card_id: int,
    request: Request,
    character_id: str = Query(..., min_length=1),
) -> dict[str, Any]:
    cid = _require_non_empty_cid(character_id)
    db = get_container(request).db

    async with db.write_transaction() as conn:
        cur = await conn.execute(
            "DELETE FROM character_core_cards WHERE id = ? AND character_id = ?",
            (card_id, cid),
        )
        deleted_count = cur.rowcount

    if not deleted_count:
        raise AppError(
            "ERR_CORE_CARD_NOT_FOUND",
            f"核心人物卡不存在或不属于该角色：{card_id}",
            status_code=404,
            detail={"card_id": card_id, "character_id": cid},
        )
    return {"ok": True, "deleted": True, "id": card_id, "character_id": cid}


# ---------------------------------------------------------------------------
# 2. Memory Actions & Debug Endpoints (registered BEFORE /memories/{memory_id})
# ---------------------------------------------------------------------------


@router.post("/memories/recall-test")
async def recall_test_memories(
    body: RecallTestRequest,
    request: Request,
) -> dict[str, Any]:
    """Read-only recall debugger strictly scoped to `character_id`. Never increments reinforcement_count."""
    cid = _require_non_empty_cid(body.character_id)
    db = get_container(request).db
    await _ensure_character_exists(db, cid)

    retriever = _get_memory_retriever(request)
    eff_max_chars = body.max_chars if body.max_chars is not None else 1800
    recall_kwargs: dict[str, Any] = {
        "max_chars": eff_max_chars,
        "include_briefing": body.include_briefing,
    }
    try:
        recall_sig = inspect.signature(retriever.recall)
        use_cache_param = recall_sig.parameters.get("use_cache")
        if (
            use_cache_param is not None
            and use_cache_param.kind != inspect.Parameter.POSITIONAL_ONLY
        ) or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in recall_sig.parameters.values()):
            recall_kwargs["use_cache"] = False
    except (TypeError, ValueError):
        pass
    result = await retriever.recall(cid, body.query, **recall_kwargs)

    if hasattr(result, "to_dict") and callable(result.to_dict):
        payload = dict(result.to_dict())
    else:
        payload = {
            "character_id": getattr(result, "character_id", cid),
            "route_layer": getattr(result, "route_layer", "standard_recall"),
            "degraded_to_fts": bool(getattr(result, "degraded_to_fts", False)),
            "core_cards": list(getattr(result, "core_cards", [])),
            "recalled": list(getattr(result, "recalled", [])),
            "blocked_candidates": list(getattr(result, "blocked_candidates", [])),
            "memory_briefing_text": str(getattr(result, "memory_briefing_text", "")),
            "relevant_memories_text": str(getattr(result, "relevant_memories_text", "")),
            "recalled_ids": list(getattr(result, "recalled_ids", [])),
        }

    # Include optional core_cards_text convenience rendering if not already provided
    if "core_cards_text" not in payload:
        cards = payload.get("core_cards") or []
        if isinstance(cards, list) and cards:
            lines = [
                f"- [{c.get('kind', 'profile')}] {c.get('label', '')}: {c.get('content', '')}"
                for c in cards
                if isinstance(c, dict)
            ]
            payload["core_cards_text"] = "\n".join(lines)
        else:
            payload["core_cards_text"] = ""
    return payload


@router.post("/memories/curate-undo/{mutation_id}")
async def undo_memory_curation(
    mutation_id: str,
    request: Request,
) -> dict[str, Any]:
    summarizer = _get_memory_summarizer(request)
    return await summarizer.undo_curation(mutation_id)


@router.post("/memories/summarize-now")
async def summarize_memories_now(
    body: SummarizeNowRequest,
    request: Request,
) -> dict[str, Any]:
    cid = _require_non_empty_cid(body.character_id)
    summarizer = _get_memory_summarizer(request)
    return await summarizer.summarize_character_batch(cid, force=body.force)


@router.post("/memories/reindex-embeddings")
async def reindex_memory_embeddings(
    request: Request,
    body: ReindexEmbeddingsRequest | None = Body(default=None),
) -> dict[str, Any]:
    db = get_container(request).db
    cid: str | None = None
    if body is not None and body.character_id is not None and body.character_id.strip():
        cid = body.character_id.strip()
        await _ensure_character_exists(db, cid)

    retriever = _get_memory_retriever(request)
    stats = await retriever.reindex_embeddings(character_id=cid)
    if isinstance(stats, dict):
        return {"ok": True, **stats}
    return {"ok": True, "result": stats}


# ---------------------------------------------------------------------------
# 3. Memories CRUD (mandatory character_id hard isolation)
# ---------------------------------------------------------------------------


@router.get("/memories")
async def list_memories(
    request: Request,
    character_id: str = Query(..., min_length=1),
    tier: str | None = Query(default=None),
    status: str | None = Query(default=None),
    imprint_level: str | None = Query(default=None),
    limit: int = Query(default=200, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    cid = _require_non_empty_cid(character_id)
    if tier is not None and tier not in VALID_TIERS:
        raise AppError("ERR_VALIDATION", f"无效的 tier：{tier}", status_code=400)
    if status is not None and status not in VALID_MEMORY_STATUSES:
        raise AppError("ERR_VALIDATION", f"无效的 status：{status}", status_code=400)
    if imprint_level is not None and imprint_level not in VALID_IMPRINT_LEVELS:
        raise AppError("ERR_VALIDATION", f"无效的 imprint_level：{imprint_level}", status_code=400)

    db = get_container(request).db
    where = ["character_id = ?"]
    params: list[Any] = [cid]
    if tier is not None:
        where.append("tier = ?")
        params.append(tier)
    if status is not None:
        where.append("status = ?")
        params.append(status)
    if imprint_level is not None:
        where.append("imprint_level = ?")
        params.append(imprint_level)

    where_sql = " AND ".join(where)
    count_row = await db.fetchone(f"SELECT COUNT(*) AS cnt FROM memories WHERE {where_sql}", params)
    total = int(count_row["cnt"]) if count_row is not None else 0

    order_sql = (
        "diary_date DESC, created_at DESC, id DESC"
        if tier == "diary"
        else "CASE WHEN tier = 'pinned' THEN 0 ELSE 1 END, created_at DESC, id DESC"
    )
    rows = await db.fetchall(
        f"SELECT * FROM memories WHERE {where_sql} ORDER BY {order_sql} LIMIT ? OFFSET ?",
        [*params, limit, offset],
    )
    items = [_serialize_memory(r) for r in rows]
    return {"memories": items, "total": total}


@router.post("/memories", status_code=201)
async def create_memory(
    body: MemoryCreateRequest,
    request: Request,
) -> dict[str, Any]:
    cid = _require_non_empty_cid(body.character_id)
    if not body.content.strip():
        raise AppError("ERR_VALIDATION", "记忆 content 不能为空", status_code=400)
    if body.tier not in VALID_TIERS:
        raise AppError("ERR_VALIDATION", f"无效的 tier：{body.tier}", status_code=400)
    if body.status not in VALID_MEMORY_STATUSES:
        raise AppError("ERR_VALIDATION", f"无效的 status：{body.status}", status_code=400)
    if body.mention_policy not in VALID_MENTION_POLICIES:
        raise AppError("ERR_VALIDATION", f"无效的 mention_policy：{body.mention_policy}", status_code=400)
    if body.atom_type is not None and body.atom_type not in VALID_ATOM_TYPES:
        raise AppError("ERR_VALIDATION", f"无效的 atom_type：{body.atom_type}", status_code=400)
    if body.durability is not None and body.durability not in VALID_DURABILITIES:
        raise AppError("ERR_VALIDATION", f"无效的 durability：{body.durability}", status_code=400)
    if body.imprint_level is not None and body.imprint_level not in VALID_IMPRINT_LEVELS:
        raise AppError("ERR_VALIDATION", f"无效的 imprint_level：{body.imprint_level}", status_code=400)
    if body.polarity is not None and body.polarity not in VALID_POLARITIES:
        raise AppError("ERR_VALIDATION", f"无效的 polarity：{body.polarity}", status_code=400)
    try:
        event_time = normalize_and_validate_event_time(body.event_time)
    except ValueError as exc:
        raise AppError("ERR_VALIDATION", str(exc), status_code=400) from exc

    db = get_container(request).db
    await _ensure_character_exists(db, cid)

    excerpt = clamp_evidence_excerpt(body.evidence_excerpt, max_chars=240)
    atom_type = body.atom_type or classify_atom_type(body.content)
    imprint_level = body.imprint_level or detect_imprint_level(body.content, body.importance, excerpt)
    durability = body.durability or default_durability(atom_type, tier=body.tier, imprint_level=imprint_level)
    if imprint_level == "imprint" and body.durability is None:
        durability = "pinned"
    polarity = body.polarity or detect_polarity(body.content)
    salience = float(body.salience) if body.salience is not None else float(body.importance)
    tokenized = tokenize_zh(f"{body.content} {excerpt}" if excerpt else body.content)
    now_iso = utc_now_iso()

    try:
        memory_id = await db.execute_write(
            """
            INSERT INTO memories (
              character_id, tier, atom_type, durability, imprint_level,
              diary_date, subject, polarity, content, evidence_excerpt,
              tokenized_content, topics_json, importance, salience,
              reinforcement_count, mention_policy, event_time,
              valid_from, valid_to, superseded_by, mention_feedback_json,
              source_msg_ids_json, status, last_accessed_at, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?, ?, ?,
                    0, ?, ?,
                    ?, ?, NULL, '{}',
                    ?, ?, NULL, ?, ?)
            """,
            (
                cid,
                body.tier,
                atom_type,
                durability,
                imprint_level,
                body.diary_date,
                body.subject.strip(),
                polarity,
                body.content,
                excerpt,
                tokenized,
                json.dumps([str(t).strip() for t in body.topics if str(t).strip()], ensure_ascii=False),
                float(body.importance),
                salience,
                body.mention_policy,
                event_time,
                body.valid_from,
                body.valid_to,
                json.dumps([int(x) for x in body.source_msg_ids]),
                body.status,
                now_iso,
                now_iso,
            ),
        )
    except sqlite3.IntegrityError as exc:
        raise AppError(
            "ERR_MEMORY_CONFLICT",
            "该角色当日已存在日记或记录冲突",
            status_code=409,
            detail={"character_id": cid, "diary_date": body.diary_date},
        ) from exc

    retriever = _get_memory_retriever(request)
    await _best_effort_sync_embedding(
        db,
        retriever,
        character_id=cid,
        memory_id=memory_id,
        content=body.content,
    )

    row = await db.fetchone("SELECT * FROM memories WHERE id = ? AND character_id = ?", (memory_id, cid))
    return _serialize_memory(row)


@router.get("/memories/{memory_id}")
async def get_memory(
    memory_id: int,
    request: Request,
    character_id: str = Query(..., min_length=1),
) -> dict[str, Any]:
    cid = _require_non_empty_cid(character_id)
    db = get_container(request).db
    row = await db.fetchone(
        "SELECT * FROM memories WHERE id = ? AND character_id = ?",
        (memory_id, cid),
    )
    if row is None:
        raise AppError(
            "ERR_MEMORY_NOT_FOUND",
            f"记忆不存在或不属于该角色：{memory_id}",
            status_code=404,
            detail={"memory_id": memory_id, "character_id": cid},
        )
    return _serialize_memory(row)


@router.put("/memories/{memory_id}")
async def update_memory(
    memory_id: int,
    body: MemoryUpdateRequest,
    request: Request,
    character_id: str | None = Query(default=None),
) -> dict[str, Any]:
    cid = _resolve_put_cid(character_id, body.character_id)
    db = get_container(request).db

    existing = await db.fetchone(
        "SELECT * FROM memories WHERE id = ? AND character_id = ?",
        (memory_id, cid),
    )
    if existing is None:
        raise AppError(
            "ERR_MEMORY_NOT_FOUND",
            f"记忆不存在或不属于该角色：{memory_id}",
            status_code=404,
            detail={"memory_id": memory_id, "character_id": cid},
        )

    patch = body.model_dump(exclude_unset=True)
    patch.pop("character_id", None)

    tier = str(existing["tier"])
    if "tier" in patch and patch["tier"] is not None:
        tier = str(patch["tier"])
        if tier not in VALID_TIERS:
            raise AppError("ERR_VALIDATION", f"无效的 tier：{tier}", status_code=400)

    atom_type = str(existing["atom_type"])
    if "atom_type" in patch and patch["atom_type"] is not None:
        atom_type = str(patch["atom_type"])
        if atom_type not in VALID_ATOM_TYPES:
            raise AppError("ERR_VALIDATION", f"无效的 atom_type：{atom_type}", status_code=400)

    durability = str(existing["durability"])
    if "durability" in patch and patch["durability"] is not None:
        durability = str(patch["durability"])
        if durability not in VALID_DURABILITIES:
            raise AppError("ERR_VALIDATION", f"无效的 durability：{durability}", status_code=400)
    elif tier == "pinned":
        durability = "pinned"

    imprint_level = str(existing["imprint_level"])
    if "imprint_level" in patch and patch["imprint_level"] is not None:
        imprint_level = str(patch["imprint_level"])
        if imprint_level not in VALID_IMPRINT_LEVELS:
            raise AppError("ERR_VALIDATION", f"无效的 imprint_level：{imprint_level}", status_code=400)
        if imprint_level == "imprint" and "durability" not in patch:
            durability = "pinned"

    polarity = str(existing["polarity"])
    if "polarity" in patch and patch["polarity"] is not None:
        polarity = str(patch["polarity"])
        if polarity not in VALID_POLARITIES:
            raise AppError("ERR_VALIDATION", f"无效的 polarity：{polarity}", status_code=400)

    mention_policy = str(existing["mention_policy"])
    if "mention_policy" in patch and patch["mention_policy"] is not None:
        mention_policy = str(patch["mention_policy"])
        if mention_policy not in VALID_MENTION_POLICIES:
            raise AppError("ERR_VALIDATION", f"无效的 mention_policy：{mention_policy}", status_code=400)

    status = str(existing["status"])
    if "status" in patch and patch["status"] is not None:
        status = str(patch["status"])
        if status not in VALID_MEMORY_STATUSES:
            raise AppError("ERR_VALIDATION", f"无效的 status：{status}", status_code=400)

    content = str(existing["content"])
    content_changed = False
    if "content" in patch and patch["content"] is not None:
        if not str(patch["content"]).strip():
            raise AppError("ERR_VALIDATION", "记忆 content 不能为空", status_code=400)
        content = str(patch["content"])
        content_changed = content != str(existing["content"])

    evidence_excerpt = existing["evidence_excerpt"]
    if "evidence_excerpt" in patch:
        evidence_excerpt = clamp_evidence_excerpt(patch["evidence_excerpt"], max_chars=240)

    diary_date = patch["diary_date"] if "diary_date" in patch else existing["diary_date"]
    subject = str(patch["subject"]).strip() if "subject" in patch and patch["subject"] is not None else str(existing["subject"])
    topics_json = (
        json.dumps([str(t).strip() for t in (patch["topics"] or []) if str(t).strip()], ensure_ascii=False)
        if "topics" in patch
        else str(existing["topics_json"])
    )
    importance = float(patch["importance"]) if "importance" in patch and patch["importance"] is not None else float(existing["importance"])
    salience = float(patch["salience"]) if "salience" in patch and patch["salience"] is not None else float(existing["salience"])
    if "event_time" in patch:
        try:
            event_time = normalize_and_validate_event_time(patch["event_time"])
        except ValueError as exc:
            raise AppError("ERR_VALIDATION", str(exc), status_code=400) from exc
    else:
        event_time = existing["event_time"]
    valid_from = patch["valid_from"] if "valid_from" in patch else existing["valid_from"]
    valid_to = patch["valid_to"] if "valid_to" in patch else existing["valid_to"]

    tokenized = (
        tokenize_zh(f"{content} {evidence_excerpt}" if evidence_excerpt else content)
        if (content_changed or "evidence_excerpt" in patch)
        else str(existing["tokenized_content"])
    )
    now_iso = utc_now_iso()

    try:
        await db.execute_write(
            """
            UPDATE memories
            SET tier = ?, atom_type = ?, durability = ?, imprint_level = ?,
                diary_date = ?, subject = ?, polarity = ?, content = ?,
                evidence_excerpt = ?, tokenized_content = ?, topics_json = ?,
                importance = ?, salience = ?, mention_policy = ?, event_time = ?,
                valid_from = ?, valid_to = ?, status = ?, updated_at = ?
            WHERE id = ? AND character_id = ?
            """,
            (
                tier,
                atom_type,
                durability,
                imprint_level,
                diary_date,
                subject,
                polarity,
                content,
                evidence_excerpt,
                tokenized,
                topics_json,
                importance,
                salience,
                mention_policy,
                event_time,
                valid_from,
                valid_to,
                status,
                now_iso,
                memory_id,
                cid,
            ),
        )
    except sqlite3.IntegrityError as exc:
        raise AppError(
            "ERR_MEMORY_CONFLICT",
            "更新记忆发生唯一约束冲突",
            status_code=409,
            detail={"memory_id": memory_id, "character_id": cid},
        ) from exc

    if content_changed:
        retriever = _get_memory_retriever(request)
        await _best_effort_sync_embedding(
            db,
            retriever,
            character_id=cid,
            memory_id=memory_id,
            content=content,
        )

    updated = await db.fetchone("SELECT * FROM memories WHERE id = ? AND character_id = ?", (memory_id, cid))
    return _serialize_memory(updated)


@router.delete("/memories/{memory_id}")
async def delete_memory(
    memory_id: int,
    request: Request,
    character_id: str = Query(..., min_length=1),
) -> dict[str, Any]:
    """Thorough physical delete purging main row, FTS5, embeddings, graph edges, and memory vector cache."""
    cid = _require_non_empty_cid(character_id)
    summarizer = _get_memory_summarizer(request)
    deleted = await summarizer.hard_delete_memory(cid, memory_id)
    if not deleted:
        raise AppError(
            "ERR_MEMORY_NOT_FOUND",
            f"记忆不存在或不属于该角色：{memory_id}",
            status_code=404,
            detail={"memory_id": memory_id, "character_id": cid},
        )
    return {"ok": True, "deleted": True, "id": memory_id, "character_id": cid}
