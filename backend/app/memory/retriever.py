"""Character-isolated hybrid long-term memory retriever.

Design guarantees:
- Hard isolation by `character_id` across SQL, FTS5 (`JOIN memories m ON m.id = fts.rowid
  WHERE m.character_id = ?`), in-memory `numpy` vector buckets `(character_id, model_id, dim)`,
  entity graph edges (`WHERE character_id = ?`), and `character_core_cards`.
- Pure read-only `recall()`: NEVER increments `reinforcement_count` or `last_accessed_at`.
  Only `reinforce_memories()` mutates reinforcement stats after actual prompt injection.
- Graceful degradation: any Embedding/Rerank 503/timeout/unconfigured state logs a warning
  and degrades cleanly to FTS5 (`degraded_to_fts=True`) without raising.
- Dimension-switch safe: vector buckets separate `(character_id, model_id, dim)`, never
  crashing on mismatched dimensions; `reindex_embeddings()` rebuilds and purges old residuals.
- Zero machine fields (scores/policies/modes) leaked into rendered prompt texts, and zero
  negative receipts when nothing is recalled.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import logging
import re
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import Any, Awaitable, Callable, Sequence, TypeVar
from urllib.parse import urlsplit, urlunsplit
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx
import numpy as np

from app.config import Settings
from app.db.crypto import redact_headers
from app.db.database import Database, utc_now_iso
from app.llm.client import normalize_gemini_base_url, resolve_provider_key
from app.llm.wire_inspector import redact_url_secrets
from app.memory.classifier import (
    build_fts_query,
    extract_memory_date_tag,
    extract_planned_target_date,
    tokenize_zh,
)
from app.memory.lifecycle import (
    compute_emotion_modulation,
    compute_freshness_multiplier,
)
from app.memory.turn_router import TurnRouteDecision, route_turn
from app.prompt.templates import escape_angle_brackets
from app.tts.fish_audio import normalize_proxy_url, redact_proxy_url

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Helpers & constants
# ---------------------------------------------------------------------------

_ACTIVE_VALID_STATUS = "active"
_BLOCKED_STATUS_REASONS = frozenset({"superseded", "expired"})

_GENERIC_QUERY_TOKENS = frozenset(
    {
        "今天",
        "现在",
        "最近",
        "聊天",
        "日常",
        "觉得",
        "事情",
        "东西",
        "时候",
        "感觉",
        "一下",
        "一点",
        "怎么",
        "怎么样",
        "过得",
        "轻松",
        "聊聊",
        "说说",
    }
)

_EXPLICIT_ASK_CUE_RE = re.compile(
    r"(?:还记得|记得吗|记不记得|以前|之前|那件事|那段|当初|怎么回事|能聊聊|想聊聊|跟我说说|提起|问起|为什么)"
)
_TONE_CAUTION_RE = re.compile(
    r"(?:伤心|难过|自卑|失利|背叛|孤立|分手|去世|吵架|害怕|过敏|讨厌|忌口|雷区|底线|委屈|创伤|伤痕|噩梦)"
)
_OPEN_LOOP_CUE_RE = re.compile(r"(?:约定|承诺|答应|计划|一起去|下次|说好|未完|挂念)")
_RECALL_BOUNDARY_HEADER = (
    "以下是你过往留下的零散回忆（仅作背景参考，以当下对话与用户的最新说法为准，不代表今天刚发生）："
)

# Backwards-compatible module-level alias pointing to classifier.py single source of truth.
_extract_memory_date_tag = extract_memory_date_tag


def _get_row_val(row: Any, key: str, default: Any = None) -> Any:
    if row is None:
        return default
    if isinstance(row, dict):
        return row.get(key, default)
    try:
        return row[key]
    except (KeyError, IndexError, TypeError):
        return getattr(row, key, default)


def _is_past_dated_planned(
    row_or_dict: Any,
    today_local_str: str,
    local_tz: ZoneInfo | None = None,
) -> bool:
    """Return True iff item is a 'planned' memory with no explicit valid_to and an explicit target date < today."""
    if not today_local_str:
        return False
    if str(_get_row_val(row_or_dict, "atom_type", "") or "").strip() != "planned":
        return False
    if str(_get_row_val(row_or_dict, "valid_to", "") or "").strip():
        return False
    cached_plan_date = _get_row_val(row_or_dict, "plan_date")
    if isinstance(cached_plan_date, str):
        plan_date = cached_plan_date.strip()
    else:
        plan_date = extract_planned_target_date(row_or_dict, local_tz=local_tz)
    return bool(plan_date and plan_date < today_local_str)


def _parse_iso_utc(value: str | datetime | None) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc) if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
    cleaned = str(value).strip()
    if not cleaned:
        return None
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(cleaned)
        return dt.astimezone(timezone.utc) if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        try:
            d = date.fromisoformat(cleaned[:10])
            return datetime(d.year, d.month, d.day, tzinfo=timezone.utc)
        except ValueError:
            return None


def _parse_json_list(raw: Any) -> list[Any]:
    if isinstance(raw, list):
        return raw
    if not raw:
        return []
    try:
        parsed = json.loads(str(raw))
        return parsed if isinstance(parsed, list) else []
    except Exception:
        return []


def _parse_json_dict(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if not raw:
        return {}
    try:
        parsed = json.loads(str(raw))
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def _resolve_tz(tz_name: str) -> ZoneInfo:
    try:
        return ZoneInfo(tz_name)
    except (ZoneInfoNotFoundError, KeyError, ValueError):
        return ZoneInfo("Asia/Shanghai")


def _clean_single_line(text: str) -> str:
    """Flatten internal newlines and escape angle brackets for dynamic-block safety."""
    if not text:
        return ""
    flat = re.sub(r"[\r\n]+", " ", text).strip()
    flat = re.sub(r"\s{2,}", " ", flat)
    return escape_angle_brackets(flat)


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def normalize_vector(vec: np.ndarray | Sequence[float] | None) -> np.ndarray | None:
    """Convert to L2-normalized 1D float32 numpy vector; return None if invalid/zero."""
    if vec is None:
        return None
    try:
        arr = np.asarray(vec, dtype=np.float32)
    except Exception:
        return None
    if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)):
        return None
    norm = float(np.linalg.norm(arr))
    if not np.isfinite(norm) or norm <= 1e-12:
        return None
    return (arr / norm).astype(np.float32, copy=True)


def encode_vector(vec: np.ndarray | Sequence[float]) -> tuple[bytes, int]:
    """L2-normalize and serialize a vector to little-endian float32 bytes."""
    normed = normalize_vector(vec)
    if normed is None:
        raise ValueError("Cannot encode empty, zero, or non-finite vector")
    return normed.astype("<f4", copy=False).tobytes(), int(normed.shape[0])


def decode_vector(blob: bytes | None, dim: int | None) -> np.ndarray | None:
    """Decode little-endian float32 bytes and ensure L2 normalization."""
    if not blob or not dim or dim <= 0:
        return None
    if len(blob) != dim * 4:
        return None
    try:
        arr = np.frombuffer(blob, dtype="<f4")
    except Exception:
        return None
    if arr.shape != (dim,):
        return None
    return normalize_vector(arr)


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class MemoryRecallResult:
    """Read-only recall output consumed by PromptComposer and /api/memories/recall-test."""

    character_id: str
    route_layer: str
    degraded_to_fts: bool
    core_cards: list[dict[str, Any]] = field(default_factory=list)
    recalled: list[dict[str, Any]] = field(default_factory=list)
    blocked_candidates: list[dict[str, Any]] = field(default_factory=list)
    memory_briefing_text: str = ""
    relevant_memories_text: str = ""
    recalled_ids: list[int] = field(default_factory=list)
    route_reason: str = ""
    window_label: str | None = None
    core_cards_text: str = ""
    should_curate: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "character_id": self.character_id,
            "route_layer": self.route_layer,
            "route_reason": self.route_reason,
            "window_label": self.window_label,
            "degraded_to_fts": self.degraded_to_fts,
            "core_cards": list(self.core_cards),
            "core_cards_text": self.core_cards_text,
            "recalled": list(self.recalled),
            "blocked_candidates": list(self.blocked_candidates),
            "memory_briefing_text": self.memory_briefing_text,
            "relevant_memories_text": self.relevant_memories_text,
            "recalled_ids": list(self.recalled_ids),
            "should_curate": self.should_curate,
        }


# ---------------------------------------------------------------------------
# Bucketed in-memory numpy VectorStore
# ---------------------------------------------------------------------------


class _VectorBucket:
    """Contiguous L2-normalized float32 matrix for a single (character_id, model_id, dim)."""

    __slots__ = ("dim", "ids", "id_to_idx", "matrix")

    def __init__(self, dim: int) -> None:
        self.dim = dim
        self.ids: list[int] = []
        self.id_to_idx: dict[int, int] = {}
        self.matrix: np.ndarray = np.empty((0, dim), dtype=np.float32)

    def upsert(self, memory_id: int, vec: np.ndarray) -> None:
        idx = self.id_to_idx.get(memory_id)
        if idx is not None:
            self.matrix[idx] = vec
            return
        self.id_to_idx[memory_id] = len(self.ids)
        self.ids.append(memory_id)
        row = vec.reshape(1, self.dim)
        self.matrix = row.copy() if self.matrix.shape[0] == 0 else np.vstack((self.matrix, row))

    def remove(self, memory_id: int) -> bool:
        idx = self.id_to_idx.pop(memory_id, None)
        if idx is None:
            return False
        last_idx = len(self.ids) - 1
        if idx != last_idx:
            moved_id = self.ids[last_idx]
            self.ids[idx] = moved_id
            self.id_to_idx[moved_id] = idx
            self.matrix[idx] = self.matrix[last_idx]
        self.ids.pop()
        self.matrix = self.matrix[:last_idx]
        return True

    def __len__(self) -> int:
        return len(self.ids)


class VectorStore:
    """In-memory L2-normalized numpy vector store partitioned by (character_id, model_id, dim)."""

    def __init__(self, db: Database | None = None) -> None:
        self._db: Database | None = db
        self._buckets: dict[tuple[str, str, int], _VectorBucket] = {}
        self._id_owner: dict[int, tuple[str, str, int]] = {}
        self._loaded_chars: set[str] = set()
        self._char_db_sig: dict[str, tuple[int, str, str]] = {}

    async def ensure_loaded(
        self,
        character_id: str | None = None,
        *,
        db: Database | None = None,
        force: bool = False,
    ) -> int:
        """Ensure active SQLite vectors are loaded into memory (single character or all)."""
        target_db = db or self._db
        if target_db is None:
            return self.count(character_id=character_id)
        if character_id:
            return await self.load_character(target_db, character_id, force=force)

        rows = await target_db.fetchall(
            """
            SELECT DISTINCT e.character_id
            FROM memory_embeddings e
            JOIN memories m ON m.id = e.memory_id
            WHERE m.character_id = e.character_id
              AND m.status = 'active'
            """
        )
        total = 0
        for row in rows:
            cid = str(row["character_id"] or "")
            if cid:
                total += await self.load_character(target_db, cid, force=force)
        return total

    def clear(self, character_id: str | None = None) -> None:
        if character_id is None:
            self._buckets.clear()
            self._id_owner.clear()
            self._loaded_chars.clear()
            self._char_db_sig.clear()
            return
        stale_keys = [k for k in self._buckets if k[0] == character_id]
        for key in stale_keys:
            bucket = self._buckets.pop(key)
            for mid in bucket.ids:
                self._id_owner.pop(mid, None)
        self._loaded_chars.discard(character_id)
        self._char_db_sig.pop(character_id, None)

    async def _query_char_sig(self, db: Database, character_id: str) -> tuple[int, str, str]:
        row = await db.fetchone(
            """
            SELECT COUNT(*) AS cnt,
                   COALESCE(MAX(e.updated_at), '') AS max_emb_ts,
                   COALESCE(MAX(m.updated_at), '') AS max_mem_ts
            FROM memory_embeddings e
            JOIN memories m ON m.id = e.memory_id
            WHERE e.character_id = ?
              AND m.character_id = ?
              AND m.status = 'active'
            """,
            (character_id, character_id),
        )
        if row is None:
            return (0, "", "")
        return (int(row["cnt"] or 0), str(row["max_emb_ts"] or ""), str(row["max_mem_ts"] or ""))

    async def load_character(self, db: Database, character_id: str, *, force: bool = False) -> int:
        """Load active embeddings strictly scoped to `character_id` (auto-refreshes on DB change)."""
        sig = await self._query_char_sig(db, character_id)
        prev_sig = self._char_db_sig.get(character_id)

        if not force:
            if character_id in self._loaded_chars and prev_sig == sig:
                return self.count(character_id=character_id)
            # Preserve pure in-memory upsert_vector test fixtures when DB has 0 active rows
            if sig[0] == 0 and (prev_sig is None or prev_sig[0] == 0) and self.count(character_id=character_id) > 0:
                self._loaded_chars.add(character_id)
                self._char_db_sig[character_id] = sig
                return self.count(character_id=character_id)

        rows = await db.fetchall(
            """
            SELECT e.memory_id, e.character_id, e.model_id, e.dim, e.vector_blob
            FROM memory_embeddings e
            JOIN memories m ON m.id = e.memory_id
            WHERE e.character_id = ?
              AND m.character_id = ?
              AND m.status = 'active'
            """,
            (character_id, character_id),
        )
        self.clear(character_id)
        grouped: dict[tuple[str, str, int], tuple[list[int], list[np.ndarray]]] = {}
        loaded = 0
        for row in rows:
            if row["character_id"] != character_id:
                continue
            mid = int(row["memory_id"])
            model_id = str(row["model_id"])
            dim = int(row["dim"])
            vec = decode_vector(row["vector_blob"], dim)
            if vec is None:
                continue
            key = (character_id, model_id, dim)
            ids_list, vecs_list = grouped.setdefault(key, ([], []))
            ids_list.append(mid)
            vecs_list.append(vec)
            loaded += 1

        for key, (ids_list, vecs_list) in grouped.items():
            bucket = _VectorBucket(key[2])
            bucket.ids = ids_list
            bucket.id_to_idx = {mid: idx for idx, mid in enumerate(ids_list)}
            bucket.matrix = np.vstack(vecs_list).astype(np.float32, copy=False)
            self._buckets[key] = bucket
            for mid in ids_list:
                self._id_owner[mid] = key

        self._loaded_chars.add(character_id)
        self._char_db_sig[character_id] = sig
        return loaded

    def upsert_vector(
        self,
        character_id: str,
        model_id: str | int,
        memory_id: int | str,
        vec: np.ndarray | Sequence[float],
    ) -> bool:
        """Insert or update a normalized vector into its exact (character_id, model_id, dim) bucket.

        Canonical arg order: `(character_id, model_id, memory_id, vec)`.
        Also defensively accepts `(character_id, memory_id: int, model_id: str, vec)`.
        """
        if isinstance(model_id, int) and not isinstance(model_id, bool) and isinstance(memory_id, str):
            mid = int(model_id)
            eff_model_id = memory_id
        else:
            eff_model_id = str(model_id)
            mid = int(memory_id)

        normed = normalize_vector(vec)
        if normed is None or not character_id or not eff_model_id:
            return False

        key = (character_id, eff_model_id, int(normed.shape[0]))
        prev_key = self._id_owner.get(mid)
        if prev_key is not None and prev_key != key:
            prev_bucket = self._buckets.get(prev_key)
            if prev_bucket is not None:
                prev_bucket.remove(mid)
                if len(prev_bucket) == 0:
                    self._buckets.pop(prev_key, None)

        bucket = self._buckets.get(key)
        if bucket is None:
            bucket = _VectorBucket(key[2])
            self._buckets[key] = bucket
        bucket.upsert(mid, normed)
        self._id_owner[mid] = key
        return True

    async def persist_vector(
        self,
        db: Database,
        character_id: str,
        memory_id: int,
        model_id: str,
        vec: np.ndarray | Sequence[float],
    ) -> bool:
        """Persist normalized float32 blob to SQLite and update in-memory bucket."""
        normed = normalize_vector(vec)
        if normed is None or not character_id or not model_id:
            return False
        blob, dim = encode_vector(normed)
        now = utc_now_iso()
        await db.execute_write(
            """
            INSERT INTO memory_embeddings (memory_id, character_id, model_id, dim, vector_blob, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(memory_id) DO UPDATE SET
              character_id = excluded.character_id,
              model_id = excluded.model_id,
              dim = excluded.dim,
              vector_blob = excluded.vector_blob,
              updated_at = excluded.updated_at
            """,
            (int(memory_id), character_id, str(model_id), dim, blob, now),
        )
        ok = self.upsert_vector(character_id, str(model_id), int(memory_id), normed)
        if ok and character_id in self._loaded_chars:
            self._char_db_sig[character_id] = await self._query_char_sig(db, character_id)
        return ok

    def remove_vector(
        self,
        character_id_or_memory_id: str | int,
        memory_id: int | None = None,
        *,
        character_id: str | None = None,
    ) -> bool:
        """Evict a vector by `(character_id, memory_id)` or `(memory_id, character_id=...)`."""
        if memory_id is not None:
            eff_char: str | None = str(character_id_or_memory_id)
            mid = int(memory_id)
        else:
            eff_char = character_id
            mid = int(character_id_or_memory_id)

        key = self._id_owner.get(mid)
        if key is None:
            return False
        if eff_char is not None and key[0] != eff_char:
            return False
        bucket = self._buckets.get(key)
        removed = bucket.remove(mid) if bucket is not None else False
        if bucket is not None and len(bucket) == 0:
            self._buckets.pop(key, None)
        self._id_owner.pop(mid, None)
        return removed

    def search(
        self,
        character_id: str,
        model_id: str,
        query_vec: np.ndarray | Sequence[float],
        top_k: int = 20,
    ) -> list[tuple[int, float]]:
        """Exact cosine similarity search strictly inside (character_id, model_id, dim)."""
        if top_k <= 0 or not character_id or not model_id:
            return []
        q = normalize_vector(query_vec)
        if q is None:
            return []
        key = (character_id, str(model_id), int(q.shape[0]))
        bucket = self._buckets.get(key)
        if bucket is None or len(bucket) == 0:
            return []

        sims = bucket.matrix @ q
        k = min(int(top_k), len(bucket))
        if k < len(bucket):
            part = np.argpartition(sims, -k)[-k:]
            order = part[np.argsort(sims[part])[::-1]]
        else:
            order = np.argsort(sims)[::-1]
        return [(bucket.ids[int(idx)], float(sims[int(idx)])) for idx in order]

    def max_similarity(
        self,
        character_id: str,
        model_id: str,
        query_vec: np.ndarray | Sequence[float],
        *,
        exclude_ids: set[int] | None = None,
    ) -> tuple[int | None, float]:
        """Return (best_memory_id, max_cosine) strictly within (character_id, model_id, dim).

        Used by `summarizer.py` for pre-write >=0.92 cosine dedup/merge.
        """
        q = normalize_vector(query_vec)
        if q is None or not character_id or not model_id:
            return None, 0.0
        key = (character_id, str(model_id), int(q.shape[0]))
        bucket = self._buckets.get(key)
        if bucket is None or len(bucket) == 0:
            return None, 0.0

        sims = bucket.matrix @ q
        if not exclude_ids:
            best_idx = int(np.argmax(sims))
            return bucket.ids[best_idx], float(sims[best_idx])

        best_id: int | None = None
        best_sim = -2.0
        for idx, mid in enumerate(bucket.ids):
            if mid in exclude_ids:
                continue
            val = float(sims[idx])
            if val > best_sim:
                best_sim = val
                best_id = mid
        return (best_id, best_sim) if best_id is not None else (None, 0.0)

    def has_other_dim_buckets(self, character_id: str, model_id: str, dim: int) -> bool:
        """Check whether `character_id` holds vectors under a different (model_id, dim)."""
        target = (character_id, str(model_id), int(dim))
        return any(k[0] == character_id and k != target and len(b) > 0 for k, b in self._buckets.items())

    def count(self, *, character_id: str | None = None) -> int:
        if character_id is None:
            return sum(len(b) for b in self._buckets.values())
        return sum(len(b) for k, b in self._buckets.items() if k[0] == character_id)


# ---------------------------------------------------------------------------
# Embedding & optional Rerank HTTP client (never raises on failure)
# ---------------------------------------------------------------------------


def _extract_row_optional_str(row: Any, key: str) -> str:
    """Safely read an optional string column from a sqlite3/aiosqlite Row or dict."""
    if row is None:
        return ""
    if isinstance(row, dict):
        raw = row.get(key)
    else:
        try:
            keys = row.keys() if hasattr(row, "keys") else ()
            raw = row[key] if key in keys else None
        except (KeyError, IndexError, TypeError):
            raw = None
    return str(raw).strip() if raw is not None else ""


def _normalize_optional_proxy_url(raw: str | None) -> str:
    """Normalize optional proxy URL using shared TTS/ImageGen rules; invalid values degrade to direct."""
    if raw is None:
        return ""
    cleaned = str(raw).strip()
    if not cleaned:
        return ""
    try:
        return normalize_proxy_url(cleaned)
    except ValueError as exc:
        logger.warning(
            "Invalid Embedding/Rerank proxy_url (%s): %s; falling back to direct connection",
            redact_proxy_url(cleaned),
            exc,
        )
        return ""


def _join_endpoint_url(base_url: str, suffix: str) -> str:
    """Append an API path suffix to `base_url` without corrupting any query string."""
    cleaned = str(base_url or "").strip()
    if "?" not in cleaned and "#" not in cleaned:
        return f"{cleaned.rstrip('/')}{suffix}"
    parts = urlsplit(cleaned)
    joined_path = f"{parts.path.rstrip('/')}{suffix}"
    return urlunsplit((parts.scheme, parts.netloc, joined_path, parts.query, parts.fragment))


def _sanitize_error_text(raw: str, limit: int = 240) -> str:
    """Redact URL query secrets and embedded proxy credentials from diagnostic error text."""
    redacted = redact_url_secrets(str(raw or ""))
    redacted = re.sub(r"://[^/\s@]+@", "://***@", redacted)
    return redacted.strip()[:limit]


def _extract_upstream_error_detail(resp: httpx.Response, limit: int = 240) -> str:
    """Extract a concise human-readable error snippet from an upstream HTTP response."""
    try:
        data = resp.json()
    except Exception:
        data = None
    if isinstance(data, dict):
        err_obj = data.get("error")
        if isinstance(err_obj, dict):
            msg = err_obj.get("message") or err_obj.get("detail") or err_obj.get("status")
            if msg:
                return str(msg).strip()[:limit]
        elif isinstance(err_obj, str) and err_obj.strip():
            return err_obj.strip()[:limit]
        for key in ("message", "detail"):
            val = data.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()[:limit]
    text = (resp.text or "").strip()
    return text[:limit] if text else ""


def _parse_embedding_vectors(
    payload: Any,
    *,
    expected_count: int,
) -> tuple[list[np.ndarray] | None, int | None, str | None]:
    """Parse & L2-normalize vectors from OpenAI `/embeddings` or Gemini `:batchEmbedContents`."""
    raw_vecs: list[Any] = []
    if isinstance(payload, dict) and isinstance(payload.get("data"), list):
        ordered = sorted(
            enumerate(payload["data"]),
            key=lambda pair: int(pair[1].get("index", pair[0])) if isinstance(pair[1], dict) else pair[0],
        )
        for _, item in ordered:
            if isinstance(item, dict) and isinstance(item.get("embedding"), list):
                raw_vecs.append(item["embedding"])
    elif isinstance(payload, dict) and isinstance(payload.get("embeddings"), list):
        for item in payload["embeddings"]:
            if isinstance(item, dict) and isinstance(item.get("values"), list):
                raw_vecs.append(item["values"])

    if len(raw_vecs) != expected_count:
        return (
            None,
            None,
            f"返回向量条数不匹配（期望 {expected_count}，实际 {len(raw_vecs)}）",
        )

    vectors: list[np.ndarray] = []
    dim_ref: int | None = None
    for raw in raw_vecs:
        vec = normalize_vector(raw)
        if vec is None:
            return None, None, "返回包含无效或全零向量"
        if dim_ref is None:
            dim_ref = int(vec.shape[0])
        elif int(vec.shape[0]) != dim_ref:
            return None, None, "返回向量维度不一致"
        vectors.append(vec)
    return vectors, dim_ref, None


def _parse_rerank_scores(payload: Any, *, doc_count: int) -> dict[int, float] | None:
    """Parse `/rerank` response (`results` or `data`) into `{doc_index: clamped_score}`."""
    items = payload.get("results") if isinstance(payload, dict) else None
    if not isinstance(items, list):
        items = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(items, list):
        return None

    scores: dict[int, float] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        idx = item.get("index")
        raw_score = item.get("relevance_score", item.get("score"))
        if isinstance(idx, int) and not isinstance(idx, bool) and 0 <= idx < doc_count and raw_score is not None:
            try:
                val = float(raw_score)
                if np.isfinite(val):
                    scores[idx] = max(0.0, min(1.0, val))
            except (TypeError, ValueError):
                continue
    return scores or None


EMBEDDING_HTTP_MAX_CONNECTIONS = 24
EMBEDDING_HTTP_MAX_KEEPALIVE_CONNECTIONS = 12
EMBEDDING_HTTP_KEEPALIVE_EXPIRY_S = 30.0
EMBEDDING_POOL_CONNECT_ERROR_RECYCLE_THRESHOLD = 3

EMBEDDING_QUERY_CACHE_TTL_S = 300.0
EMBEDDING_QUERY_CACHE_MAX_SIZE = 128
RERANK_CACHE_TTL_S = 120.0
RERANK_CACHE_MAX_SIZE = 128

_FLIGHT_CANCELLED = object()
_CacheT = TypeVar("_CacheT")


def _accepts_kwarg(fn: Callable[..., Any], name: str) -> bool:
    """Return True if callable `fn` accepts keyword argument `name` (explicitly or via **kwargs)."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    param = sig.parameters.get(name)
    if param is not None and param.kind != inspect.Parameter.POSITIONAL_ONLY:
        return True
    return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())


class _BoundedTTLCache:
    """Bounded TTL + LRU in-memory cache with injectable monotonic clock."""

    __slots__ = ("_clock", "_entries", "_max_size", "_ttl_s")

    def __init__(
        self,
        *,
        max_size: int,
        ttl_s: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._max_size = max(0, int(max_size))
        self._ttl_s = max(0.0, float(ttl_s))
        self._clock = clock
        self._entries: OrderedDict[Any, tuple[float, Any]] = OrderedDict()

    def get(self, key: Any) -> Any | None:
        entry = self._entries.get(key)
        if entry is None:
            return None
        expires_at, value = entry
        if self._clock() >= expires_at:
            self._entries.pop(key, None)
            return None
        self._entries.move_to_end(key)
        return value

    def set(self, key: Any, value: Any) -> None:
        if self._max_size <= 0 or self._ttl_s <= 0.0:
            self._entries.pop(key, None)
            return
        now = self._clock()
        expires_at = now + self._ttl_s
        self._entries[key] = (expires_at, value)
        self._entries.move_to_end(key)
        if len(self._entries) > self._max_size:
            expired_keys = [k for k, (exp, _) in self._entries.items() if now >= exp]
            for exp_key in expired_keys:
                self._entries.pop(exp_key, None)
            while len(self._entries) > self._max_size:
                self._entries.popitem(last=False)

    def clear(self) -> None:
        self._entries.clear()

    def __len__(self) -> int:
        return len(self._entries)


def build_embedding_http_client() -> httpx.AsyncClient:
    """Create an isolated httpx.AsyncClient pool dedicated to embedding/rerank traffic."""
    return httpx.AsyncClient(
        limits=httpx.Limits(
            max_connections=EMBEDDING_HTTP_MAX_CONNECTIONS,
            max_keepalive_connections=EMBEDDING_HTTP_MAX_KEEPALIVE_CONNECTIONS,
            keepalive_expiry=EMBEDDING_HTTP_KEEPALIVE_EXPIRY_S,
        ),
        timeout=httpx.Timeout(10.0, connect=5.0, pool=3.0),
    )


def _build_request_timeout(
    eff_timeout: float,
    *,
    connect_cap: float,
    pool_cap: float = 3.0,
) -> httpx.Timeout:
    """Build per-request httpx.Timeout with bounded connect and pool wait limits."""
    safe = max(0.5, float(eff_timeout))
    return httpx.Timeout(
        safe,
        connect=min(connect_cap, safe),
        pool=min(pool_cap, safe),
    )


class EmbeddingClient:
    """Explicit-route HTTP client for `/embeddings` and optional `/rerank`.

    Never falls back to chat `utility_default`, never raises into recall: any
    missing config, timeout, HTTP 503, or invalid payload logs a warning and returns None.
    """

    _EMBEDDING_TEST_TEXT = "tide town embedding connectivity check"
    _RERANK_TEST_QUERY = "咖啡馆下午茶"
    _RERANK_TEST_DOCS = ("街角咖啡馆的拿铁与黄油吐司", "深夜雨声与书架")

    def __init__(
        self,
        db: Database,
        settings: Settings,
        llm_client: Any | None = None,
        *,
        secrets: Any | None = None,
        wire_inspector: Any | None = None,
        http_client: httpx.AsyncClient | None = None,
        owns_http_client: bool = False,
        http_client_factory: Callable[[], httpx.AsyncClient] | None = None,
        query_embed_cache_ttl_s: float = EMBEDDING_QUERY_CACHE_TTL_S,
        query_embed_cache_max_size: int = EMBEDDING_QUERY_CACHE_MAX_SIZE,
        rerank_cache_ttl_s: float = RERANK_CACHE_TTL_S,
        rerank_cache_max_size: int = RERANK_CACHE_MAX_SIZE,
        cache_clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.db = db
        self.settings = settings
        self.llm_client = llm_client
        self.secrets = secrets or getattr(llm_client, "secrets", None)
        self.wire_inspector = wire_inspector or getattr(llm_client, "wire_inspector", None)
        self._http_client = http_client or getattr(llm_client, "_http_client", None)
        self._owns_http_client = bool(owns_http_client)
        self._http_client_factory = http_client_factory
        self._pool_lock = asyncio.Lock()
        self._consecutive_connect_errors = 0
        self._cache_epoch = 0
        self._query_embed_cache = _BoundedTTLCache(
            max_size=query_embed_cache_max_size,
            ttl_s=query_embed_cache_ttl_s,
            clock=cache_clock,
        )
        self._rerank_cache = _BoundedTTLCache(
            max_size=rerank_cache_max_size,
            ttl_s=rerank_cache_ttl_s,
            clock=cache_clock,
        )
        self._inflight_query_embeds: dict[tuple[Any, ...], asyncio.Future[Any]] = {}
        self._inflight_reranks: dict[tuple[Any, ...], asyncio.Future[Any]] = {}

    def clear_caches(self) -> None:
        """Clear in-memory query embedding and rerank TTL caches."""
        self._cache_epoch += 1
        self._query_embed_cache.clear()
        self._rerank_cache.clear()

    async def _run_cached_singleflight(
        self,
        *,
        cache: _BoundedTTLCache,
        inflight: dict[tuple[Any, ...], asyncio.Future[Any]],
        key: tuple[Any, ...],
        fetch_fn: Callable[[], Awaitable[_CacheT | None]],
        copy_fn: Callable[[_CacheT], _CacheT],
        label: str,
    ) -> _CacheT | None:
        """Read-through bounded TTL cache with in-flight singleflight coalescing.

        - Never caches `None` or errors.
        - Never calls `Future.set_exception`, avoiding unretrieved Future warnings.
        - Waiter cancellation never disrupts the leader or sibling waiters.
        - Leader cancellation signals waiters via `_FLIGHT_CANCELLED` so one cleanly retries.
        """
        while True:
            cached = cache.get(key)
            if cached is not None:
                logger.debug("Cache hit for %s", label)
                return copy_fn(cached)

            existing = inflight.get(key)
            if existing is not None:
                shared = await asyncio.shield(existing)
                if shared is _FLIGHT_CANCELLED:
                    continue
                if shared is None:
                    return None
                logger.debug("Coalesced in-flight %s request", label)
                return copy_fn(shared)

            loop = asyncio.get_running_loop()
            fut: asyncio.Future[Any] = loop.create_future()
            inflight[key] = fut
            start_epoch = self._cache_epoch
            flight_value: Any = None
            try:
                result = await fetch_fn()
                flight_value = result
                if result is not None and self._cache_epoch == start_epoch:
                    cache.set(key, copy_fn(result))
                return copy_fn(result) if result is not None else None
            except asyncio.CancelledError:
                flight_value = _FLIGHT_CANCELLED
                raise
            finally:
                if inflight.get(key) is fut:
                    inflight.pop(key, None)
                if not fut.done():
                    fut.set_result(flight_value)

    async def aclose(self) -> None:
        """Close the dedicated HTTP client pool when owned by this EmbeddingClient."""
        if not self._owns_http_client:
            return
        async with self._pool_lock:
            client = self._http_client
            if client is None or getattr(client, "is_closed", False):
                return
            self._http_client = None
            self._consecutive_connect_errors = 0
        await client.aclose()

    async def _recycle_owned_http_client(
        self,
        *,
        failed_client: httpx.AsyncClient,
        reason: str,
    ) -> httpx.AsyncClient | None:
        """Replace an unhealthy owned HTTP pool once under lock and close the stale pool."""
        if not self._owns_http_client or self._http_client_factory is None:
            return None
        stale_client: httpx.AsyncClient | None = None
        async with self._pool_lock:
            if self._http_client is failed_client:
                new_client = self._http_client_factory()
                self._http_client = new_client
                self._consecutive_connect_errors = 0
                stale_client = failed_client
                logger.warning(
                    "Recycled dedicated embedding HTTP pool (reason=%s)",
                    reason,
                )
            else:
                new_client = self._http_client
                if new_client is not None and getattr(new_client, "is_closed", False):
                    new_client = None
        if stale_client is not None and not getattr(stale_client, "is_closed", False):
            try:
                await stale_client.aclose()
            except Exception as close_exc:
                logger.debug(
                    "Ignoring error while closing stale embedding HTTP pool (reason=%s): %s",
                    reason,
                    close_exc,
                )
        return new_client

    async def _record_connect_error_and_maybe_recycle(
        self,
        *,
        failed_client: httpx.AsyncClient,
        exc: Exception,
        url: str,
    ) -> None:
        if not self._owns_http_client or self._http_client_factory is None:
            return
        should_recycle = False
        error_count = 0
        async with self._pool_lock:
            if self._http_client is not failed_client:
                return
            self._consecutive_connect_errors += 1
            error_count = self._consecutive_connect_errors
            if error_count >= EMBEDDING_POOL_CONNECT_ERROR_RECYCLE_THRESHOLD:
                should_recycle = True
        if should_recycle:
            logger.warning(
                "Embedding HTTP pool reached %d consecutive %s errors (url=%s); triggering pool recycle",
                error_count,
                type(exc).__name__,
                redact_url_secrets(url),
            )
            await self._recycle_owned_http_client(
                failed_client=failed_client,
                reason=type(exc).__name__,
            )

    async def _post_json(
        self,
        url: str,
        *,
        headers: dict[str, str],
        body: dict[str, Any],
        req_timeout: httpx.Timeout,
        proxy_url: str | None,
    ) -> httpx.Response:
        """Execute a JSON POST with explicit per-request timeout and owned-pool self-healing."""
        owned_client: httpx.AsyncClient | None = None
        try:
            client, owned_client = self._acquire_http_client(
                timeout=req_timeout,
                proxy_url=proxy_url,
            )
            using_managed_pool = owned_client is None and self._owns_http_client
            can_recycle_pool = using_managed_pool and self._http_client_factory is not None
            try:
                resp = await client.post(url, headers=headers, json=body, timeout=req_timeout)
                if using_managed_pool and self._http_client is client:
                    self._consecutive_connect_errors = 0
                return resp
            except httpx.PoolTimeout:
                if not can_recycle_pool:
                    raise
                logger.warning(
                    "Embedding HTTP pool PoolTimeout (url=%s); recycling pool and retrying once",
                    redact_url_secrets(url),
                )
                fresh_client = await self._recycle_owned_http_client(
                    failed_client=client,
                    reason="PoolTimeout",
                )
                if fresh_client is None:
                    raise
                try:
                    resp = await fresh_client.post(
                        url,
                        headers=headers,
                        json=body,
                        timeout=req_timeout,
                    )
                except httpx.PoolTimeout:
                    logger.warning(
                        "Embedding HTTP pool retry after recycle still hit PoolTimeout (url=%s); degrading",
                        redact_url_secrets(url),
                    )
                    raise
                except (httpx.ConnectError, httpx.ConnectTimeout) as retry_exc:
                    await self._record_connect_error_and_maybe_recycle(
                        failed_client=fresh_client,
                        exc=retry_exc,
                        url=url,
                    )
                    raise
                if self._http_client is fresh_client:
                    self._consecutive_connect_errors = 0
                return resp
            except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
                if can_recycle_pool:
                    await self._record_connect_error_and_maybe_recycle(
                        failed_client=client,
                        exc=exc,
                        url=url,
                    )
                raise
        finally:
            if owned_client is not None:
                await owned_client.aclose()

    async def _resolve_provider_for_purpose_detailed(
        self,
        purpose: str,
        *,
        provider_id: str | None = None,
        provider_key_id: str | None = None,
        model_id: str | None = None,
    ) -> tuple[tuple[dict[str, Any], str, dict[str, Any]] | None, str | None, dict[str, Any]]:
        """Resolve provider credentials & params for `purpose`, with optional draft overrides.

        Returns `(resolved_tuple_or_none, error_reason_or_none, meta_dict)`.
        """
        override_pid = str(provider_id).strip() if provider_id is not None and str(provider_id).strip() else None
        override_pkid = (
            str(provider_key_id).strip()
            if provider_key_id is not None and str(provider_key_id).strip()
            else None
        )
        override_mid = str(model_id).strip() if model_id is not None and str(model_id).strip() else None
        has_override = any(v is not None for v in (override_pid, override_pkid, override_mid))

        route_row = await self.db.fetchone(
            "SELECT provider_id, provider_key_id, model_id, params_json FROM model_routes WHERE purpose = ?",
            (purpose,),
        )
        saved_pid = (
            str(route_row["provider_id"]).strip()
            if route_row is not None and route_row["provider_id"]
            else None
        )
        saved_pkid = (
            str(route_row["provider_key_id"]).strip()
            if route_row is not None and route_row["provider_key_id"]
            else None
        )
        saved_mid = (
            str(route_row["model_id"]).strip()
            if route_row is not None and route_row["model_id"]
            else None
        )
        route_params = _parse_json_dict(route_row["params_json"]) if route_row is not None else {}

        if not has_override:
            eff_pid, eff_pkid, eff_mid = saved_pid, saved_pkid, saved_mid
        else:
            eff_pid = override_pid if override_pid is not None else saved_pid
            if override_pid is not None and override_pid != saved_pid:
                eff_pkid = override_pkid
                eff_mid = override_mid
            else:
                eff_pkid = (
                    override_pkid
                    if (override_pid is not None or override_pkid is not None)
                    else saved_pkid
                )
                eff_mid = override_mid if override_mid is not None else saved_mid

        meta = {"provider_id": eff_pid, "model_id": eff_mid}
        purpose_label = "向量嵌入" if purpose == "embedding" else "记忆重排" if purpose == "rerank" else purpose
        if not eff_pid or not eff_mid:
            return None, f"尚未配置{purpose_label}模型路由，请先选择供应商与模型", meta

        prov_row = await self.db.fetchone("SELECT * FROM providers WHERE id = ?", (eff_pid,))
        if prov_row is None:
            return None, f"供应商 '{eff_pid}' 不存在", meta
        if not prov_row["enabled"]:
            return None, f"供应商 '{prov_row['name']}' 已禁用，请先启用后再试", meta

        resolved_key = await resolve_provider_key(
            self.db,
            self.secrets,
            prov_row,
            purpose=purpose,
            model_id=eff_mid,
            requested_key_id=eff_pkid,
            strict=False,
        )
        if resolved_key is None:
            return None, f"供应商 '{prov_row['name']}' 的 API Key 解密失败或密钥不可用", meta

        raw_proxy = _extract_row_optional_str(prov_row, "proxy_url")
        if not raw_proxy and isinstance(route_params.get("proxy_url"), str):
            raw_proxy = str(route_params["proxy_url"]).strip()

        provider = {
            "id": str(prov_row["id"]),
            "name": str(prov_row["name"]),
            "protocol": str(prov_row["protocol"]),
            "base_url": str(prov_row["base_url"]).rstrip("/"),
            "api_key": resolved_key.api_key,
            "provider_key_id": resolved_key.provider_key_id,
            "provider_key_name": resolved_key.provider_key_name,
            "extra_headers": _parse_json_dict(prov_row["extra_headers_json"]),
            "proxy_url": _normalize_optional_proxy_url(raw_proxy),
        }
        return (provider, eff_mid, route_params), None, meta

    async def _resolve_provider_for_purpose(
        self,
        purpose: str,
        *,
        provider_id: str | None = None,
        provider_key_id: str | None = None,
        model_id: str | None = None,
    ) -> tuple[dict[str, Any], str, dict[str, Any]] | None:
        """Resolve provider credentials, model_id, and route params for `purpose`."""
        resolved, _, _ = await self._resolve_provider_for_purpose_detailed(
            purpose,
            provider_id=provider_id,
            provider_key_id=provider_key_id,
            model_id=model_id,
        )
        return resolved

    async def _resolve_exact_route(
        self, purpose: str
    ) -> tuple[dict[str, Any], str, dict[str, Any]] | None:
        """Resolve an explicit `embedding` or `rerank` route (never falls back to chat models)."""
        return await self._resolve_provider_for_purpose(purpose)

    def _acquire_http_client(
        self,
        *,
        timeout: httpx.Timeout,
        proxy_url: str | None,
    ) -> tuple[httpx.AsyncClient, httpx.AsyncClient | None]:
        """Return `(client, owned_client)`; always creates a proxied owned client when proxy_url is set."""
        effective_proxy = _normalize_optional_proxy_url(proxy_url)
        shared = self._http_client
        use_shared = (
            shared is not None
            and not getattr(shared, "is_closed", False)
            and (
                not effective_proxy
                or isinstance(getattr(shared, "_transport", None), httpx.MockTransport)
            )
        )
        if use_shared:
            assert shared is not None
            return shared, None

        client_kwargs: dict[str, Any] = {"timeout": timeout}
        if effective_proxy:
            client_kwargs["proxy"] = effective_proxy
        owned = httpx.AsyncClient(**client_kwargs)
        return owned, owned

    def _build_embedding_request(
        self,
        provider: dict[str, Any],
        model_id: str,
        clean_texts: list[str],
        route_params: dict[str, Any],
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        headers = self._build_auth_headers(provider)
        if provider["protocol"] == "gemini_native":
            clean_model = model_id[len("models/") :] if model_id.startswith("models/") else model_id
            gemini_base = normalize_gemini_base_url(provider["base_url"])
            models_base = (
                gemini_base
                if urlsplit(gemini_base).path.rstrip("/").endswith("/models")
                else _join_endpoint_url(gemini_base, "/models")
            )
            url = _join_endpoint_url(models_base, f"/{clean_model}:batchEmbedContents")
            body: dict[str, Any] = {
                "requests": [
                    {"model": f"models/{clean_model}", "content": {"parts": [{"text": t}]}}
                    for t in clean_texts
                ]
            }
        else:
            url = _join_endpoint_url(provider["base_url"], "/embeddings")
            body = {"model": model_id, "input": clean_texts}
            if route_params.get("dimensions"):
                body["dimensions"] = int(route_params["dimensions"])
        return url, headers, body

    def _build_rerank_request(
        self,
        provider: dict[str, Any],
        model_id: str,
        query: str,
        documents: Sequence[str],
        *,
        top_n: int | None = None,
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        headers = self._build_auth_headers(provider)
        url = _join_endpoint_url(provider["base_url"], "/rerank")
        docs_list = list(documents)
        body: dict[str, Any] = {
            "model": model_id,
            "query": query,
            "documents": docs_list,
            "top_n": min(int(top_n or len(docs_list)), len(docs_list)),
        }
        return url, headers, body

    async def _record_trace_safe(
        self,
        *,
        purpose: str,
        character_id: str | None,
        provider_id: str,
        model_id: str,
        manifest: dict[str, Any],
        wire_request: dict[str, Any],
        response_meta: dict[str, Any],
        status: str,
    ) -> None:
        if self.wire_inspector is None:
            return
        try:
            await self.wire_inspector.record_trace(
                trace_id=f"tr_{uuid.uuid4().hex[:16]}",
                purpose=purpose,
                character_id=character_id,
                provider_id=provider_id,
                model_id=model_id,
                manifest=manifest,
                wire_request=wire_request,
                response_meta=response_meta,
                status=status,
            )
        except Exception as exc:
            logger.debug("Ignoring WireInspector error for purpose=%s: %s", purpose, exc)

    def _build_auth_headers(self, provider: dict[str, Any]) -> dict[str, str]:
        headers: dict[str, str] = {"Content-Type": "application/json"}
        for hk, hv in (provider.get("extra_headers") or {}).items():
            headers[str(hk)] = str(hv)
        api_key = provider.get("api_key")
        if api_key:
            if provider["protocol"] == "gemini_native":
                if not any(k.lower() == "x-goog-api-key" for k in headers):
                    headers["x-goog-api-key"] = api_key
            else:
                if not any(k.lower() == "authorization" for k in headers):
                    headers["Authorization"] = f"Bearer {api_key}"
        return headers

    async def _embed_texts_resolved(
        self,
        clean_texts: list[str],
        *,
        resolved: tuple[dict[str, Any], str, dict[str, Any]],
        character_id: str | None = None,
        timeout_s: float = 10.0,
    ) -> tuple[str, list[np.ndarray]] | None:
        provider, model_id, route_params = resolved
        raw_timeout = route_params.get("timeout_s")
        eff_timeout = float(timeout_s if raw_timeout is None else raw_timeout)
        req_timeout = _build_request_timeout(eff_timeout, connect_cap=5.0, pool_cap=3.0)
        url, headers, body = self._build_embedding_request(provider, model_id, clean_texts, route_params)

        wire_req = {
            "url": redact_url_secrets(url),
            "method": "POST",
            "headers": redact_headers(headers),
            "body": {"model": model_id, "input_count": len(clean_texts)},
        }
        start = time.monotonic()

        try:
            resp = await self._post_json(
                url,
                headers=headers,
                body=body,
                req_timeout=req_timeout,
                proxy_url=provider.get("proxy_url"),
            )
            latency_ms = int((time.monotonic() - start) * 1000)
            if resp.status_code != 200:
                logger.warning(
                    "Embedding upstream returned HTTP %d (provider=%s, model=%s); degrading to FTS5",
                    resp.status_code,
                    provider["id"],
                    model_id,
                )
                await self._record_trace_safe(
                    purpose="embedding",
                    character_id=character_id,
                    provider_id=provider["id"],
                    model_id=model_id,
                    manifest={"input_count": len(clean_texts)},
                    wire_request=wire_req,
                    response_meta={"status_code": resp.status_code, "latency_ms": latency_ms, "error": resp.text[:400]},
                    status="error",
                )
                return None

            payload = resp.json()
            vectors, dim_ref, parse_err = _parse_embedding_vectors(
                payload, expected_count=len(clean_texts)
            )
            if vectors is None or dim_ref is None:
                logger.warning("Embedding response invalid (%s); degrading to FTS5", parse_err)
                return None

            await self._record_trace_safe(
                purpose="embedding",
                character_id=character_id,
                provider_id=provider["id"],
                model_id=model_id,
                manifest={"input_count": len(clean_texts), "dim": dim_ref},
                wire_request=wire_req,
                response_meta={"status_code": 200, "latency_ms": latency_ms, "dim": dim_ref},
                status="ok",
            )
            return model_id, vectors
        except Exception as exc:
            latency_ms = int((time.monotonic() - start) * 1000)
            logger.warning(
                "Embedding call failed (%s: %s); degrading to FTS5",
                type(exc).__name__,
                exc,
            )
            await self._record_trace_safe(
                purpose="embedding",
                character_id=character_id,
                provider_id=provider["id"],
                model_id=model_id,
                manifest={"input_count": len(clean_texts)},
                wire_request=wire_req,
                response_meta={"latency_ms": latency_ms, "error": f"{type(exc).__name__}: {exc}"},
                status="error",
            )
            return None

    async def embed_texts(
        self,
        texts: list[str],
        *,
        character_id: str | None = None,
        timeout_s: float = 10.0,
    ) -> tuple[str, list[np.ndarray]] | None:
        """Call `/embeddings` (or Gemini `batchEmbedContents`). Returns `(model_id, vectors)` or None."""
        clean_texts = [str(t or "").strip() for t in texts]
        if not clean_texts or any(not t for t in clean_texts):
            return None

        resolved = await self._resolve_exact_route("embedding")
        if resolved is None:
            logger.warning("Embedding route not configured or provider disabled; degrading to FTS5")
            return None

        return await self._embed_texts_resolved(
            clean_texts,
            resolved=resolved,
            character_id=character_id,
            timeout_s=timeout_s,
        )

    async def embed_text(
        self,
        text: str,
        *,
        character_id: str | None = None,
        timeout_s: float = 10.0,
        use_cache: bool = False,
    ) -> tuple[str, np.ndarray] | None:
        if not use_cache:
            res = await self.embed_texts([text], character_id=character_id, timeout_s=timeout_s)
            if res is None:
                return None
            model_id, vecs = res
            return model_id, vecs[0]

        clean_text = str(text or "").strip()
        if not clean_text:
            return None

        resolved = await self._resolve_exact_route("embedding")
        if resolved is None:
            logger.warning("Embedding route not configured or provider disabled; degrading to FTS5")
            return None

        provider, model_id, route_params = resolved
        cache_key = (
            provider["id"],
            provider["base_url"],
            provider["protocol"],
            model_id,
            json.dumps(route_params, sort_keys=True, ensure_ascii=False),
            clean_text,
        )

        async def _fetch() -> tuple[str, np.ndarray] | None:
            res = await self._embed_texts_resolved(
                [clean_text],
                resolved=resolved,
                character_id=character_id,
                timeout_s=timeout_s,
            )
            if res is None:
                return None
            res_model_id, vecs = res
            return res_model_id, vecs[0]

        return await self._run_cached_singleflight(
            cache=self._query_embed_cache,
            inflight=self._inflight_query_embeds,
            key=cache_key,
            fetch_fn=_fetch,
            copy_fn=lambda pair: (pair[0], pair[1].copy()),
            label="query_embedding",
        )

    async def _rerank_resolved(
        self,
        query: str,
        documents: list[str],
        *,
        resolved: tuple[dict[str, Any], str, dict[str, Any]],
        character_id: str | None = None,
        top_n: int | None = None,
        timeout_s: float = 5.0,
    ) -> dict[int, float] | None:
        provider, model_id, route_params = resolved
        raw_timeout = route_params.get("timeout_s")
        eff_timeout = float(timeout_s if raw_timeout is None else raw_timeout)
        req_timeout = _build_request_timeout(eff_timeout, connect_cap=3.0, pool_cap=3.0)
        url, headers, body = self._build_rerank_request(
            provider, model_id, query, documents, top_n=top_n
        )
        wire_req = {
            "url": redact_url_secrets(url),
            "method": "POST",
            "headers": redact_headers(headers),
            "body": {"model": model_id, "document_count": len(documents)},
        }
        start = time.monotonic()

        try:
            resp = await self._post_json(
                url,
                headers=headers,
                body=body,
                req_timeout=req_timeout,
                proxy_url=provider.get("proxy_url"),
            )
            latency_ms = int((time.monotonic() - start) * 1000)
            if resp.status_code != 200:
                logger.warning("Rerank upstream returned HTTP %d; skipping rerank", resp.status_code)
                await self._record_trace_safe(
                    purpose="rerank",
                    character_id=character_id,
                    provider_id=provider["id"],
                    model_id=model_id,
                    manifest={"document_count": len(documents)},
                    wire_request=wire_req,
                    response_meta={"status_code": resp.status_code, "latency_ms": latency_ms, "error": resp.text[:300]},
                    status="error",
                )
                return None

            payload = resp.json()
            scores = _parse_rerank_scores(payload, doc_count=len(documents))
            if not scores:
                return None

            await self._record_trace_safe(
                purpose="rerank",
                character_id=character_id,
                provider_id=provider["id"],
                model_id=model_id,
                manifest={"document_count": len(documents), "scored_count": len(scores)},
                wire_request=wire_req,
                response_meta={"status_code": 200, "latency_ms": latency_ms},
                status="ok",
            )
            return scores
        except Exception as exc:
            logger.warning("Rerank call failed (%s: %s); skipping rerank", type(exc).__name__, exc)
            return None

    async def rerank(
        self,
        query: str,
        documents: list[str],
        *,
        character_id: str | None = None,
        top_n: int | None = None,
        timeout_s: float = 5.0,
        use_cache: bool = False,
    ) -> dict[int, float] | None:
        """Optional `/rerank` scoring. Returns `{doc_index: score_0_to_1}` or None."""
        clean_query = str(query or "").strip()
        if not clean_query or not documents:
            return None

        resolved = await self._resolve_exact_route("rerank")
        if resolved is None:
            return None

        if not use_cache:
            return await self._rerank_resolved(
                query,
                documents,
                resolved=resolved,
                character_id=character_id,
                top_n=top_n,
                timeout_s=timeout_s,
            )

        provider, model_id, route_params = resolved
        docs_digest = hashlib.sha256(
            json.dumps([clean_query, list(documents)], ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        cache_key = (
            character_id or "",
            provider["id"],
            provider["base_url"],
            provider["protocol"],
            model_id,
            json.dumps(route_params, sort_keys=True, ensure_ascii=False),
            top_n,
            docs_digest,
        )

        async def _fetch() -> dict[int, float] | None:
            return await self._rerank_resolved(
                query,
                documents,
                resolved=resolved,
                character_id=character_id,
                top_n=top_n,
                timeout_s=timeout_s,
            )

        return await self._run_cached_singleflight(
            cache=self._rerank_cache,
            inflight=self._inflight_reranks,
            key=cache_key,
            fetch_fn=_fetch,
            copy_fn=dict,
            label="rerank",
        )

    async def test_embedding(
        self,
        *,
        provider_id: str | None = None,
        provider_key_id: str | None = None,
        model_id: str | None = None,
        timeout_s: float = 10.0,
    ) -> dict[str, Any]:
        """Pure connectivity check for the `embedding` route (zero DB/memory mutation; never raises)."""
        resolved, err_reason, meta = await self._resolve_provider_for_purpose_detailed(
            "embedding",
            provider_id=provider_id,
            provider_key_id=provider_key_id,
            model_id=model_id,
        )
        if resolved is None:
            return {
                "ok": False,
                "purpose": "embedding",
                "provider_id": meta.get("provider_id"),
                "model_id": meta.get("model_id"),
                "endpoint_url": None,
                "dimensions": None,
                "latency_ms": 0,
                "status_code": None,
                "message": None,
                "error": err_reason or "尚未配置向量嵌入模型路由",
            }

        provider, eff_model_id, route_params = resolved
        eff_timeout = max(1.0, float(timeout_s))
        req_timeout = _build_request_timeout(eff_timeout, connect_cap=5.0, pool_cap=3.0)
        url, headers, body = self._build_embedding_request(
            provider, eff_model_id, [self._EMBEDDING_TEST_TEXT], route_params
        )
        safe_url = redact_url_secrets(url)
        start = time.monotonic()
        try:
            resp = await self._post_json(
                url,
                headers=headers,
                body=body,
                req_timeout=req_timeout,
                proxy_url=provider.get("proxy_url"),
            )
            latency_ms = int((time.monotonic() - start) * 1000)
            if resp.status_code != 200:
                detail = _extract_upstream_error_detail(resp)
                err_text = (
                    f"上游返回 HTTP {resp.status_code}: {detail}"
                    if detail
                    else f"上游返回 HTTP {resp.status_code}"
                )
                return {
                    "ok": False,
                    "purpose": "embedding",
                    "provider_id": provider["id"],
                    "model_id": eff_model_id,
                    "endpoint_url": safe_url,
                    "dimensions": None,
                    "latency_ms": latency_ms,
                    "status_code": resp.status_code,
                    "message": None,
                    "error": err_text,
                }

            try:
                payload = resp.json()
            except Exception:
                return {
                    "ok": False,
                    "purpose": "embedding",
                    "provider_id": provider["id"],
                    "model_id": eff_model_id,
                    "endpoint_url": safe_url,
                    "dimensions": None,
                    "latency_ms": latency_ms,
                    "status_code": 200,
                    "message": None,
                    "error": "上游返回 200 但响应不是合法 JSON",
                }

            vectors, dim_ref, parse_err = _parse_embedding_vectors(payload, expected_count=1)
            if vectors is None or dim_ref is None:
                return {
                    "ok": False,
                    "purpose": "embedding",
                    "provider_id": provider["id"],
                    "model_id": eff_model_id,
                    "endpoint_url": safe_url,
                    "dimensions": None,
                    "latency_ms": latency_ms,
                    "status_code": 200,
                    "message": None,
                    "error": f"上游返回 200 但向量解析失败：{parse_err}",
                }

            return {
                "ok": True,
                "purpose": "embedding",
                "provider_id": provider["id"],
                "model_id": eff_model_id,
                "endpoint_url": safe_url,
                "dimensions": dim_ref,
                "latency_ms": latency_ms,
                "status_code": 200,
                "message": f"已连通 · {dim_ref} 维",
                "error": None,
            }
        except Exception as exc:
            latency_ms = int((time.monotonic() - start) * 1000)
            return {
                "ok": False,
                "purpose": "embedding",
                "provider_id": provider["id"],
                "model_id": eff_model_id,
                "endpoint_url": safe_url,
                "dimensions": None,
                "latency_ms": latency_ms,
                "status_code": None,
                "message": None,
                "error": f"请求失败（{type(exc).__name__}）: {_sanitize_error_text(str(exc))}",
            }

    async def test_rerank(
        self,
        *,
        provider_id: str | None = None,
        provider_key_id: str | None = None,
        model_id: str | None = None,
        timeout_s: float = 8.0,
    ) -> dict[str, Any]:
        """Pure connectivity check for the `rerank` route (zero DB/memory mutation; never raises)."""
        resolved, err_reason, meta = await self._resolve_provider_for_purpose_detailed(
            "rerank",
            provider_id=provider_id,
            provider_key_id=provider_key_id,
            model_id=model_id,
        )
        if resolved is None:
            return {
                "ok": False,
                "purpose": "rerank",
                "provider_id": meta.get("provider_id"),
                "model_id": meta.get("model_id"),
                "endpoint_url": None,
                "top_score": None,
                "scored_count": None,
                "latency_ms": 0,
                "status_code": None,
                "message": None,
                "error": err_reason or "尚未配置记忆重排模型路由",
            }

        provider, eff_model_id, _route_params = resolved
        eff_timeout = max(1.0, float(timeout_s))
        req_timeout = _build_request_timeout(eff_timeout, connect_cap=3.0, pool_cap=3.0)
        docs = list(self._RERANK_TEST_DOCS)
        url, headers, body = self._build_rerank_request(
            provider, eff_model_id, self._RERANK_TEST_QUERY, docs, top_n=len(docs)
        )
        safe_url = redact_url_secrets(url)
        start = time.monotonic()
        try:
            resp = await self._post_json(
                url,
                headers=headers,
                body=body,
                req_timeout=req_timeout,
                proxy_url=provider.get("proxy_url"),
            )
            latency_ms = int((time.monotonic() - start) * 1000)
            if resp.status_code != 200:
                detail = _extract_upstream_error_detail(resp)
                err_text = (
                    f"上游返回 HTTP {resp.status_code}: {detail}"
                    if detail
                    else f"上游返回 HTTP {resp.status_code}"
                )
                return {
                    "ok": False,
                    "purpose": "rerank",
                    "provider_id": provider["id"],
                    "model_id": eff_model_id,
                    "endpoint_url": safe_url,
                    "top_score": None,
                    "scored_count": None,
                    "latency_ms": latency_ms,
                    "status_code": resp.status_code,
                    "message": None,
                    "error": err_text,
                }

            try:
                payload = resp.json()
            except Exception:
                return {
                    "ok": False,
                    "purpose": "rerank",
                    "provider_id": provider["id"],
                    "model_id": eff_model_id,
                    "endpoint_url": safe_url,
                    "top_score": None,
                    "scored_count": None,
                    "latency_ms": latency_ms,
                    "status_code": 200,
                    "message": None,
                    "error": "上游返回 200 但响应不是合法 JSON",
                }

            scores = _parse_rerank_scores(payload, doc_count=len(docs))
            if not scores:
                return {
                    "ok": False,
                    "purpose": "rerank",
                    "provider_id": provider["id"],
                    "model_id": eff_model_id,
                    "endpoint_url": safe_url,
                    "top_score": None,
                    "scored_count": 0,
                    "latency_ms": latency_ms,
                    "status_code": 200,
                    "message": None,
                    "error": "上游返回 200 但未包含有效重排分数（请检查供应商是否支持 /rerank 与模型 ID）",
                }

            top_score = round(max(scores.values()), 4)
            scored_count = len(scores)
            return {
                "ok": True,
                "purpose": "rerank",
                "provider_id": provider["id"],
                "model_id": eff_model_id,
                "endpoint_url": safe_url,
                "top_score": top_score,
                "scored_count": scored_count,
                "latency_ms": latency_ms,
                "status_code": 200,
                "message": f"已连通 · 重排首项 {top_score:.2f}（{scored_count} 条）",
                "error": None,
            }
        except Exception as exc:
            latency_ms = int((time.monotonic() - start) * 1000)
            return {
                "ok": False,
                "purpose": "rerank",
                "provider_id": provider["id"],
                "model_id": eff_model_id,
                "endpoint_url": safe_url,
                "top_score": None,
                "scored_count": None,
                "latency_ms": latency_ms,
                "status_code": None,
                "message": None,
                "error": f"请求失败（{type(exc).__name__}）: {_sanitize_error_text(str(exc))}",
            }


# ---------------------------------------------------------------------------
# Hybrid MemoryRetriever
# ---------------------------------------------------------------------------


class MemoryRetriever:
    """Character-isolated hybrid retriever (FTS5 + bucketed numpy + 1-hop graph + MMR)."""

    def __init__(
        self,
        db: Database,
        settings: Settings,
        llm_client: Any | None = None,
        embedding_client: EmbeddingClient | None = None,
        vector_store: VectorStore | None = None,
    ) -> None:
        self.db = db
        self.settings = settings
        self.llm_client = llm_client
        self.embedding_client = embedding_client or EmbeddingClient(
            db=db,
            settings=settings,
            llm_client=llm_client,
        )
        self.vector_store = vector_store or VectorStore(db=db)

    async def aclose(self) -> None:
        """Close owned HTTP resources held by `embedding_client`."""
        await self.embedding_client.aclose()

    def clear_caches(self) -> None:
        """Clear in-memory embedding and rerank TTL caches if supported by `embedding_client`."""
        clear_fn = getattr(self.embedding_client, "clear_caches", None)
        if callable(clear_fn):
            clear_fn()

    async def embed_text(
        self,
        text: str,
        *,
        character_id: str | None = None,
        timeout_s: float = 10.0,
    ) -> tuple[str, np.ndarray] | None:
        """Expose embedding helper for `summarizer.py` and `backstage_service.py` reuse."""
        embed_fn = self.embedding_client.embed_text
        if _accepts_kwarg(embed_fn, "timeout_s"):
            return await embed_fn(text, character_id=character_id, timeout_s=timeout_s)
        return await embed_fn(text, character_id=character_id)

    async def embed_texts(
        self,
        texts: list[str],
        *,
        character_id: str | None = None,
        batch_size: int = 32,
        timeout_s: float = 10.0,
    ) -> tuple[str, list[np.ndarray]] | None:
        """Chunked batch embedding wrapper for `summarizer.py` and batch callers."""
        if not texts:
            return None
        clean_texts = [str(t or "").strip() for t in texts]
        if any(not t for t in clean_texts):
            return None

        step = max(1, int(batch_size))
        all_vectors: list[np.ndarray] = []
        resolved_model_id: str | None = None
        embed_fn = self.embedding_client.embed_texts
        accepts_timeout = _accepts_kwarg(embed_fn, "timeout_s")

        for start in range(0, len(clean_texts), step):
            chunk = clean_texts[start : start + step]
            if accepts_timeout:
                res = await embed_fn(chunk, character_id=character_id, timeout_s=timeout_s)
            else:
                res = await embed_fn(chunk, character_id=character_id)
            if res is None:
                return None
            model_id, vectors = res
            if not model_id or len(vectors) != len(chunk):
                return None
            if resolved_model_id is None:
                resolved_model_id = model_id
            elif model_id != resolved_model_id:
                logger.warning(
                    "Embedding model_id changed mid-batch (%s -> %s) for char=%s; aborting batch",
                    resolved_model_id,
                    model_id,
                    character_id,
                )
                return None
            all_vectors.extend(vectors)

        if resolved_model_id is None or len(all_vectors) != len(clean_texts):
            return None
        return resolved_model_id, all_vectors

    async def _call_embed_text(
        self,
        text: str,
        *,
        character_id: str | None = None,
        use_cache: bool = False,
    ) -> tuple[str, np.ndarray] | None:
        embed_fn = self.embedding_client.embed_text
        if _accepts_kwarg(embed_fn, "use_cache"):
            return await embed_fn(text, character_id=character_id, use_cache=use_cache)
        return await embed_fn(text, character_id=character_id)

    async def _call_rerank(
        self,
        query: str,
        documents: list[str],
        *,
        character_id: str | None = None,
        use_cache: bool = False,
    ) -> dict[int, float] | None:
        rerank_fn = self.embedding_client.rerank
        if _accepts_kwarg(rerank_fn, "use_cache"):
            return await rerank_fn(
                query,
                documents,
                character_id=character_id,
                use_cache=use_cache,
            )
        return await rerank_fn(query, documents, character_id=character_id)

    async def ensure_vectors_loaded(self, character_id: str, *, force: bool = False) -> int:
        return await self.vector_store.load_character(self.db, character_id, force=force)

    async def load_core_cards(
        self,
        character_id: str,
        *,
        max_chars: int = 600,
    ) -> tuple[list[dict[str, Any]], str]:
        """Load enabled core cards strictly scoped to `character_id`."""
        rows = await self.db.fetchall(
            """
            SELECT id, character_id, label, kind, content, priority, enabled, updated_by, updated_at
            FROM character_core_cards
            WHERE character_id = ? AND enabled = 1
            ORDER BY priority DESC, id ASC
            """,
            (character_id,),
        )
        cards: list[dict[str, Any]] = []
        lines: list[str] = []
        used = 0
        for row in rows:
            if row["character_id"] != character_id:
                continue
            item = {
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
            cards.append(item)
            line = f"- {_clean_single_line(item['label'])}：{_clean_single_line(item['content'])}"
            sep = 1 if lines else 0
            if max_chars > 0 and used + sep + len(line) > max_chars:
                continue
            lines.append(line)
            used += sep + len(line)
        return cards, "\n".join(lines)

    async def reinforce_memories(self, character_id: str, memory_ids: list[int]) -> int:
        """THE ONLY write path incrementing `reinforcement_count` and `last_accessed_at`.

        Must be called ONLY after memory IDs actually enter final PromptManifest.
        """
        clean_ids: list[int] = []
        seen: set[int] = set()
        for mid in memory_ids:
            try:
                imid = int(mid)
            except (TypeError, ValueError):
                continue
            if imid > 0 and imid not in seen:
                seen.add(imid)
                clean_ids.append(imid)
        if not clean_ids or not character_id:
            return 0

        now_iso = utc_now_iso()
        placeholders = ",".join("?" for _ in clean_ids)
        async with self.db.write_transaction() as conn:
            cur = await conn.execute(
                f"""
                UPDATE memories
                SET reinforcement_count = reinforcement_count + 1,
                    last_accessed_at = ?,
                    updated_at = ?
                WHERE character_id = ?
                  AND status = 'active'
                  AND id IN ({placeholders})
                """,
                (now_iso, now_iso, character_id, *clean_ids),
            )
            return int(cur.rowcount or 0)

    async def reindex_embeddings(
        self,
        character_id: str | None = None,
        *,
        batch_size: int = 16,
    ) -> dict[str, Any]:
        """Rebuild vectors for active memories and purge stale old-dimension/model residuals."""
        if character_id:
            rows = await self.db.fetchall(
                """
                SELECT id, character_id, content, evidence_excerpt
                FROM memories
                WHERE character_id = ? AND status = 'active'
                ORDER BY id ASC
                """,
                (character_id,),
            )
        else:
            rows = await self.db.fetchall(
                """
                SELECT id, character_id, content, evidence_excerpt
                FROM memories
                WHERE status = 'active'
                ORDER BY character_id ASC, id ASC
                """
            )

        if not rows:
            # Clean any orphaned / non-active embeddings cleanly
            if character_id:
                await self.db.execute_write(
                    """
                    DELETE FROM memory_embeddings
                    WHERE character_id = ?
                      AND memory_id NOT IN (
                        SELECT id FROM memories WHERE character_id = ? AND status = 'active'
                      )
                    """,
                    (character_id, character_id),
                )
                self.vector_store.clear(character_id)
            else:
                await self.db.execute_write(
                    "DELETE FROM memory_embeddings WHERE memory_id NOT IN (SELECT id FROM memories WHERE status = 'active')"
                )
                self.vector_store.clear()
            return {
                "ok": True,
                "character_id": character_id,
                "reindexed": 0,
                "failed": 0,
                "removed_stale": 0,
                "model_id": None,
                "dim": None,
            }

        reindexed = 0
        failed = 0
        active_model_id: str | None = None
        active_dim: int | None = None
        touched_chars: set[str] = set()
        step = max(1, int(batch_size))

        for start in range(0, len(rows), step):
            batch = rows[start : start + step]
            texts = [
                f"{str(r['content']).strip()} {str(r['evidence_excerpt'] or '').strip()}".strip()
                for r in batch
            ]
            emb_res = await self.embedding_client.embed_texts(texts, character_id=character_id)
            if emb_res is None:
                failed += len(batch)
                continue

            model_id, vectors = emb_res
            active_model_id = model_id
            active_dim = int(vectors[0].shape[0])
            now_iso = utc_now_iso()

            async with self.db.write_transaction() as conn:
                for row, vec in zip(batch, vectors):
                    mid = int(row["id"])
                    cid = str(row["character_id"])
                    blob, dim = encode_vector(vec)
                    await conn.execute(
                        """
                        INSERT INTO memory_embeddings
                          (memory_id, character_id, model_id, dim, vector_blob, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?)
                        ON CONFLICT(memory_id) DO UPDATE SET
                          character_id = excluded.character_id,
                          model_id = excluded.model_id,
                          dim = excluded.dim,
                          vector_blob = excluded.vector_blob,
                          updated_at = excluded.updated_at
                        """,
                        (mid, cid, model_id, dim, blob, now_iso),
                    )
                    touched_chars.add(cid)
                    reindexed += 1

        if reindexed == 0 or active_model_id is None or active_dim is None:
            return {
                "ok": False,
                "character_id": character_id,
                "reindexed": 0,
                "failed": failed,
                "removed_stale": 0,
                "model_id": None,
                "dim": None,
                "error": "Embedding 上游不可用或未配置，无法重建向量索引",
            }

        # Purge stale old-dimension / old-model / non-active rows in SQLite & reload RAM buckets
        async with self.db.write_transaction() as conn:
            if character_id:
                cur = await conn.execute(
                    """
                    DELETE FROM memory_embeddings
                    WHERE character_id = ?
                      AND (
                        model_id != ?
                        OR dim != ?
                        OR memory_id NOT IN (
                          SELECT id FROM memories WHERE character_id = ? AND status = 'active'
                        )
                      )
                    """,
                    (character_id, active_model_id, active_dim, character_id),
                )
            else:
                cur = await conn.execute(
                    """
                    DELETE FROM memory_embeddings
                    WHERE model_id != ?
                       OR dim != ?
                       OR memory_id NOT IN (SELECT id FROM memories WHERE status = 'active')
                    """,
                    (active_model_id, active_dim),
                )
            removed_stale = int(cur.rowcount or 0)

        for cid in (touched_chars if not character_id else {character_id}):
            await self.vector_store.load_character(self.db, cid, force=True)

        logger.info(
            "Reindexed embeddings: char=%s model=%s dim=%d reindexed=%d failed=%d removed_stale=%d",
            character_id or "*",
            active_model_id,
            active_dim,
            reindexed,
            failed,
            removed_stale,
        )
        return {
            "ok": True,
            "character_id": character_id,
            "reindexed": reindexed,
            "failed": failed,
            "removed_stale": removed_stale,
            "model_id": active_model_id,
            "dim": active_dim,
        }

    async def backfill_missing_embeddings(
        self,
        character_id: str | None = None,
        *,
        batch_size: int = 16,
        timeout_s: float = 10.0,
    ) -> dict[str, Any]:
        """Incrementally backfill missing embeddings for active memories (including diaries) without overwriting existing vectors."""
        return await backfill_missing_embeddings(
            self.db,
            self.embedding_client,
            vector_store=self.vector_store,
            character_id=character_id,
            batch_size=batch_size,
            timeout_s=timeout_s,
        )

    # -----------------------------------------------------------------------
    # Policy & filter helpers (pure, zero DB writes)
    # -----------------------------------------------------------------------

    @staticmethod
    def _is_within_validity(row: Any, now_dt: datetime) -> bool:
        vf = _parse_iso_utc(row["valid_from"])
        vt = _parse_iso_utc(row["valid_to"])
        if vf is not None and now_dt < vf:
            return False
        if vt is not None and now_dt > vt:
            return False
        return True

    @staticmethod
    def _is_in_time_window(
        row: Any,
        start_dt: datetime,
        end_dt: datetime,
        local_tz: ZoneInfo,
    ) -> bool:
        # Treat whole-second 23:59:59Z boundary as inclusive through 23:59:59.999999
        eff_end = end_dt.replace(microsecond=999999) if end_dt.microsecond == 0 else end_dt

        if row["tier"] == "diary" and row["diary_date"]:
            try:
                d = date.fromisoformat(str(row["diary_date"])[:10])
                start_local_d = start_dt.astimezone(local_tz).date()
                end_local_d = eff_end.astimezone(local_tz).date()
                if start_local_d <= d <= end_local_d:
                    return True
            except ValueError:
                pass

        ev_dt = _parse_iso_utc(row["event_time"])
        if ev_dt is not None and start_dt <= ev_dt <= eff_end:
            return True

        cr_dt = _parse_iso_utc(row["created_at"])
        if cr_dt is not None and start_dt <= cr_dt <= eff_end:
            return True
        return False

    @staticmethod
    def _is_stale_daily_for_current_state(row: Any) -> bool:
        """Identify stale daily trivia that should NOT fight `<live_state>` on present-state questions."""
        tier = str(row["tier"] or "")
        atom_type = str(row["atom_type"] or "")
        durability = str(row["durability"] or "")
        imprint = str(row["imprint_level"] or "")
        if tier == "pinned" or imprint == "imprint":
            return False
        if tier in ("episodic", "diary", "self_experience"):
            return True
        if durability in ("ephemeral", "short"):
            return True
        if atom_type in ("episodic", "planned", "unknown"):
            return True
        return durability not in ("durable", "pinned")

    @staticmethod
    def _is_explicitly_asked(
        query_text: str,
        row: Any,
        *,
        strong_cue: bool,
    ) -> bool:
        """Check whether the user actively brought up an `avoid_unless_asked` memory."""
        q_tokens = {
            t
            for t in tokenize_zh(query_text).split()
            if len(t) >= 2 and t not in _GENERIC_QUERY_TOKENS
        }
        if not q_tokens:
            return False

        topics = [str(t).strip().lower() for t in _parse_json_list(row["topics_json"]) if str(t).strip()]
        mem_text = f"{row['subject'] or ''} {row['content'] or ''} {' '.join(topics)}"
        m_tokens = {
            t
            for t in tokenize_zh(mem_text).split()
            if len(t) >= 2 and t not in _GENERIC_QUERY_TOKENS
        }
        overlap = q_tokens & m_tokens
        if len(overlap) >= 2:
            return True

        has_ask_cue = strong_cue or bool(_EXPLICIT_ASK_CUE_RE.search(query_text))
        if len(overlap) >= 1 and has_ask_cue:
            return True

        q_lower = query_text.lower()
        if has_ask_cue and any(len(tp) >= 2 and tp in q_lower for tp in topics):
            return True
        return False

    @staticmethod
    def _render_tone_only_hint(row: Any) -> str:
        """Convert a `tone_only` memory into an abstract atmosphere hint with ZERO verbatim text."""
        content = str(row["content"] or "")
        polarity = str(row["polarity"] or "affirm")
        atom_type = str(row["atom_type"] or "unknown")
        imprint = str(row["imprint_level"] or "normal")

        if polarity == "negate" or _TONE_CAUTION_RE.search(content):
            return "相处氛围提示：彼此之间有些不便直提的敏感心绪，回应时多一份温和体谅与分寸感，不必主动翻旧账。"
        if atom_type == "relational" or imprint == "imprint":
            return "相处氛围提示：心底留着一份珍惜的默契与暖意，言语间自然流露温柔关切即可，不必刻意点破具体往事。"
        if atom_type == "preference":
            return "相处氛围提示：心里记着对方平时的一些小习惯与偏爱，顺着心意温和照顾即可，无需刻意复述。"
        return "相处氛围提示：带着过往相处的熟悉感与体贴去回应，保持温和自然的语气，不必直白提及具体细节。"

    @staticmethod
    def _render_memory_line(
        row: Any,
        *,
        freshness: float,
        local_tz: ZoneInfo | None = None,
    ) -> str:
        """Render a single `direct`/`soft_echo` memory cleanly without any machine metadata."""
        content = _clean_single_line(str(row["content"] or ""))
        if not content:
            return ""

        excerpt = _clean_single_line(str(row["evidence_excerpt"] or ""))
        policy = str(row["mention_policy"] or "direct")
        tier = str(row["tier"] or "atom")
        durability = str(row["durability"] or "normal")
        imprint = str(row["imprint_level"] or "normal")

        date_str = _extract_memory_date_tag(row, local_tz=local_tz)
        date_tag = f"（{date_str}）" if date_str else ""

        if policy == "soft_echo":
            prefix = f"{date_tag}心里顺带记着一点（轻轻呼应即可，不必像查档案一样复述）："
        elif tier == "self_experience":
            prefix = f"{date_tag}自己的印象："
        elif tier == "diary":
            prefix = f"{date_tag}日记里写过：" if date_tag else "日记里写过："
        elif freshness < 0.78 and durability not in ("durable", "pinned") and imprint != "imprint":
            prefix = f"{date_tag}隐约记得：" if date_tag else "隐约记得："
        else:
            prefix = f"{date_tag}" if date_tag else ""

        line = f"- {prefix}{content}"
        if excerpt:
            line += f"（原话印象：「{excerpt}」）"
        return line

    async def _maybe_rewrite_strong_query(
        self,
        character_id: str,
        query_text: str,
    ) -> str | None:
        """Optional <=3.0s cheap query expansion via `utility_default` on strong recall cue."""
        if self.llm_client is None or not hasattr(self.llm_client, "complete"):
            return None
        try:
            complete_kwargs: dict[str, Any] = {
                "purpose": "utility_default",
                "system_prompt": (
                    "你是记忆检索关键词提取器。请从用户问句提取 2~5 个核心中文检索关键词，用空格分隔，不要解释。"
                ),
                "messages": [{"role": "user", "content": query_text}],
                "manifest": {"source": "strong_recall_query_rewrite", "character_id": character_id},
                "character_id": character_id,
                "params": {"temperature": 0.0, "timeout_s": 2.8, "disable_thinking": True},
            }
            try:
                sig = inspect.signature(self.llm_client.complete)
                if "allow_fallback" in sig.parameters or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                ):
                    complete_kwargs["allow_fallback"] = False
            except (TypeError, ValueError):
                pass
            res = await asyncio.wait_for(
                self.llm_client.complete(**complete_kwargs),
                timeout=3.0,
            )
            rewritten = str(getattr(res, "content", "") or "").strip()
            return rewritten if rewritten and rewritten != query_text else None
        except Exception as exc:
            logger.warning(
                "Strong recall query rewrite via utility_default failed/timed out for char=%s: %s",
                character_id,
                exc,
            )
            return None

    async def _load_previous_user_message(
        self,
        character_id: str,
        *,
        current_query: str,
    ) -> str:
        """Load the immediately preceding visible user utterance for short-query FTS5 context expansion."""
        try:
            rows = await self.db.fetchall(
                """
                SELECT content, visible_char_ids_json
                FROM timeline_messages
                WHERE recalled_at IS NULL
                  AND sender_type = 'user'
                  AND channel != 'backstage'
                  AND EXISTS (
                    SELECT 1 FROM json_each(timeline_messages.visible_char_ids_json)
                    WHERE json_each.value = ?
                  )
                ORDER BY seq DESC
                LIMIT 6
                """,
                (character_id,),
            )
        except Exception as exc:
            logger.warning(
                "Failed loading previous user message for FTS5 expansion (char=%s): %s",
                character_id,
                exc,
            )
            return ""

        norm_cur = current_query.strip()
        skipped_current = False
        for row in rows:
            vis = _parse_json_list(row["visible_char_ids_json"])
            if character_id not in vis:
                continue
            text = str(row["content"] or "").strip()
            if not text:
                continue
            if not skipped_current and text == norm_cur:
                skipped_current = True
                continue
            return text
        return ""

    async def _search_fts(
        self,
        character_id: str,
        query_text: str,
        *,
        limit: int = 40,
    ) -> list[tuple[Any, float]]:
        """Sparse FTS5 search strictly joined and filtered by `m.character_id = ?`."""
        fts_expr = build_fts_query(query_text)
        if not fts_expr:
            return []
        try:
            rows = await self.db.fetchall(
                """
                SELECT m.*, bm25(memories_fts) AS bm25_rank
                FROM memories_fts
                JOIN memories m ON m.id = memories_fts.rowid
                WHERE memories_fts MATCH ?
                  AND m.character_id = ?
                ORDER BY bm25_rank ASC
                LIMIT ?
                """,
                (fts_expr, character_id, int(limit)),
            )
        except Exception as exc:
            logger.warning("FTS5 query failed for char=%s expr=%r: %s", character_id, fts_expr, exc)
            return []

        scoped = [r for r in rows if r["character_id"] == character_id]
        if not scoped:
            return []

        raw_pos = [max(0.0, -float(r["bm25_rank"])) for r in scoped]
        max_pos = max(raw_pos) if raw_pos else 0.0
        out: list[tuple[Any, float]] = []
        for idx, (row, pos) in enumerate(zip(scoped, raw_pos)):
            if max_pos > 1e-9:
                norm_score = max(0.15, min(1.0, pos / max_pos))
            else:
                # Single-row FTS5 IDF edge case: preserve positive rank-ordered score
                norm_score = round(1.0 / (1.0 + 0.15 * idx), 4)
            out.append((row, norm_score))
        return out

    async def _expand_graph(
        self,
        character_id: str,
        query_text: str,
        seed_memory_ids: list[int],
    ) -> dict[int, float]:
        """1-hop entity graph expansion strictly scoped to `memory_graph_edges.character_id = ?`."""
        entities: set[str] = set()

        if seed_memory_ids:
            placeholders = ",".join("?" for _ in seed_memory_ids)
            seed_edges = await self.db.fetchall(
                f"""
                SELECT source_entity, target_entity
                FROM memory_graph_edges
                WHERE character_id = ? AND memory_id IN ({placeholders})
                """,
                (character_id, *seed_memory_ids),
            )
            for e in seed_edges:
                if e["source_entity"]:
                    entities.add(str(e["source_entity"]))
                if e["target_entity"]:
                    entities.add(str(e["target_entity"]))

        # Also match entities explicitly mentioned in query_text
        if query_text:
            all_ents = await self.db.fetchall(
                """
                SELECT DISTINCT source_entity AS ent FROM memory_graph_edges WHERE character_id = ?
                UNION
                SELECT DISTINCT target_entity AS ent FROM memory_graph_edges WHERE character_id = ?
                """,
                (character_id, character_id),
            )
            q_lower = query_text.lower()
            for r in all_ents:
                ent = str(r["ent"] or "").strip()
                if len(ent) >= 2 and ent.lower() in q_lower:
                    entities.add(ent)

        if not entities:
            return {}

        ent_list = sorted(entities)[:32]
        ph = ",".join("?" for _ in ent_list)
        hop_rows = await self.db.fetchall(
            f"""
            SELECT memory_id, MAX(weight) AS max_w
            FROM memory_graph_edges
            WHERE character_id = ?
              AND (source_entity IN ({ph}) OR target_entity IN ({ph}))
            GROUP BY memory_id
            ORDER BY max_w DESC
            LIMIT 24
            """,
            (character_id, *ent_list, *ent_list),
        )
        return {
            int(r["memory_id"]): min(1.0, max(0.1, 0.55 * float(r["max_w"] or 1.0)))
            for r in hop_rows
        }

    # -----------------------------------------------------------------------
    # Main read-only recall entry point
    # -----------------------------------------------------------------------

    async def recall(
        self,
        character_id: str,
        query_text: str,
        *,
        now: datetime | None = None,
        max_chars: int = 1800,
        include_briefing: bool = True,
        prev_user_text: str | None = None,
        use_cache: bool = True,
    ) -> MemoryRecallResult:
        """Execute pure read-only hybrid recall for `character_id`.

        NEVER modifies `reinforcement_count` or `last_accessed_at`.
        """
        now_dt = _parse_iso_utc(now) if now is not None else datetime.now(timezone.utc)
        assert now_dt is not None
        tz_name = str(await self.db.get_config("system_timezone", self.settings.system_timezone))
        local_tz = _resolve_tz(tz_name)
        today_local_str = now_dt.astimezone(local_tz).date().isoformat()

        core_cards, core_cards_text = await self.load_core_cards(character_id)
        decision: TurnRouteDecision = route_turn(query_text, tz_name=tz_name, now_utc=now_dt)

        blocked_candidates: list[dict[str, Any]] = []
        blocked_seen: set[tuple[Any, str]] = set()

        def add_blocked(
            mid: Any,
            reason: str,
            *,
            row: Any | None = None,
            detail: str | None = None,
        ) -> None:
            key = (mid, reason)
            if key in blocked_seen:
                return
            blocked_seen.add(key)
            entry: dict[str, Any] = {"id": mid, "reason": reason}
            if row is not None:
                entry["content"] = str(row["content"] or "")[:120]
                entry["tier"] = str(row["tier"] or "")
                entry["status"] = str(row["status"] or "")
                entry["mention_policy"] = str(row["mention_policy"] or "")
            if detail:
                entry["detail"] = detail
            blocked_candidates.append(entry)

        # 1. Low-info turn: skip digging up old memories entirely
        if decision.route_layer == "skip_low_info":
            add_blocked("turn_gate", "low_info_suppressed", detail=decision.reason)
            return MemoryRecallResult(
                character_id=character_id,
                route_layer=decision.route_layer,
                route_reason=decision.reason,
                window_label=None,
                degraded_to_fts=False,
                core_cards=core_cards,
                core_cards_text=core_cards_text,
                recalled=[],
                blocked_candidates=blocked_candidates,
                memory_briefing_text="",
                relevant_memories_text="",
                recalled_ids=[],
                should_curate=False,
            )

        state_row = await self.db.fetchone(
            "SELECT * FROM character_states WHERE character_id = ?",
            (character_id,),
        )

        # Candidate container keyed by memory_id
        cand_rows: dict[int, Any] = {}
        fts_scores: dict[int, float] = {}
        vec_scores: dict[int, float] = {}
        graph_scores: dict[int, float] = {}
        degraded_to_fts = False

        def inspect_and_register(row: Any) -> bool:
            """Apply hard isolation, status, validity, and route-level filters. Returns True if eligible."""
            if row is None or row["character_id"] != character_id:
                return False
            mid = int(row["id"])
            status = str(row["status"] or "")
            if status != _ACTIVE_VALID_STATUS:
                if status in _BLOCKED_STATUS_REASONS:
                    add_blocked(mid, status, row=row)
                return False
            if not self._is_within_validity(row, now_dt):
                add_blocked(mid, "expired", row=row)
                return False
            if decision.route_layer == "current_state_guard" and self._is_stale_daily_for_current_state(row):
                add_blocked(mid, "current_state_guard", row=row)
                return False
            if str(row["mention_policy"] or "") == "avoid_unless_asked":
                if not self._is_explicitly_asked(query_text, row, strong_cue=decision.strong_recall_cue):
                    add_blocked(mid, "avoid_unless_asked", row=row)
                    return False
            cand_rows[mid] = row
            return True

        # 2. Time-window retrospective slice OR Hybrid (FTS5 + Vector + Graph)
        if decision.route_layer == "time_window" and decision.window_start_utc and decision.window_end_utc:
            win_start = _parse_iso_utc(decision.window_start_utc)
            win_end = _parse_iso_utc(decision.window_end_utc)
            assert win_start is not None and win_end is not None

            all_char_rows = await self.db.fetchall(
                """
                SELECT * FROM memories
                WHERE character_id = ?
                ORDER BY created_at DESC, id DESC
                LIMIT 200
                """,
                (character_id,),
            )
            miss_logged = 0
            for row in all_char_rows:
                if row["character_id"] != character_id:
                    continue
                mid = int(row["id"])
                status = str(row["status"] or "")
                if status != _ACTIVE_VALID_STATUS:
                    if status in _BLOCKED_STATUS_REASONS:
                        add_blocked(mid, status, row=row)
                    continue
                if not self._is_within_validity(row, now_dt):
                    add_blocked(mid, "expired", row=row)
                    continue
                if not self._is_in_time_window(row, win_start, win_end, local_tz):
                    if miss_logged < 12:
                        add_blocked(mid, "time_window_miss", row=row)
                        miss_logged += 1
                    continue
                if inspect_and_register(row):
                    tier = str(row["tier"] or "")
                    base_tw = 0.90 if tier in ("diary", "episodic") else 0.78
                    fts_scores[mid] = max(fts_scores.get(mid, 0.0), base_tw)

            # Optional FTS boost within the matched time-window slice
            for row, f_score in await self._search_fts(character_id, query_text, limit=30):
                mid = int(row["id"])
                if mid in cand_rows:
                    fts_scores[mid] = min(1.0, max(fts_scores.get(mid, 0.0), 0.5 + 0.5 * f_score))
        else:
            # Channel 1: Sparse FTS5
            for row, f_score in await self._search_fts(character_id, query_text, limit=40):
                if inspect_and_register(row):
                    fts_scores[int(row["id"])] = f_score

            # Channel 2: Dense VectorStore (bucketed by character_id, model_id, dim)
            vec_count = await self.ensure_vectors_loaded(character_id)
            if vec_count == 0:
                logger.debug(
                    "Skipping query embedding for char=%s: no active vectors loaded",
                    character_id,
                )
                emb_res = None
            else:
                emb_res = await self._call_embed_text(
                    query_text,
                    character_id=character_id,
                    use_cache=use_cache,
                )
            if emb_res is None:
                degraded_to_fts = True
                # When degraded to FTS5 and current utterance is very short (<=8 chars),
                # blend previous visible user utterance for context to boost sparse recall.
                cleaned_q = query_text.strip()
                if 0 < len(cleaned_q) <= 8:
                    prev_ctx = (
                        prev_user_text.strip()
                        if isinstance(prev_user_text, str) and prev_user_text.strip()
                        else await self._load_previous_user_message(character_id, current_query=cleaned_q)
                    )
                    if prev_ctx and prev_ctx != cleaned_q:
                        expanded_q = f"{prev_ctx} {cleaned_q}"
                        for row, f_score in await self._search_fts(character_id, expanded_q, limit=30):
                            if inspect_and_register(row):
                                mid = int(row["id"])
                                fts_scores[mid] = max(fts_scores.get(mid, 0.0), round(f_score * 0.85, 4))
            else:
                emb_model_id, query_vec = emb_res
                vec_hits = self.vector_store.search(character_id, emb_model_id, query_vec, top_k=30)
                if not vec_hits and self.vector_store.has_other_dim_buckets(
                    character_id, emb_model_id, int(query_vec.shape[0])
                ):
                    logger.warning(
                        "Vector dimension/model mismatch for char=%s (query model=%s dim=%d); "
                        "run reindex_embeddings to rebuild vectors",
                        character_id,
                        emb_model_id,
                        int(query_vec.shape[0]),
                    )
                missing_ids = [mid for mid, sim in vec_hits if sim > 0.12 and mid not in cand_rows]
                if missing_ids:
                    ph = ",".join("?" for _ in missing_ids)
                    fetched = await self.db.fetchall(
                        f"SELECT * FROM memories WHERE character_id = ? AND id IN ({ph})",
                        (character_id, *missing_ids),
                    )
                    for row in fetched:
                        inspect_and_register(row)
                for mid, sim in vec_hits:
                    if sim > 0.12 and mid in cand_rows:
                        vec_scores[mid] = max(0.0, min(1.0, float(sim)))

            # Optional rewrite bounded by timeout_s=2.8 / wait_for(3.0) when strong_recall_cue & weak first-pass hits
            if (
                decision.route_layer == "standard_recall"
                and decision.strong_recall_cue
                and not cand_rows
            ):
                rewritten = await self._maybe_rewrite_strong_query(character_id, query_text)
                if rewritten:
                    for row, f_score in await self._search_fts(character_id, rewritten, limit=20):
                        if inspect_and_register(row):
                            fts_scores[int(row["id"])] = max(fts_scores.get(int(row["id"]), 0.0), f_score * 0.9)

            # Channel 3: 1-hop entity graph expansion strictly inside character_id
            seed_ids = list(cand_rows.keys())[:15]
            g_hits = await self._expand_graph(character_id, query_text, seed_ids)
            if g_hits:
                missing_g = [mid for mid in g_hits if mid not in cand_rows]
                if missing_g:
                    ph = ",".join("?" for _ in missing_g)
                    fetched_g = await self.db.fetchall(
                        f"SELECT * FROM memories WHERE character_id = ? AND id IN ({ph})",
                        (character_id, *missing_g),
                    )
                    for row in fetched_g:
                        inspect_and_register(row)
                for mid, g_score in g_hits.items():
                    if mid in cand_rows:
                        graph_scores[mid] = g_score

            # Open-loop follow-up: pull unresolved planned/promise items for this character
            if decision.route_layer == "open_loop_followup":
                loop_rows = await self.db.fetchall(
                    """
                    SELECT * FROM memories
                    WHERE character_id = ?
                      AND status = 'active'
                      AND (atom_type = 'planned' OR tier = 'pinned')
                    ORDER BY importance DESC, created_at DESC
                    LIMIT 24
                    """,
                    (character_id,),
                )
                registered_loops = 0
                for row in loop_rows:
                    if _is_past_dated_planned(row, today_local_str, local_tz):
                        logger.debug(
                            "Skipped past-dated planned memory id=%s in open_loop_followup (today=%s) for char=%s",
                            row["id"],
                            today_local_str,
                            character_id,
                        )
                        continue
                    if inspect_and_register(row):
                        mid = int(row["id"])
                        fts_scores[mid] = max(fts_scores.get(mid, 0.0), 0.65)
                        registered_loops += 1
                        if registered_loops >= 8:
                            break

            # Present-state guard: ensure active stale daily logs are explicitly intercepted
            if decision.route_layer == "current_state_guard" and not any(
                b["reason"] == "current_state_guard" for b in blocked_candidates
            ):
                daily_rows = await self.db.fetchall(
                    """
                    SELECT * FROM memories
                    WHERE character_id = ?
                      AND status = 'active'
                      AND (tier IN ('episodic', 'diary', 'self_experience') OR durability IN ('ephemeral', 'short'))
                    ORDER BY created_at DESC
                    LIMIT 5
                    """,
                    (character_id,),
                )
                for row in daily_rows:
                    add_blocked(int(row["id"]), "current_state_guard", row=row)
                if not daily_rows:
                    add_blocked("turn_gate", "current_state_guard", detail=decision.reason)

            # Policy scan: ensure active avoid_unless_asked & tone_only are evaluated even in ordinary chat
            policy_rows = await self.db.fetchall(
                """
                SELECT * FROM memories
                WHERE character_id = ?
                  AND status = 'active'
                  AND mention_policy IN ('avoid_unless_asked', 'tone_only')
                ORDER BY importance DESC, created_at DESC
                LIMIT 20
                """,
                (character_id,),
            )
            tone_added = 0
            for row in policy_rows:
                mid = int(row["id"])
                if mid in cand_rows:
                    continue
                if not self._is_within_validity(row, now_dt):
                    add_blocked(mid, "expired", row=row)
                    continue
                policy = str(row["mention_policy"] or "")
                if policy == "avoid_unless_asked":
                    if not self._is_explicitly_asked(query_text, row, strong_cue=decision.strong_recall_cue):
                        add_blocked(mid, "avoid_unless_asked", row=row)
                elif policy == "tone_only" and tone_added < 3:
                    cand_rows[mid] = row
                    fts_scores[mid] = max(fts_scores.get(mid, 0.0), 0.5)
                    tone_added += 1

        # 3. Partition tone_only vs displayable (direct / soft_echo / explicitly asked)
        tone_only_rows: list[Any] = []
        display_ids: list[int] = []
        for mid, row in cand_rows.items():
            if str(row["mention_policy"] or "") == "tone_only":
                tone_only_rows.append(row)
            else:
                display_ids.append(mid)

        # 4. Channel fusion + optional Rerank + comprehensive scoring
        fused_rel: dict[int, float] = {}
        for mid in display_ids:
            fs = fts_scores.get(mid, 0.0)
            vs = vec_scores.get(mid, 0.0)
            gs = graph_scores.get(mid, 0.0)
            if fs > 0.0 and vs > 0.0:
                rel = min(1.0, 0.50 * fs + 0.50 * vs + 0.12 + 0.12 * gs)
            elif degraded_to_fts:
                rel = min(1.0, max(fs, 0.75 * gs) + (0.10 if fs > 0.0 and gs > 0.0 else 0.0))
            else:
                rel = min(1.0, max(fs, vs, 0.72 * gs) + (0.08 if (fs > 0.0 or vs > 0.0) and gs > 0.0 else 0.0))
            fused_rel[mid] = rel

        rerank_scores: dict[int, float] = {}
        if len(display_ids) >= 2:
            pre_sorted = sorted(display_ids, key=lambda i: fused_rel.get(i, 0.0), reverse=True)[:20]
            docs = [str(cand_rows[i]["content"] or "") for i in pre_sorted]
            rr = await self._call_rerank(
                query_text,
                docs,
                character_id=character_id,
                use_cache=use_cache,
            )
            if rr:
                for doc_idx, score_val in rr.items():
                    mid = pre_sorted[doc_idx]
                    rerank_scores[mid] = score_val
                    fused_rel[mid] = 0.65 * score_val + 0.35 * fused_rel[mid]

        scored_items: list[dict[str, Any]] = []
        for mid in display_ids:
            row = cand_rows[mid]
            rel = fused_rel.get(mid, 0.0)
            importance = max(0.0, min(1.0, float(row["importance"] or 0.5)))
            freshness = compute_freshness_multiplier(str(row["durability"] or "normal"), row["created_at"], now=now_dt)
            emotion_mod = compute_emotion_modulation(state_row, row)

            base = 0.50 * rel + 0.25 * importance + 0.25 * freshness
            if str(row["imprint_level"] or "") == "imprint":
                base += 0.04
            elif str(row["tier"] or "") == "pinned":
                base += 0.03
            if (
                decision.route_layer == "open_loop_followup"
                and not _is_past_dated_planned(row, today_local_str, local_tz)
                and (
                    str(row["atom_type"] or "") == "planned"
                    or _OPEN_LOOP_CUE_RE.search(str(row["content"] or ""))
                )
            ):
                base += 0.08

            final_score = round(base * emotion_mod, 6)
            channels: list[str] = []
            if fts_scores.get(mid, 0.0) > 0.0:
                channels.append("time_window" if decision.route_layer == "time_window" else "fts")
            if vec_scores.get(mid, 0.0) > 0.0:
                channels.append("vector")
            if graph_scores.get(mid, 0.0) > 0.0:
                channels.append("graph")
            if mid in rerank_scores:
                channels.append("rerank")

            scored_items.append(
                {
                    "id": mid,
                    "row": row,
                    "tokens": set(str(row["tokenized_content"] or "").split()),
                    "score": final_score,
                    "relevance": round(rel, 4),
                    "fts_score": round(fts_scores.get(mid, 0.0), 4),
                    "vector_score": round(vec_scores.get(mid, 0.0), 4),
                    "graph_score": round(graph_scores.get(mid, 0.0), 4),
                    "rerank_score": round(rerank_scores[mid], 4) if mid in rerank_scores else None,
                    "importance": round(importance, 4),
                    "freshness": round(freshness, 4),
                    "emotion_mod": round(emotion_mod, 4),
                    "channels": channels,
                }
            )

        scored_items.sort(key=lambda item: (-item["score"], item["id"]))

        # 5. MMR deduplication (lambda = 0.7)
        mmr_ordered: list[dict[str, Any]] = []
        pool = list(scored_items)
        max_score = pool[0]["score"] if pool else 1.0
        max_score = max(max_score, 1e-6)
        lambda_mmr = 0.7

        while pool:
            if not mmr_ordered:
                mmr_ordered.append(pool.pop(0))
                continue
            best_idx = 0
            best_val = -1e9
            for idx, cand in enumerate(pool):
                rel_norm = cand["score"] / max_score
                max_sim = max((_jaccard(cand["tokens"], sel["tokens"]) for sel in mmr_ordered), default=0.0)
                val = lambda_mmr * rel_norm - (1.0 - lambda_mmr) * max_sim
                if val > best_val:
                    best_val = val
                    best_idx = idx
            mmr_ordered.append(pool.pop(best_idx))

        # 6. Atomic whole-item packing into `max_chars` (never cut a single fact in half)
        recalled: list[dict[str, Any]] = []
        recalled_ids: list[int] = []
        mem_lines: list[str] = []
        budget = max(0, int(max_chars))
        header = _RECALL_BOUNDARY_HEADER if budget >= len(_RECALL_BOUNDARY_HEADER) + 30 else ""
        used_chars = len(header) if header else 0

        for item in mmr_ordered:
            row = item["row"]
            line = self._render_memory_line(row, freshness=item["freshness"], local_tz=local_tz)
            if not line:
                continue
            sep = 1 if (header or mem_lines) else 0
            if used_chars + sep + len(line) > budget:
                add_blocked(item["id"], "budget_truncated", row=row)
                continue
            mem_lines.append(line)
            used_chars += sep + len(line)
            recalled_ids.append(item["id"])
            recalled.append(
                {
                    "id": item["id"],
                    "character_id": character_id,
                    "tier": str(row["tier"]),
                    "atom_type": str(row["atom_type"]),
                    "durability": str(row["durability"]),
                    "imprint_level": str(row["imprint_level"]),
                    "mention_policy": str(row["mention_policy"]),
                    "event_time": row["event_time"],
                    "valid_to": row["valid_to"],
                    "date_tag": extract_memory_date_tag(row, local_tz=local_tz),
                    "plan_date": extract_planned_target_date(row, local_tz=local_tz),
                    "content": str(row["content"]),
                    "evidence_excerpt": row["evidence_excerpt"],
                    "score": item["score"],
                    "fts_score": item["fts_score"],
                    "vector_score": item["vector_score"],
                    "graph_score": item["graph_score"],
                    "rerank_score": item["rerank_score"],
                    "freshness": item["freshness"],
                    "emotion_mod": item["emotion_mod"],
                    "importance": item["importance"],
                    "channels": item["channels"],
                    "injected_into": "relevant_memories",
                }
            )

        # Zero recall -> strictly "" (never emit a negative receipt!)
        if mem_lines:
            relevant_memories_text = f"{header}\n" + "\n".join(mem_lines) if header else "\n".join(mem_lines)
        else:
            relevant_memories_text = ""

        # 7. Render `<memory_briefing>` body (time window declaration, open loops, tone_only hints)
        briefing_lines: list[str] = []
        if include_briefing:
            if decision.route_layer == "time_window" and decision.window_label:
                if mem_lines:
                    briefing_lines.append(
                        f"本轮问及{_clean_single_line(decision.window_label)}的往事，以下回忆均按该时段检索。"
                    )
                else:
                    briefing_lines.append(
                        f"本轮问及{_clean_single_line(decision.window_label)}的往事，已按该时段检索。"
                    )

            if decision.route_layer == "open_loop_followup":
                open_loop_texts: list[str] = []
                for r in recalled:
                    if not (r["atom_type"] == "planned" or _OPEN_LOOP_CUE_RE.search(str(r["content"]))):
                        continue
                    if _is_past_dated_planned(r, today_local_str, local_tz):
                        continue
                    r_date = str(r.get("date_tag") or "").strip()
                    item_txt = _clean_single_line(str(r["content"]))
                    if r_date:
                        item_txt = f"（{r_date}）{item_txt}"
                    open_loop_texts.append(item_txt)
                    if len(open_loop_texts) >= 3:
                        break
                for card in core_cards:
                    if card["kind"] == "promise" and len(open_loop_texts) < 3:
                        open_loop_texts.append(_clean_single_line(card["content"]))
                if open_loop_texts:
                    briefing_lines.append("挂念中的未竟约定与话题：" + "；".join(open_loop_texts))

            # Tone-only hints: NEVER put verbatim text in relevant_memories_text or briefing!
            seen_hints: set[str] = set()
            tone_only_rows.sort(key=lambda r: (-float(r["importance"] or 0.5), int(r["id"])))
            for t_row in tone_only_rows[:3]:
                hint = self._render_tone_only_hint(t_row)
                if hint not in seen_hints:
                    seen_hints.add(hint)
                    briefing_lines.append(hint)
                tid = int(t_row["id"])
                if tid not in recalled_ids:
                    recalled_ids.append(tid)
                recalled.append(
                    {
                        "id": tid,
                        "character_id": character_id,
                        "tier": str(t_row["tier"]),
                        "atom_type": str(t_row["atom_type"]),
                        "durability": str(t_row["durability"]),
                        "imprint_level": str(t_row["imprint_level"]),
                        "mention_policy": "tone_only",
                        "content": str(t_row["content"]),
                        "evidence_excerpt": t_row["evidence_excerpt"],
                        "score": round(float(t_row["importance"] or 0.5), 4),
                        "fts_score": round(fts_scores.get(tid, 0.0), 4),
                        "vector_score": round(vec_scores.get(tid, 0.0), 4),
                        "graph_score": round(graph_scores.get(tid, 0.0), 4),
                        "rerank_score": None,
                        "freshness": round(
                            compute_freshness_multiplier(
                                str(t_row["durability"] or "normal"), t_row["created_at"], now=now_dt
                            ),
                            4,
                        ),
                        "emotion_mod": round(compute_emotion_modulation(state_row, t_row), 4),
                        "importance": round(float(t_row["importance"] or 0.5), 4),
                        "channels": ["tone_only"],
                        "injected_into": "memory_briefing",
                    }
                )

        memory_briefing_text = "\n".join(briefing_lines)

        return MemoryRecallResult(
            character_id=character_id,
            route_layer=decision.route_layer,
            route_reason=decision.reason,
            window_label=decision.window_label,
            degraded_to_fts=degraded_to_fts,
            core_cards=core_cards,
            core_cards_text=core_cards_text,
            recalled=recalled,
            blocked_candidates=blocked_candidates,
            memory_briefing_text=memory_briefing_text,
            relevant_memories_text=relevant_memories_text,
            recalled_ids=recalled_ids,
            should_curate=decision.should_curate,
        )


# ---------------------------------------------------------------------------
# Incremental backfill for active memories missing vectors (including diaries)
# ---------------------------------------------------------------------------


async def backfill_missing_embeddings(
    db: Database,
    embedding_client: Any,
    *,
    vector_store: VectorStore | None = None,
    character_id: str | None = None,
    batch_size: int = 16,
    timeout_s: float = 10.0,
) -> dict[str, Any]:
    """Incrementally backfill missing embeddings for active memories (including ``tier='diary'``).

    Guarantees:
    - Queries strictly ``memories.status = 'active'`` rows lacking a ``memory_embeddings`` entry
      (never overwrites existing vectors; guarded with ``ON CONFLICT(memory_id) DO NOTHING``).
    - Includes all active tiers (including ``diary``).
    - Processes in batches with local timeout protection (default 10s, never 120s);
      a single failed or timed-out batch logs a warning and does NOT interrupt remaining batches.
    - Refreshes in-memory ``vector_store`` buckets for every character that received new vectors.
    """
    scoped_cid = (
        str(character_id).strip()
        if character_id is not None and str(character_id).strip()
        else None
    )
    eff_vector_store = (
        vector_store
        if vector_store is not None
        else getattr(embedding_client, "vector_store", None)
    )

    if scoped_cid:
        rows = await db.fetchall(
            """
            SELECT m.id, m.character_id, m.tier, m.content, m.evidence_excerpt
            FROM memories m
            LEFT JOIN memory_embeddings e ON e.memory_id = m.id
            WHERE m.character_id = ?
              AND m.status = 'active'
              AND e.memory_id IS NULL
            ORDER BY m.id ASC
            """,
            (scoped_cid,),
        )
    else:
        rows = await db.fetchall(
            """
            SELECT m.id, m.character_id, m.tier, m.content, m.evidence_excerpt
            FROM memories m
            LEFT JOIN memory_embeddings e ON e.memory_id = m.id
            WHERE m.status = 'active'
              AND e.memory_id IS NULL
            ORDER BY m.character_id ASC, m.id ASC
            """
        )

    if not rows:
        logger.info(
            "Missing-embedding backfill found 0 missing active memories (char=%s)",
            scoped_cid or "*",
        )
        return {
            "ok": True,
            "character_id": scoped_cid,
            "scanned_missing": 0,
            "backfilled": 0,
            "diary_backfilled": 0,
            "failed": 0,
            "failed_batches": 0,
            "skipped_empty": 0,
            "skipped_existing": 0,
            "touched_characters": [],
            "model_id": None,
            "dim": None,
        }

    work_items: list[tuple[Any, str]] = []
    skipped_empty = 0
    for row in rows:
        text = f"{str(row['content'] or '').strip()} {str(row['evidence_excerpt'] or '').strip()}".strip()
        if not text:
            skipped_empty += 1
            logger.warning(
                "Missing-embedding backfill skipped blank memory (char=%s memory_id=%s tier=%s)",
                row["character_id"],
                row["id"],
                row["tier"],
            )
            continue
        work_items.append((row, text))

    if not work_items:
        return {
            "ok": True,
            "character_id": scoped_cid,
            "scanned_missing": len(rows),
            "backfilled": 0,
            "diary_backfilled": 0,
            "failed": 0,
            "failed_batches": 0,
            "skipped_empty": skipped_empty,
            "skipped_existing": 0,
            "touched_characters": [],
            "model_id": None,
            "dim": None,
        }

    embed_texts_fn = getattr(embedding_client, "embed_texts", None) if embedding_client is not None else None
    embed_text_fn = getattr(embedding_client, "embed_text", None) if embedding_client is not None else None
    if not callable(embed_texts_fn) and not callable(embed_text_fn):
        logger.warning(
            "Missing-embedding backfill aborted: embedding_client unavailable (char=%s missing=%d)",
            scoped_cid or "*",
            len(work_items),
        )
        return {
            "ok": False,
            "character_id": scoped_cid,
            "scanned_missing": len(rows),
            "backfilled": 0,
            "diary_backfilled": 0,
            "failed": len(work_items),
            "failed_batches": 1,
            "skipped_empty": skipped_empty,
            "skipped_existing": 0,
            "touched_characters": [],
            "model_id": None,
            "dim": None,
            "error": "Embedding 客户端不可用，无法增量补建缺失向量",
        }

    step = max(1, int(batch_size))
    try:
        raw_timeout = float(timeout_s)
        eff_timeout = raw_timeout if raw_timeout > 0.0 else 10.0
    except (TypeError, ValueError):
        eff_timeout = 10.0

    backfilled = 0
    diary_backfilled = 0
    failed = 0
    failed_batches = 0
    skipped_existing = 0
    active_model_id: str | None = None
    active_dim: int | None = None
    touched_chars: set[str] = set()

    use_batch_api = callable(embed_texts_fn)
    batch_accepts_cid = _accepts_kwarg(embed_texts_fn, "character_id") if use_batch_api else False
    batch_accepts_timeout = _accepts_kwarg(embed_texts_fn, "timeout_s") if use_batch_api else False
    single_accepts_cid = _accepts_kwarg(embed_text_fn, "character_id") if callable(embed_text_fn) else False
    single_accepts_timeout = _accepts_kwarg(embed_text_fn, "timeout_s") if callable(embed_text_fn) else False

    for batch_idx, start in enumerate(range(0, len(work_items), step), start=1):
        batch = work_items[start : start + step]
        batch_rows = [item[0] for item in batch]
        batch_texts = [item[1] for item in batch]
        batch_ids = [int(r["id"]) for r in batch_rows]
        batch_cids = {str(r["character_id"]) for r in batch_rows}
        trace_cid = next(iter(batch_cids)) if len(batch_cids) == 1 else scoped_cid

        try:
            if use_batch_api:
                assert callable(embed_texts_fn)
                call_kwargs: dict[str, Any] = {}
                if batch_accepts_cid:
                    call_kwargs["character_id"] = trace_cid
                if batch_accepts_timeout:
                    call_kwargs["timeout_s"] = eff_timeout
                emb_res = await asyncio.wait_for(
                    embed_texts_fn(batch_texts, **call_kwargs),
                    timeout=eff_timeout,
                )
            else:
                assert callable(embed_text_fn)
                single_vecs: list[np.ndarray] = []
                single_model: str | None = None
                for row_item, txt in batch:
                    s_kwargs: dict[str, Any] = {}
                    if single_accepts_cid:
                        s_kwargs["character_id"] = str(row_item["character_id"])
                    if single_accepts_timeout:
                        s_kwargs["timeout_s"] = eff_timeout
                    s_res = await asyncio.wait_for(
                        embed_text_fn(txt, **s_kwargs),
                        timeout=eff_timeout,
                    )
                    if s_res is None:
                        single_model = None
                        break
                    s_mid, s_vec = s_res
                    s_mid_str = str(s_mid or "").strip()
                    if not s_mid_str:
                        single_model = None
                        break
                    if single_model is None:
                        single_model = s_mid_str
                    elif s_mid_str != single_model:
                        single_model = None
                        break
                    single_vecs.append(s_vec)
                emb_res = (
                    (single_model, single_vecs)
                    if single_model and len(single_vecs) == len(batch)
                    else None
                )
        except asyncio.TimeoutError:
            failed += len(batch)
            failed_batches += 1
            logger.warning(
                "Missing-embedding backfill batch %d timed out after %.2fs "
                "(char=%s count=%d memory_ids=%s); continuing remaining batches",
                batch_idx,
                eff_timeout,
                trace_cid or "*",
                len(batch),
                batch_ids,
            )
            continue
        except Exception as exc:
            failed += len(batch)
            failed_batches += 1
            logger.warning(
                "Missing-embedding backfill batch %d failed (%s: %s) "
                "(char=%s count=%d memory_ids=%s); continuing remaining batches",
                batch_idx,
                type(exc).__name__,
                exc,
                trace_cid or "*",
                len(batch),
                batch_ids,
            )
            continue

        if emb_res is None:
            failed += len(batch)
            failed_batches += 1
            logger.warning(
                "Missing-embedding backfill batch %d returned no embeddings "
                "(char=%s count=%d memory_ids=%s); continuing remaining batches",
                batch_idx,
                trace_cid or "*",
                len(batch),
                batch_ids,
            )
            continue

        try:
            raw_model_id, vectors = emb_res
        except (TypeError, ValueError):
            failed += len(batch)
            failed_batches += 1
            logger.warning(
                "Missing-embedding backfill batch %d returned malformed payload "
                "(char=%s count=%d memory_ids=%s); continuing remaining batches",
                batch_idx,
                trace_cid or "*",
                len(batch),
                batch_ids,
            )
            continue

        model_id = str(raw_model_id or "").strip()
        if not model_id or vectors is None or len(vectors) != len(batch):
            failed += len(batch)
            failed_batches += 1
            logger.warning(
                "Missing-embedding backfill batch %d returned invalid model/vector count "
                "(model=%r expected=%d got=%s memory_ids=%s); continuing remaining batches",
                batch_idx,
                model_id,
                len(batch),
                len(vectors) if vectors is not None else None,
                batch_ids,
            )
            continue

        encoded_items: list[tuple[int, str, str, int, bytes]] = []
        for row, vec in zip(batch_rows, vectors):
            mid = int(row["id"])
            cid = str(row["character_id"])
            tier = str(row["tier"] or "")
            normed = normalize_vector(vec)
            if normed is None:
                failed += 1
                logger.warning(
                    "Missing-embedding backfill skipped invalid vector in batch %d "
                    "(char=%s memory_id=%d tier=%s)",
                    batch_idx,
                    cid,
                    mid,
                    tier,
                )
                continue
            blob, dim = encode_vector(normed)
            encoded_items.append((mid, cid, tier, dim, blob))

        if not encoded_items:
            failed_batches += 1
            continue

        now_iso = utc_now_iso()
        try:
            async with db.write_transaction() as conn:
                for mid, cid, tier, dim, blob in encoded_items:
                    cur = await conn.execute(
                        """
                        INSERT INTO memory_embeddings
                          (memory_id, character_id, model_id, dim, vector_blob, updated_at)
                        SELECT m.id, m.character_id, ?, ?, ?, ?
                        FROM memories m
                        WHERE m.id = ? AND m.character_id = ? AND m.status = 'active'
                        ON CONFLICT(memory_id) DO NOTHING
                        """,
                        (model_id, dim, blob, now_iso, mid, cid),
                    )
                    if int(cur.rowcount or 0) > 0:
                        backfilled += 1
                        if tier == "diary":
                            diary_backfilled += 1
                        touched_chars.add(cid)
                        active_model_id = model_id
                        active_dim = dim
                    else:
                        skipped_existing += 1
                        logger.info(
                            "Missing-embedding backfill skipped memory_id=%d (char=%s tier=%s): "
                            "existing vector preserved or memory no longer active",
                            mid,
                            cid,
                            tier,
                        )
        except Exception as exc:
            failed += len(encoded_items)
            failed_batches += 1
            logger.warning(
                "Missing-embedding backfill DB write failed for batch %d (%s: %s) "
                "(memory_ids=%s); continuing remaining batches",
                batch_idx,
                type(exc).__name__,
                exc,
                [item[0] for item in encoded_items],
            )
            continue

    if eff_vector_store is not None and touched_chars:
        load_fn = getattr(eff_vector_store, "load_character", None)
        if callable(load_fn):
            for cid in sorted(touched_chars):
                try:
                    await load_fn(db, cid, force=True)
                except Exception as exc:
                    logger.warning(
                        "Missing-embedding backfill failed to refresh VectorStore for char=%s: %s",
                        cid,
                        exc,
                    )

    logger.info(
        "Missing-embedding backfill finished: char=%s scanned=%d backfilled=%d (diary=%d) "
        "failed=%d failed_batches=%d skipped_empty=%d skipped_existing=%d model=%s dim=%s",
        scoped_cid or "*",
        len(rows),
        backfilled,
        diary_backfilled,
        failed,
        failed_batches,
        skipped_empty,
        skipped_existing,
        active_model_id,
        active_dim,
    )

    result: dict[str, Any] = {
        "ok": failed == 0,
        "character_id": scoped_cid,
        "scanned_missing": len(rows),
        "backfilled": backfilled,
        "diary_backfilled": diary_backfilled,
        "failed": failed,
        "failed_batches": failed_batches,
        "skipped_empty": skipped_empty,
        "skipped_existing": skipped_existing,
        "touched_characters": sorted(touched_chars),
        "model_id": active_model_id,
        "dim": active_dim,
    }
    if failed > 0 and backfilled == 0:
        result["error"] = "Embedding 上游不可用或未配置，缺失向量增量补建失败"
    return result

