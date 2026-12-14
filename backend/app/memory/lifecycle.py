"""Memory lifecycle management: five-tier soft decay, mild emotion modulation, and nightly consolidation.

Design guarantees:
- Soft decay multiplier is strictly bounded in [0.65, 1.0]: never silently deletes memories.
- Emotion modulation is strictly bounded in [0.85, 1.15]: nudges congruent memories without overpowering relevance.
- Nightly consolidation (`consolidate_old_memories`) strictly scopes by `character_id` and 100% protects
  `imprint`, `pinned`, `durable`, and `diary` memories untouched.
"""

from __future__ import annotations

import json
import logging
import math
import re
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np

from app.db.database import Database, utc_now_iso
from app.memory.classifier import tokenize_zh

logger = logging.getLogger(__name__)

# Five-tier durability half-lives in days (soft decay; pinned never decays)
DURABILITY_HALF_LIFE_DAYS: dict[str, float] = {
    "ephemeral": 1.0,
    "short": 14.0,
    "normal": 120.0,
    "durable": 730.0,
    "pinned": math.inf,
}

# Emotion congruence keyword families
_WARM_JOY_RE = re.compile(
    r"(?:开心|高兴|快乐|笑|温暖|甜蜜|喜欢|约会|汽水|礼物|表白|告白|纪念|幸福|惊喜|心动|浪漫|庆祝)"
)
_SORROW_COMFORT_RE = re.compile(
    r"(?:难过|伤心|哭|想念|答应|承诺|安慰|抱抱|遗憾|生病|低落|委屈|孤独|陪伴|约定|未竟|挂念)"
)
_CAUTION_BOUNDARY_RE = re.compile(
    r"(?:过敏|讨厌|害怕|忌口|吵架|生气|底线|雷区|不吃|拒绝|受伤|噩梦|怕黑|恐高|伤口)"
)


def _parse_iso_utc(value: str | datetime | None) -> datetime:
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc) if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
    if not value:
        return datetime.now(timezone.utc)
    cleaned = str(value).strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(cleaned)
        return dt.astimezone(timezone.utc) if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return datetime.now(timezone.utc)


def compute_freshness_multiplier(
    durability: str,
    created_at: str | datetime,
    now: datetime | None = None,
) -> float:
    """Compute soft freshness multiplier `0.65 + 0.35 * decay_factor` in [0.65, 1.0]."""
    half_life = DURABILITY_HALF_LIFE_DAYS.get(durability, DURABILITY_HALF_LIFE_DAYS["normal"])
    if math.isinf(half_life) or half_life <= 0:
        return 1.0

    now_dt = _parse_iso_utc(now) if now is not None else datetime.now(timezone.utc)
    created_dt = _parse_iso_utc(created_at)
    age_days = max(0.0, (now_dt - created_dt).total_seconds() / 86400.0)
    decay_factor = 0.5 ** (age_days / half_life)
    return 0.65 + 0.35 * decay_factor


def _get_field(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    try:
        return obj[key]
    except (KeyError, IndexError, TypeError):
        return getattr(obj, key, default)


def compute_emotion_modulation(state_row: Any | None, memory_row: Any | None) -> float:
    """Mild emotion-congruent weight multiplier strictly clamped to [0.85, 1.15].

    Uses `character_states` 4 axes (`mood_joy`, `mood_anger`, `mood_sorrow`, `mood_fear`,
    baseline 6.0 on 1.0..10.0 scale). At neutral baseline 6.0, returns 1.0.
    """
    if state_row is None or memory_row is None:
        return 1.0

    def _axis(name: str) -> float:
        raw = _get_field(state_row, name, 6.0)
        try:
            return max(1.0, min(10.0, float(raw)))
        except (TypeError, ValueError):
            return 6.0

    joy_delta = (_axis("mood_joy") - 6.0) / 4.0       # [-1.25, +1.0]
    anger_delta = (_axis("mood_anger") - 6.0) / 4.0
    sorrow_delta = (_axis("mood_sorrow") - 6.0) / 4.0
    fear_delta = (_axis("mood_fear") - 6.0) / 4.0

    # Fast-path neutral baseline
    if max(abs(joy_delta), abs(anger_delta), abs(sorrow_delta), abs(fear_delta)) < 0.05:
        return 1.0

    content = str(_get_field(memory_row, "content", "") or "")
    atom_type = str(_get_field(memory_row, "atom_type", "unknown") or "unknown")
    imprint_level = str(_get_field(memory_row, "imprint_level", "normal") or "normal")
    polarity = str(_get_field(memory_row, "polarity", "affirm") or "affirm")

    is_warm = bool(_WARM_JOY_RE.search(content)) or atom_type == "relational" or imprint_level == "imprint"
    is_comfort = bool(_SORROW_COMFORT_RE.search(content)) or atom_type == "planned"
    is_caution = bool(_CAUTION_BOUNDARY_RE.search(content)) or polarity == "negate"

    shift = 0.0
    if is_warm:
        shift += 0.10 * joy_delta - 0.05 * max(0.0, anger_delta)
    if is_comfort:
        shift += 0.10 * max(0.0, sorrow_delta) + 0.06 * max(0.0, fear_delta)
    if is_caution:
        shift += 0.08 * max(0.0, fear_delta) + 0.06 * max(0.0, anger_delta)

    # Soft clamp strictly within [0.85, 1.15]
    return round(max(0.85, min(1.15, 1.0 + shift)), 4)


# ---------------------------------------------------------------------------
# Nightly 04:00 low-frequency semantic clustering consolidation
# ---------------------------------------------------------------------------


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


def _decode_vector(blob: bytes | None, dim: int | None) -> np.ndarray | None:
    if not blob or not dim or dim <= 0:
        return None
    try:
        arr = np.frombuffer(blob, dtype="<f4")
        if arr.shape != (dim,) or not np.all(np.isfinite(arr)):
            return None
        norm = float(np.linalg.norm(arr))
        if norm > 1e-12:
            arr = arr / norm
        return arr.astype(np.float32, copy=True)
    except Exception:
        return None


def _token_jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def _cluster_candidates(candidates: list[dict[str, Any]], *, min_cluster_size: int = 2) -> list[list[dict[str, Any]]]:
    """Group old low-importance memory fragments by vector similarity, topic overlap, or lexical/time proximity."""
    n = len(candidates)
    if n < min_cluster_size:
        return []

    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: int, y: int) -> None:
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[ry] = rx

    for i in range(n):
        ci = candidates[i]
        for j in range(i + 1, n):
            cj = candidates[j]
            similar = False

            # 1. Vector cosine similarity when both share (model_id, dim)
            if (
                ci["vec"] is not None
                and cj["vec"] is not None
                and ci["model_id"] == cj["model_id"]
                and ci["dim"] == cj["dim"]
            ):
                if float(np.dot(ci["vec"], cj["vec"])) >= 0.72:
                    similar = True

            # 2. Topic overlap
            if not similar and ci["topics_set"] and cj["topics_set"]:
                if ci["topics_set"] & cj["topics_set"]:
                    similar = True

            # 3. Lexical Jaccard overlap
            if not similar and _token_jaccard(ci["tokens_set"], cj["tokens_set"]) >= 0.25:
                similar = True

            # 4. Same atom_type mundane fragments within 14 days of each other
            if not similar and ci["atom_type"] == cj["atom_type"]:
                day_gap = abs((ci["created_dt"] - cj["created_dt"]).total_seconds()) / 86400.0
                if day_gap <= 14.0:
                    similar = True

            if similar:
                union(i, j)

    groups: dict[int, list[dict[str, Any]]] = {}
    for idx, item in enumerate(candidates):
        groups.setdefault(find(idx), []).append(item)

    return [g for g in groups.values() if len(g) >= min_cluster_size]


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    if not raw_text:
        return None
    cleaned = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence:
        cleaned = fence.group(1).strip()
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def _fallback_condense_cluster(cluster: list[dict[str, Any]]) -> tuple[str, list[str], float]:
    """Deterministic fallback condensation when LLM is unavailable or fails."""
    dates = sorted({c["created_dt"].strftime("%Y-%m-%d") for c in cluster})
    date_prefix = dates[0] if len(dates) == 1 else f"{dates[0]}至{dates[-1]}"

    snippets: list[str] = []
    seen: set[str] = set()
    all_topics: list[str] = []
    for c in cluster:
        txt = str(c["row"]["content"]).strip().rstrip("。；;")
        if txt and txt not in seen:
            seen.add(txt)
            snippets.append(txt[:60])
        for t in c["topics_list"]:
            if t not in all_topics:
                all_topics.append(t)

    joined = "；".join(snippets[:5])
    content = f"{date_prefix}期间的日常片段整合：{joined}。"
    max_imp = max(float(c["row"]["importance"]) for c in cluster)
    return content, all_topics[:6], min(0.55, round(max_imp + 0.05, 3))


async def _llm_condense_cluster(
    llm_client: Any,
    character_id: str,
    cluster: list[dict[str, Any]],
) -> tuple[str, list[str], float] | None:
    """Attempt cheap-model consolidation using `memory_summarizer` route."""
    if llm_client is None or not hasattr(llm_client, "complete"):
        return None

    lines = [
        f"- [{c['created_dt'].strftime('%Y-%m-%d')}] {c['row']['content']}"
        for c in cluster
    ]
    system_prompt = (
        "你是角色独立长期记忆的夜间整理助手。请把同一角色过去零散的低重要度日常碎片凝练为一条简洁、"
        "自然的第一人称高层情景记忆，不要虚构未出现的事实。严格仅输出 JSON："
        '{"content":"凝练后的第一人称情景记忆（30~120字）","topics":["话题1"],"importance":0.45}'
    )
    user_prompt = "请整合以下零散日常记忆碎片：\n" + "\n".join(lines)

    try:
        res = await llm_client.complete(
            purpose="memory_summarizer",
            system_prompt=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
            manifest={"source": "nightly_memory_consolidation", "character_id": character_id, "fragment_count": len(cluster)},
            character_id=character_id,
            params={"temperature": 0.2, "disable_thinking": True},
        )
        parsed = _extract_json_object(res.content)
        if not parsed:
            return None
        content = str(parsed.get("content") or "").strip()
        if not content:
            return None
        topics = [str(t).strip() for t in (parsed.get("topics") or []) if str(t).strip()][:6]
        try:
            imp = max(0.1, min(0.65, float(parsed.get("importance", 0.45))))
        except (TypeError, ValueError):
            imp = 0.45
        return content, topics, imp
    except Exception as exc:
        logger.warning(
            "Nightly consolidation LLM condensation failed for char=%s (falling back to deterministic merge): %s",
            character_id,
            exc,
        )
        return None


async def consolidate_old_memories(
    db: Database,
    llm_client: Any | None,
    character_id: str,
    *,
    age_days: int = 30,
    max_importance: float = 0.45,
    now: datetime | None = None,
    min_cluster_size: int = 2,
) -> dict[str, Any]:
    """Nightly 04:00 low-frequency semantic clustering consolidation for a single character bucket.

    STRICT INVARIANTS:
    - Hard-isolated by `character_id`.
    - ONLY touches `status='active'`, older than `age_days`, `importance <= max_importance`.
    - 100% PROTECTS `tier IN ('pinned', 'diary')`, `durability IN ('pinned', 'durable')`,
      and `imprint_level = 'imprint'` — never modifies or archives them!
    """
    now_dt = _parse_iso_utc(now) if now is not None else datetime.now(timezone.utc)
    cutoff_iso = (now_dt - timedelta(days=age_days)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")

    rows = await db.fetchall(
        """
        SELECT m.*, e.vector_blob, e.model_id AS emb_model_id, e.dim AS emb_dim
        FROM memories m
        LEFT JOIN memory_embeddings e
          ON e.memory_id = m.id AND e.character_id = m.character_id
        WHERE m.character_id = ?
          AND m.status = 'active'
          AND m.created_at <= ?
          AND m.importance <= ?
          AND m.tier NOT IN ('pinned', 'diary')
          AND m.durability NOT IN ('pinned', 'durable')
          AND m.imprint_level != 'imprint'
        ORDER BY m.created_at ASC, m.id ASC
        """,
        (character_id, cutoff_iso, float(max_importance)),
    )

    candidates: list[dict[str, Any]] = []
    for r in rows:
        # Defense-in-depth invariant guard
        if (
            r["character_id"] != character_id
            or r["tier"] in ("pinned", "diary")
            or r["durability"] in ("pinned", "durable")
            or r["imprint_level"] == "imprint"
            or r["status"] != "active"
        ):
            continue
        topics_list = [str(t) for t in _parse_json_list(r["topics_json"]) if str(t).strip()]
        tokens = set(str(r["tokenized_content"] or "").split())
        candidates.append(
            {
                "row": r,
                "id": int(r["id"]),
                "atom_type": str(r["atom_type"]),
                "created_dt": _parse_iso_utc(r["created_at"]),
                "topics_list": topics_list,
                "topics_set": set(topics_list),
                "tokens_set": tokens,
                "vec": _decode_vector(r["vector_blob"], r["emb_dim"]),
                "model_id": r["emb_model_id"],
                "dim": r["emb_dim"],
            }
        )

    clusters = _cluster_candidates(candidates, min_cluster_size=min_cluster_size)
    created_ids: list[int] = []
    archived_ids: list[int] = []

    for cluster in clusters:
        condensed = await _llm_condense_cluster(llm_client, character_id, cluster)
        if condensed is None:
            condensed = _fallback_condense_cluster(cluster)
        new_content, new_topics, new_importance = condensed

        # Merge source_msg_ids from all archived fragments for provenance
        merged_sources: list[int] = []
        seen_src: set[int] = set()
        member_ids: list[int] = []
        for item in cluster:
            member_ids.append(item["id"])
            for mid in _parse_json_list(item["row"]["source_msg_ids_json"]):
                try:
                    imid = int(mid)
                except (TypeError, ValueError):
                    continue
                if imid not in seen_src:
                    seen_src.add(imid)
                    merged_sources.append(imid)

        now_iso = utc_now_iso()
        tokenized = tokenize_zh(new_content)
        placeholders = ",".join("?" for _ in member_ids)

        async with db.write_transaction() as conn:
            cur = await conn.execute(
                """
                INSERT INTO memories (
                  character_id, tier, atom_type, durability, imprint_level,
                  subject, polarity, content, evidence_excerpt, tokenized_content,
                  topics_json, importance, salience, reinforcement_count, mention_policy,
                  source_msg_ids_json, status, created_at, updated_at
                )
                VALUES (?, 'episodic', 'episodic', 'normal', 'normal',
                        '', 'affirm', ?, NULL, ?,
                        ?, ?, ?, 0, 'direct',
                        ?, 'active', ?, ?)
                """,
                (
                    character_id,
                    new_content,
                    tokenized,
                    json.dumps(new_topics, ensure_ascii=False),
                    float(new_importance),
                    float(new_importance),
                    json.dumps(merged_sources),
                    now_iso,
                    now_iso,
                ),
            )
            new_id = int(cur.lastrowid)

            # Archive ONLY eligible non-protected rows belonging strictly to character_id
            await conn.execute(
                f"""
                UPDATE memories
                SET status = 'archived', updated_at = ?
                WHERE character_id = ?
                  AND id IN ({placeholders})
                  AND tier NOT IN ('pinned', 'diary')
                  AND durability NOT IN ('pinned', 'durable')
                  AND imprint_level != 'imprint'
                """,
                (now_iso, character_id, *member_ids),
            )

        created_ids.append(new_id)
        archived_ids.extend(member_ids)

    logger.info(
        "Nightly memory consolidation finished: char=%s scanned=%d clusters=%d archived=%d created=%d",
        character_id,
        len(candidates),
        len(clusters),
        len(archived_ids),
        len(created_ids),
    )

    return {
        "character_id": character_id,
        "scanned_candidates": len(candidates),
        "clusters_consolidated": len(clusters),
        "archived_count": len(archived_ids),
        "archived_ids": archived_ids,
        "created_ids": created_ids,
    }

