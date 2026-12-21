from __future__ import annotations

import base64
import hashlib
import json
import logging
import re
import uuid
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from app.config import Settings
from app.db.crypto import redact_headers
from app.db.database import Database, utc_now_iso

logger = logging.getLogger(__name__)

_DATA_URI_RE = re.compile(
    r"^data:(?P<mime>[a-zA-Z0-9.+_-]+/[a-zA-Z0-9.+_-]+)(?:;[^,]*)?;base64,(?P<b64>.*)$",
    re.DOTALL,
)
_SENSITIVE_QUERY_KEYS = frozenset({"key", "api_key", "apikey", "token", "access_token"})


def _summarize_base64(mime: str, b64_payload: str) -> str:
    compact = re.sub(r"\s+", "", b64_payload)
    try:
        padded = compact + "=" * (-len(compact) % 4)
        raw = base64.b64decode(padded, validate=False)
    except Exception:
        raw = compact.encode("utf-8", errors="ignore")
    sha16 = hashlib.sha256(raw).hexdigest()[:16]
    return f"[IMAGE_BASE64_OMITTED: mime={mime}, bytes={len(raw)}, sha256={sha16}]"


def redact_url_secrets(url: str) -> str:
    """Redact embedded URL userinfo and sensitive query parameters (e.g. ?key=...) from outbound URLs."""
    try:
        parts = urlsplit(url)
    except Exception:
        return url
    changed = False
    new_netloc = parts.netloc
    if "@" in new_netloc:
        _, host_part = new_netloc.rsplit("@", 1)
        new_netloc = f"***@{host_part}"
        changed = True
    new_query = parts.query
    if parts.query:
        redacted_pairs: list[tuple[str, str]] = []
        for k, v in parse_qsl(parts.query, keep_blank_values=True):
            if k.lower() in _SENSITIVE_QUERY_KEYS:
                redacted_pairs.append((k, "[REDACTED]"))
                changed = True
            else:
                redacted_pairs.append((k, v))
        new_query = urlencode(redacted_pairs, safe="[]")
    if not changed:
        return url
    return urlunsplit((parts.scheme, new_netloc, parts.path, new_query, parts.fragment))


def sanitize_wire_payload(obj: Any) -> Any:
    """Recursively deep-copy wire payloads, omitting base64 blobs and redacting headers."""
    if isinstance(obj, str):
        m = _DATA_URI_RE.match(obj)
        if m:
            return _summarize_base64(m.group("mime"), m.group("b64"))
        return obj

    if isinstance(obj, list):
        return [sanitize_wire_payload(item) for item in obj]

    if isinstance(obj, tuple):
        return [sanitize_wire_payload(item) for item in obj]

    if isinstance(obj, dict):
        result: dict[str, Any] = {}
        for k, v in obj.items():
            key_lower = k.lower() if isinstance(k, str) else ""
            if key_lower == "headers" and isinstance(v, dict):
                result[k] = redact_headers({hk: sanitize_wire_payload(hv) for hk, hv in v.items()})
            elif key_lower == "url" and isinstance(v, str):
                sanitized_str = sanitize_wire_payload(v)
                result[k] = redact_url_secrets(sanitized_str) if isinstance(sanitized_str, str) else sanitized_str
            elif key_lower in ("inline_data", "inlinedata") and isinstance(v, dict):
                inline_copy = {ik: sanitize_wire_payload(iv) for ik, iv in v.items()}
                raw_data = inline_copy.get("data")
                if isinstance(raw_data, str) and raw_data and not raw_data.startswith("[IMAGE_BASE64_OMITTED:"):
                    mime = (
                        inline_copy.get("mime_type")
                        or inline_copy.get("mimeType")
                        or "application/octet-stream"
                    )
                    inline_copy["data"] = _summarize_base64(str(mime), raw_data)
                result[k] = inline_copy
            else:
                result[k] = sanitize_wire_payload(v)
        return result

    return obj


def _parse_json_safe(raw: str | None, fallback: Any) -> Any:
    if not raw:
        return fallback
    try:
        return json.loads(raw)
    except Exception:
        return fallback


def _row_to_trace(row: Any) -> dict[str, Any]:
    return {
        "id": row["id"],
        "purpose": row["purpose"],
        "character_id": row["character_id"],
        "provider_id": row["provider_id"],
        "model_id": row["model_id"],
        "manifest": _parse_json_safe(row["manifest_json"], {}),
        "wire_request": _parse_json_safe(row["wire_request_json"], {}),
        "response_meta": _parse_json_safe(row["wire_response_meta"], {}),
        "status": row["status"],
        "created_at": row["created_at"],
    }


class WireInspector:
    """Persists sanitized outbound LLM snapshots with bounded rolling retention."""

    def __init__(self, db: Database, settings: Settings) -> None:
        self.db = db
        self.settings = settings

    async def _get_limits(self, conn: Any) -> tuple[int, int]:
        max_rows = self.settings.trace_max_rows
        max_bytes = self.settings.trace_max_bytes
        async with conn.execute(
            "SELECT key, value_json FROM system_config WHERE key IN ('trace_max_rows', 'trace_max_bytes')"
        ) as cur:
            rows = await cur.fetchall()
        for row in rows:
            try:
                val = int(json.loads(row["value_json"]))
            except Exception:
                continue
            if val <= 0:
                continue
            if row["key"] == "trace_max_rows":
                max_rows = val
            elif row["key"] == "trace_max_bytes":
                max_bytes = val
        return max(1, max_rows), max(1, max_bytes)

    async def record_trace(
        self,
        *,
        trace_id: str | None = None,
        purpose: str,
        character_id: str | None = None,
        provider_id: str | None = None,
        model_id: str | None = None,
        manifest: Any,
        wire_request: Any,
        response_meta: dict[str, Any] | None = None,
        status: str,
    ) -> str:
        tid = trace_id or f"tr_{uuid.uuid4().hex[:16]}"
        sanitized_wire = sanitize_wire_payload(wire_request)
        manifest_json = json.dumps(manifest if manifest is not None else {}, ensure_ascii=False, default=str)
        wire_request_json = json.dumps(sanitized_wire if sanitized_wire is not None else {}, ensure_ascii=False, default=str)
        response_meta_json = json.dumps(response_meta if response_meta is not None else {}, ensure_ascii=False, default=str)
        now = utc_now_iso()

        async with self.db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO llm_call_traces
                  (id, purpose, character_id, provider_id, model_id,
                   manifest_json, wire_request_json, wire_response_meta, status, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    tid,
                    purpose,
                    character_id,
                    provider_id,
                    model_id,
                    manifest_json,
                    wire_request_json,
                    response_meta_json,
                    status,
                    now,
                ),
            )
            await self._evict_locked(conn, keep_trace_id=tid)

        return tid

    async def _evict_locked(self, conn: Any, *, keep_trace_id: str) -> None:
        max_rows, max_bytes = await self._get_limits(conn)
        async with conn.execute(
            """
            SELECT
              id,
              LENGTH(CAST(manifest_json AS BLOB))
                + LENGTH(CAST(wire_request_json AS BLOB))
                + LENGTH(CAST(wire_response_meta AS BLOB)) AS byte_size
            FROM llm_call_traces
            ORDER BY created_at ASC, rowid ASC
            """
        ) as cur:
            rows = list(await cur.fetchall())

        total_rows = len(rows)
        total_bytes = sum(int(r["byte_size"] or 0) for r in rows)
        if total_rows <= max_rows and total_bytes <= max_bytes:
            return

        to_delete: list[str] = []
        for row in rows:
            if total_rows <= max_rows and total_bytes <= max_bytes:
                break
            rid = row["id"]
            if rid == keep_trace_id:
                continue
            to_delete.append(rid)
            total_rows -= 1
            total_bytes -= int(row["byte_size"] or 0)

        if to_delete:
            placeholders = ",".join("?" for _ in to_delete)
            await conn.execute(
                f"DELETE FROM llm_call_traces WHERE id IN ({placeholders})",
                tuple(to_delete),
            )
            logger.info(
                "WireInspector evicted %d old traces (remaining_rows=%d, remaining_bytes=%d)",
                len(to_delete),
                total_rows,
                total_bytes,
            )

    async def get_latest_chat_trace(self) -> dict[str, Any] | None:
        row = await self.db.fetchone(
            """
            SELECT * FROM llm_call_traces
            WHERE purpose = 'chat_main'
              AND COALESCE(json_extract(manifest_json, '$.task'), '') = ''
            ORDER BY created_at DESC, rowid DESC
            LIMIT 1
            """
        )
        return _row_to_trace(row) if row is not None else None

    async def list_traces(
        self,
        purpose: str | None = None,
        character_id: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        safe_limit = max(1, min(int(limit), 200))
        safe_offset = max(0, int(offset))

        clauses: list[str] = []
        params: list[Any] = []
        if purpose:
            clauses.append("purpose = ?")
            params.append(purpose)
        if character_id:
            clauses.append("character_id = ?")
            params.append(character_id)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.extend([safe_limit, safe_offset])
        rows = await self.db.fetchall(
            f"""
            SELECT * FROM llm_call_traces
            {where_sql}
            ORDER BY created_at DESC, rowid DESC
            LIMIT ? OFFSET ?
            """,
            params,
        )
        return [_row_to_trace(r) for r in rows]

    async def get_trace(self, trace_id: str) -> dict[str, Any] | None:
        row = await self.db.fetchone(
            "SELECT * FROM llm_call_traces WHERE id = ?",
            (trace_id,),
        )
        return _row_to_trace(row) if row is not None else None
