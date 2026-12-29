"""Prompt inspector traces, prompt_slots ordering/config, and dry-run preview API."""

from __future__ import annotations

import json
import logging
from typing import Any

from fastapi import APIRouter, Depends, Query, Request
from pydantic import BaseModel, Field

from app.auth.deps import get_container, require_auth
from app.auth.service import AuthSessionInfo
from app.config import AppError
from app.db.database import utc_now_iso
from app.llm.route_registry import DECISION_PURPOSES, RETRIEVAL_PURPOSES
from app.prompt.composer import PromptComposer

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["prompt"])

_SAFE_MANIFEST_MODE_SQL = (
    "CASE WHEN json_valid(manifest_json) THEN json_extract(manifest_json, '$.mode') ELSE NULL END"
)
_SAFE_MANIFEST_TASK_SQL = (
    "CASE WHEN json_valid(manifest_json) THEN json_extract(manifest_json, '$.task') ELSE NULL END"
)
_DECISION_PURPOSES_SQL = ", ".join(f"'{p}'" for p in sorted(DECISION_PURPOSES))
_RETRIEVAL_PURPOSES_SQL = ", ".join(f"'{p}'" for p in sorted(RETRIEVAL_PURPOSES))
_NON_CHAT_PURPOSES_SQL = ", ".join(
    f"'{p}'" for p in sorted(DECISION_PURPOSES | RETRIEVAL_PURPOSES)
)


class PromptSlotItemUpdate(BaseModel):
    id: str | None = None
    slot_key: str | None = None
    sort_order: int | None = None
    enabled: bool | None = None
    template_text: str | None = None
    max_chars: int | None = None


class PromptSlotsBatchUpdateRequest(BaseModel):
    slots: list[PromptSlotItemUpdate] = Field(default_factory=list)


class PromptPreviewRequest(BaseModel):
    character_id: str
    channel: str = "in_person"
    room_id: str | None = None
    room_key: str | None = None
    sample_message: str | None = None
    extra_dynamic: dict[str, str] | None = None


def _safe_json_loads(raw: str | None, fallback: Any) -> Any:
    if not raw:
        return fallback
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return fallback


def _row_to_trace(row: Any, *, include_wire: bool = True) -> dict[str, Any]:
    item: dict[str, Any] = {
        "id": row["id"],
        "purpose": row["purpose"],
        "character_id": row["character_id"],
        "provider_id": row["provider_id"],
        "model_id": row["model_id"],
        "manifest": _safe_json_loads(row["manifest_json"], {}),
        "wire_response_meta": _safe_json_loads(row["wire_response_meta"], {}),
        "status": row["status"],
        "created_at": row["created_at"],
    }
    if include_wire:
        item["wire_request"] = _safe_json_loads(row["wire_request_json"], {})
    return item


def _row_to_slot(row: Any) -> dict[str, Any]:
    return {
        "id": row["id"],
        "slot_key": row["slot_key"],
        "display_name": row["display_name"],
        "section": row["section"],
        "sort_order": int(row["sort_order"]),
        "enabled": bool(row["enabled"]),
        "template_text": row["template_text"],
        "max_chars": row["max_chars"],
        "updated_at": row["updated_at"],
    }


@router.get("/traces/latest-chat")
async def get_latest_chat_trace(
    request: Request,
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    container = get_container(request)
    row = await container.db.fetchone(
        """
        SELECT *
        FROM llm_call_traces
        WHERE purpose = 'chat_main'
          AND COALESCE(json_extract(manifest_json, '$.task'), '') = ''
        ORDER BY created_at DESC, rowid DESC
        LIMIT 1
        """
    )
    if row is None:
        return {"trace": None}
    return {"trace": _row_to_trace(row, include_wire=True)}


@router.get("/traces")
async def list_traces(
    request: Request,
    purpose: str | None = None,
    character_id: str | None = None,
    mode: str | None = None,
    purpose_group: str | None = None,
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    container = get_container(request)
    conditions: list[str] = []
    params: list[Any] = []

    if purpose:
        conditions.append("purpose = ?")
        params.append(purpose)
    if character_id:
        conditions.append("character_id = ?")
        params.append(character_id)

    clean_mode = mode.strip().lower() if isinstance(mode, str) and mode.strip() else None
    if clean_mode:
        if clean_mode == "decision":
            conditions.append(f"{_SAFE_MANIFEST_MODE_SQL} = 'decision'")
        elif clean_mode == "retrieval":
            conditions.append(
                f"(purpose IN ({_RETRIEVAL_PURPOSES_SQL}) OR {_SAFE_MANIFEST_MODE_SQL} = 'retrieval')"
            )
        elif clean_mode == "chat":
            conditions.append(
                f"(purpose NOT IN ({_NON_CHAT_PURPOSES_SQL}) "
                f"AND COALESCE({_SAFE_MANIFEST_MODE_SQL}, '') NOT IN ('decision', 'retrieval'))"
            )
        else:
            conditions.append(f"{_SAFE_MANIFEST_MODE_SQL} = ?")
            params.append(clean_mode)

    clean_group = (
        purpose_group.strip().lower()
        if isinstance(purpose_group, str) and purpose_group.strip()
        else None
    )
    if clean_group and clean_group != "all":
        if clean_group == "chat_main":
            conditions.append("purpose = 'chat_main'")
        elif clean_group == "schedule":
            conditions.append(
                "(purpose IN ('schedule_planner', 'schedule_revisor') "
                f"OR {_SAFE_MANIFEST_TASK_SQL} IN ('schedule_revisor_gate15'))"
            )
        elif clean_group == "memory":
            conditions.append("(purpose = 'memory_summarizer' OR purpose LIKE 'memory_%')")
        elif clean_group == "air_judge":
            conditions.append("purpose IN ('air_judge_a', 'air_judge_b')")
        elif clean_group == "decision":
            conditions.append(
                f"(purpose IN ({_DECISION_PURPOSES_SQL}) OR {_SAFE_MANIFEST_MODE_SQL} = 'decision')"
            )
        elif clean_group == "proactive":
            conditions.append(
                "(purpose = 'persona_judge' "
                f"OR {_SAFE_MANIFEST_TASK_SQL} IN ('persona_judge', 'proactive_draft', 'proactive_pregate', 'proactive_batch_pre_gate'))"
            )
        elif clean_group == "retrieval":
            conditions.append(f"purpose IN ({_RETRIEVAL_PURPOSES_SQL})")
        else:
            logger.info("GET /api/traces falling back to exact purpose match for unknown purpose_group=%r", clean_group)
            conditions.append("purpose = ?")
            params.append(clean_group)

    where_sql = f"WHERE {' AND '.join(conditions)}" if conditions else ""

    count_row = await container.db.fetchone(
        f"SELECT COUNT(*) AS cnt FROM llm_call_traces {where_sql}",
        params,
    )
    total = int(count_row["cnt"]) if count_row is not None else 0

    rows = await container.db.fetchall(
        f"""
        SELECT *
        FROM llm_call_traces
        {where_sql}
        ORDER BY created_at DESC, rowid DESC
        LIMIT ? OFFSET ?
        """,
        [*params, limit, offset],
    )
    return {
        "traces": [_row_to_trace(r, include_wire=True) for r in rows],
        "total": total,
        "limit": limit,
        "offset": offset,
    }


@router.get("/traces/{trace_id}")
async def get_trace_detail(
    trace_id: str,
    request: Request,
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    container = get_container(request)
    row = await container.db.fetchone(
        "SELECT * FROM llm_call_traces WHERE id = ?",
        (trace_id,),
    )
    if row is None:
        raise AppError(
            "ERR_TRACE_NOT_FOUND",
            f"抓包记录不存在：{trace_id}",
            status_code=404,
            detail={"trace_id": trace_id},
        )
    return _row_to_trace(row, include_wire=True)


@router.get("/prompt-slots")
async def list_prompt_slots(
    request: Request,
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    container = get_container(request)
    rows = await container.db.fetchall(
        "SELECT * FROM prompt_slots ORDER BY sort_order ASC, id ASC"
    )
    return {"slots": [_row_to_slot(r) for r in rows]}


@router.put("/prompt-slots")
async def update_prompt_slots(
    body: PromptSlotsBatchUpdateRequest,
    request: Request,
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    if not body.slots:
        raise AppError("ERR_INVALID_PROMPT_SLOTS", "slots 列表不能为空", status_code=400)

    container = get_container(request)
    now = utc_now_iso()

    async with container.db.write_transaction() as conn:
        for item in body.slots:
            if not item.slot_key and not item.id:
                raise AppError(
                    "ERR_INVALID_PROMPT_SLOTS",
                    "每条槽位更新必须提供 slot_key 或 id",
                    status_code=400,
                )

            if item.slot_key:
                async with conn.execute(
                    "SELECT * FROM prompt_slots WHERE slot_key = ?",
                    (item.slot_key,),
                ) as cur:
                    existing = await cur.fetchone()
            else:
                async with conn.execute(
                    "SELECT * FROM prompt_slots WHERE id = ?",
                    (item.id,),
                ) as cur:
                    existing = await cur.fetchone()

            if existing is None:
                raise AppError(
                    "ERR_PROMPT_SLOT_NOT_FOUND",
                    f"提示词槽位不存在：{item.slot_key or item.id}",
                    status_code=404,
                )

            fields_set = item.model_fields_set
            next_sort = (
                int(item.sort_order)
                if ("sort_order" in fields_set and item.sort_order is not None)
                else int(existing["sort_order"])
            )
            next_enabled = (
                (1 if item.enabled else 0)
                if ("enabled" in fields_set and item.enabled is not None)
                else int(existing["enabled"])
            )
            next_tpl = (
                item.template_text
                if "template_text" in fields_set
                else existing["template_text"]
            )
            if "max_chars" in fields_set:
                if item.max_chars is not None and item.max_chars <= 0:
                    raise AppError(
                        "ERR_INVALID_PROMPT_SLOTS",
                        "max_chars 必须为正整数或 null",
                        status_code=400,
                    )
                next_max_chars = item.max_chars
            else:
                next_max_chars = existing["max_chars"]

            await conn.execute(
                """
                UPDATE prompt_slots
                SET sort_order = ?, enabled = ?, template_text = ?, max_chars = ?, updated_at = ?
                WHERE id = ?
                """,
                (next_sort, next_enabled, next_tpl, next_max_chars, now, existing["id"]),
            )

    rows = await container.db.fetchall(
        "SELECT * FROM prompt_slots ORDER BY sort_order ASC, id ASC"
    )
    return {"slots": [_row_to_slot(r) for r in rows]}


@router.post("/prompt/preview")
async def preview_prompt(
    body: PromptPreviewRequest,
    request: Request,
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    if body.channel not in ("in_person", "phone"):
        raise AppError(
            "ERR_INVALID_CHANNEL",
            f"不支持的对话通道：{body.channel}",
            status_code=400,
        )

    container = get_container(request)
    composer: PromptComposer = container.prompt_composer or PromptComposer(
        container.db,
        container.settings,
        container.timeline_service,
    )

    sample_msg: dict[str, Any] | None = None
    if body.sample_message is not None and body.sample_message != "":
        sample_msg = {
            "id": 0,
            "seq": 0,
            "channel": body.channel,
            "room_key": body.room_key or "",
            "room_id": body.room_id,
            "sender_type": "user",
            "sender_id": "user",
            "visible_char_ids": [body.character_id],
            "content": body.sample_message,
            "attachments": [],
            "created_at": utc_now_iso(),
        }

    composed = await composer.build(
        character_id=body.character_id,
        channel=body.channel,
        room_id=body.room_id,
        room_key=body.room_key,
        extra_dynamic=body.extra_dynamic,
        current_user_message=sample_msg,
        dry_run=True,
    )
    return {
        "system_prompt": composed.system_prompt,
        "messages": composed.messages,
        "manifest": composed.manifest,
    }
