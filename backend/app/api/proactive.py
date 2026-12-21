"""Proactive messaging & push notification REST API (config, records, test-push)."""

from __future__ import annotations

import json
import logging
from typing import Any

from fastapi import APIRouter, Body, Depends, Query, Request
from pydantic import BaseModel, ConfigDict, Field

from app.auth.deps import get_container, require_auth
from app.config import AppError
from app.proactive.dispatcher import (
    PushDispatcher,
    load_proactive_config,
    save_proactive_config,
)
from app.proactive.engine import ProactiveEngine
from app.proactive.persona_judge import PersonaJudge

logger = logging.getLogger(__name__)

VALID_PROACTIVE_STATUSES = frozenset(
    {"pending", "judged_drop", "dispatched", "acked", "fallback_sent", "failed"}
)

router = APIRouter(
    prefix="/api",
    dependencies=[Depends(require_auth)],
    tags=["proactive"],
)


class ProactiveConfigUpdateRequest(BaseModel):
    """Partial or full update payload for proactive messaging & ntfy push config.

    Uses ``extra="ignore"`` so clients can round-trip GET responses containing
    read-only fields (e.g. ``has_ntfy_token``, ``ntfy_token_hint``) safely without 422.
    """

    model_config = ConfigDict(extra="ignore")

    enabled: bool | None = None
    quiet_start: str | None = None
    quiet_end: str | None = None
    intensity: str | None = None
    daily_limit_per_char: int | None = None
    unanswered_pause_after: int | None = None
    cooldown_minutes: int | None = None
    persona_judge_min_score: int | None = None
    ntfy_enabled: bool | None = None
    ntfy_url: str | None = None
    ntfy_topic: str | None = None
    public_base_url: str | None = None
    ntfy_token: str | None = None
    clear_ntfy_token: bool | None = None
    character_enabled: dict[str, bool] | None = None
    native_apk_push_enabled: bool | None = None
    town_event_push_enabled: bool | None = None
    ack_timeout_seconds: float | None = None
    base_interval_minutes: int | None = None


class ProactiveTestPushRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    character_id: str | None = Field(default=None, max_length=120)
    text: str | None = Field(default=None, max_length=500)


def _get_push_dispatcher(request: Request) -> PushDispatcher:
    container = get_container(request)
    dispatcher = getattr(container, "push_dispatcher", None)
    if isinstance(dispatcher, PushDispatcher):
        return dispatcher

    cached = getattr(request.app.state, "push_dispatcher", None)
    if isinstance(cached, PushDispatcher) and cached.db is container.db:
        return cached

    dispatcher = PushDispatcher(
        db=container.db,
        settings=container.settings,
        secrets=container.secrets,
        ws_hub=container.ws_hub,
    )
    request.app.state.push_dispatcher = dispatcher
    return dispatcher


def _get_proactive_engine(request: Request) -> ProactiveEngine:
    container = get_container(request)
    engine = getattr(container, "proactive_engine", None)
    if isinstance(engine, ProactiveEngine):
        return engine

    cached = getattr(request.app.state, "proactive_engine", None)
    if isinstance(cached, ProactiveEngine) and cached.db is container.db:
        return cached

    dispatcher = _get_push_dispatcher(request)
    decision_client = getattr(container, "decision_client", None)
    judge = PersonaJudge(
        llm_client=container.llm_client,
        settings=container.settings,
        decision_client=decision_client,
    )
    engine = ProactiveEngine(
        db=container.db,
        settings=container.settings,
        secrets=container.secrets,
        timeline_service=container.timeline_service,
        persona_judge=judge,
        dispatcher=dispatcher,
        llm_client=container.llm_client,
        ws_hub=container.ws_hub,
        decision_client=decision_client,
    )
    request.app.state.proactive_engine = engine
    return engine


def _parse_judge_json(raw: str | None) -> dict[str, Any] | None:
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
        return {"value": parsed}
    except Exception:  # noqa: BLE001
        return {"raw": str(raw)[:300]}


def _serialize_record(row: Any) -> dict[str, Any]:
    keys = row.keys()
    return {
        "id": int(row["id"]),
        "character_id": str(row["character_id"]),
        "character_name": row["character_name"] if "character_name" in keys else None,
        "intent": str(row["intent"]),
        "dedupe_key": str(row["dedupe_key"]),
        "status": str(row["status"]),
        "judge_result": _parse_judge_json(row["judge_result_json"]),
        "message_id": int(row["message_id"]) if row["message_id"] is not None else None,
        "message_content": row["message_content"] if "message_content" in keys else None,
        "delivery_channel": row["delivery_channel"],
        "fallback_used": bool(row["fallback_used"]),
        "error_text": row["error_text"],
        "created_at": str(row["created_at"]),
        "updated_at": str(row["updated_at"]),
    }


@router.get("/proactive/config")
async def get_proactive_config(request: Request) -> dict[str, Any]:
    """Return sanitized proactive & push config (never exposes plaintext ntfy_token)."""
    container = get_container(request)
    return await load_proactive_config(
        container.db,
        container.secrets,
        include_decrypted_token=False,
    )


@router.put("/proactive/config")
async def update_proactive_config(
    body: ProactiveConfigUpdateRequest,
    request: Request,
) -> dict[str, Any]:
    """Validate and update proactive & push config, encrypting ntfy_token with AES-256-GCM."""
    container = get_container(request)
    updates = body.model_dump(exclude_unset=True)
    return await save_proactive_config(container.db, container.secrets, updates)


@router.get("/proactive/records")
async def list_proactive_records(
    request: Request,
    character_id: str | None = Query(default=None),
    status: str | None = Query(default=None),
    intent: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    """List proactive opportunity / judge / dispatch / fallback records with filtering & pagination."""
    container = get_container(request)

    conditions: list[str] = []
    params: list[Any] = []

    if character_id is not None and character_id.strip():
        conditions.append("pr.character_id = ?")
        params.append(character_id.strip())

    if status is not None and status.strip():
        clean_status = status.strip()
        if clean_status not in VALID_PROACTIVE_STATUSES:
            raise AppError(
                "ERR_INVALID_PROACTIVE_STATUS",
                f"无效的状态筛选值：{clean_status}",
                status_code=400,
                detail={"status": clean_status, "allowed": sorted(VALID_PROACTIVE_STATUSES)},
            )
        conditions.append("pr.status = ?")
        params.append(clean_status)

    if intent is not None and intent.strip():
        conditions.append("pr.intent = ?")
        params.append(intent.strip())

    where_sql = f"WHERE {' AND '.join(conditions)}" if conditions else ""

    count_row = await container.db.fetchone(
        f"SELECT COUNT(*) AS cnt FROM proactive_records pr {where_sql}",
        params,
    )
    total = int(count_row["cnt"]) if count_row is not None else 0

    rows = await container.db.fetchall(
        f"""
        SELECT pr.*,
               c.name AS character_name,
               tm.content AS message_content
        FROM proactive_records pr
        LEFT JOIN characters c ON c.id = pr.character_id
        LEFT JOIN timeline_messages tm ON tm.id = pr.message_id
        {where_sql}
        ORDER BY pr.created_at DESC, pr.id DESC
        LIMIT ? OFFSET ?
        """,
        [*params, limit, offset],
    )

    return {
        "records": [_serialize_record(r) for r in rows],
        "total": total,
        "limit": limit,
        "offset": offset,
    }


@router.post("/proactive/test-push")
async def trigger_test_push(
    request: Request,
    body: ProactiveTestPushRequest | None = Body(default=None),
) -> dict[str, Any]:
    """Send a one-click test push notification to verify the push pipeline end-to-end."""
    dispatcher = _get_push_dispatcher(request)
    payload = body or ProactiveTestPushRequest()
    result = await dispatcher.send_test_push(
        character_id=payload.character_id,
        text=payload.text,
    )
    return result.to_dict()
