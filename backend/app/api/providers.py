from __future__ import annotations

import json
import logging
import math
import secrets as py_secrets
from typing import Any, Literal

from fastapi import APIRouter, Body, Depends
from pydantic import BaseModel, Field, field_validator

from app.auth.deps import get_container, require_auth
from app.config import AppError
from app.db.crypto import SecretManager, mask_secret_tail
from app.db.database import utc_now_iso
from app.llm.decision_client import (
    DECISION_PROTOCOLS,
    DECISION_ROUTE_MAX_TIMEOUT_S,
    DECISION_ROUTE_MIN_TIMEOUT_S,
    infer_decision_protocol_for_model,
)
from app.llm.route_registry import (
    ALL_MODEL_PURPOSES as MODEL_ROUTE_PURPOSES,
    DECISION_PURPOSES,
    MODEL_ROUTE_PURPOSE_META,
    TESTABLE_ROUTE_PURPOSES as _REGISTRY_TESTABLE_ROUTE_PURPOSES,
    UTILITY_APPLY_TARGET_PURPOSES,
    UTILITY_TEXT_PURPOSES,
)
from app.runtime import AppContainer

logger = logging.getLogger(__name__)

VALID_PROTOCOLS = frozenset(
    {
        "openai_chat",
        "openai_responses",
        "gemini_native",
        "openai_embeddings",
        "openai_rerank",
        "decision_systemone",
        "decision_gemini",
    }
)
ProviderProtocol = Literal[
    "openai_chat",
    "openai_responses",
    "gemini_native",
    "openai_embeddings",
    "openai_rerank",
    "decision_systemone",
    "decision_gemini",
]

# Protocol capabilities: which provider protocols may serve each kind of model route.
CHAT_PROTOCOLS = frozenset({"openai_chat", "openai_responses", "gemini_native"})
EMBEDDING_PROTOCOLS = frozenset({"openai_embeddings", "gemini_native", "openai_chat", "openai_responses"})
RERANK_PROTOCOLS = frozenset({"openai_rerank", "openai_chat", "openai_responses"})
TESTABLE_ROUTE_PURPOSES: tuple[str, ...] = tuple(
    p for p in MODEL_ROUTE_PURPOSES if p in _REGISTRY_TESTABLE_ROUTE_PURPOSES
)

NON_FALLBACK_PURPOSES: frozenset[str] = frozenset({"embedding", "rerank"})

_FALLBACK_REQUEST_FIELDS: frozenset[str] = frozenset(
    {"fallback_provider_id", "fallback_provider_key_id", "fallback_model_id"}
)

router = APIRouter(
    prefix="/api",
    dependencies=[Depends(require_auth)],
    tags=["providers"],
)


def _parse_json_or(raw: str | None, fallback: Any) -> Any:
    if not raw:
        return fallback
    try:
        return json.loads(raw)
    except Exception:
        return fallback


def _normalize_optional_str(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    return stripped if stripped else None


def _normalize_models_list(models: list[str] | None) -> list[str]:
    if not models:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for item in models:
        s = str(item).strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


def _parse_models_list(raw: str | None) -> list[str]:
    parsed = _parse_json_or(raw, [])
    if not isinstance(parsed, list):
        return []
    return _normalize_models_list([str(x) for x in parsed])


def _mask_encrypted_key(
    api_key_enc: str | None,
    secret_mgr: SecretManager,
    label: str,
) -> tuple[bool, str | None]:
    if not api_key_enc:
        return False, None
    try:
        plaintext = secret_mgr.decrypt(api_key_enc)
        return True, mask_secret_tail(plaintext)
    except Exception:
        logger.warning("Failed to decrypt api_key_enc for %s", label)
        return True, "****"


def _serialize_key_group(krow: Any, secret_mgr: SecretManager) -> dict[str, Any]:
    has_key, key_hint = _mask_encrypted_key(
        krow["api_key_enc"],
        secret_mgr,
        f"provider_key {krow['id']} (provider={krow['provider_id']})",
    )
    return {
        "id": krow["id"],
        "provider_id": krow["provider_id"],
        "name": krow["name"],
        "has_api_key": has_key,
        "api_key_masked": key_hint,
        "has_key": has_key,
        "key_hint": key_hint,
        "models": _parse_models_list(krow["models_json"]),
        "enabled": bool(krow["enabled"]),
        "sort_order": int(krow["sort_order"] or 0),
        "created_at": krow["created_at"],
        "updated_at": krow["updated_at"],
    }


def _serialize_provider(
    row: Any,
    secret_mgr: SecretManager,
    key_rows: list[Any] | None = None,
) -> dict[str, Any]:
    serialized_groups = [_serialize_key_group(kr, secret_mgr) for kr in (key_rows or [])]

    if key_rows:
        aggregated_models: list[str] = []
        seen_models: set[str] = set()
        primary_group: dict[str, Any] | None = None
        for grp in serialized_groups:
            if not grp["enabled"]:
                continue
            if primary_group is None and grp["has_api_key"]:
                primary_group = grp
            for m in grp["models"]:
                if m not in seen_models:
                    seen_models.add(m)
                    aggregated_models.append(m)
        if primary_group is not None:
            has_key = True
            key_hint = primary_group["api_key_masked"]
        else:
            has_key = False
            key_hint = None
    else:
        has_key, key_hint = _mask_encrypted_key(
            row["api_key_enc"],
            secret_mgr,
            f"provider {row['id']}",
        )
        aggregated_models = _parse_models_list(row["models_json"])

    raw_protocol = str(row["protocol"] or "").strip()
    effective_decision_protocol: str | None = None
    if raw_protocol in DECISION_PROTOCOLS:
        effective_decision_protocol = raw_protocol
    elif raw_protocol in CHAT_PROTOCOLS:
        for model_name in aggregated_models:
            inferred = infer_decision_protocol_for_model(raw_protocol, model_name)
            if inferred is not None:
                effective_decision_protocol = inferred
                break

    return {
        "id": row["id"],
        "name": row["name"],
        "protocol": row["protocol"],
        "effective_decision_protocol": effective_decision_protocol,
        "base_url": row["base_url"],
        "has_key": has_key,
        "key_hint": key_hint,
        "has_api_key": has_key,
        "api_key_masked": key_hint,
        "is_aether_tunnel": bool(row["is_aether_tunnel"]),
        "extra_headers": _parse_json_or(row["extra_headers_json"], {}),
        "models": aggregated_models,
        "key_groups": serialized_groups,
        "enabled": bool(row["enabled"]),
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def _reset_decision_circuit_safe(
    container: AppContainer,
    *,
    provider_id: str | None = None,
) -> None:
    dc = getattr(container, "decision_client", None)
    reset_fn = getattr(dc, "reset_circuit", None) if dc is not None else None
    if callable(reset_fn):
        reset_fn(provider_id=provider_id)


async def _fetch_provider_key_rows_conn(conn: Any, provider_id: str) -> list[Any]:
    async with conn.execute(
        """
        SELECT * FROM provider_keys
        WHERE provider_id = ?
        ORDER BY sort_order ASC, created_at ASC, id ASC
        """,
        (provider_id,),
    ) as cur:
        return list(await cur.fetchall())


async def _fetch_provider_key_rows(container: AppContainer, provider_id: str) -> list[Any]:
    return await container.db.fetchall(
        """
        SELECT * FROM provider_keys
        WHERE provider_id = ?
        ORDER BY sort_order ASC, created_at ASC, id ASC
        """,
        (provider_id,),
    )


async def _fetch_serialized_provider_conn(
    conn: Any,
    secret_mgr: SecretManager,
    provider_id: str,
) -> dict[str, Any]:
    async with conn.execute("SELECT * FROM providers WHERE id = ?", (provider_id,)) as cur:
        row = await cur.fetchone()
    if row is None:
        raise AppError("ERR_PROVIDER_NOT_FOUND", f"供应商 '{provider_id}' 不存在", status_code=404)
    key_rows = await _fetch_provider_key_rows_conn(conn, provider_id)
    return _serialize_provider(row, secret_mgr, key_rows)


async def _fetch_serialized_provider(container: AppContainer, provider_id: str) -> dict[str, Any]:
    row = await container.db.fetchone("SELECT * FROM providers WHERE id = ?", (provider_id,))
    if row is None:
        raise AppError("ERR_PROVIDER_NOT_FOUND", f"供应商 '{provider_id}' 不存在", status_code=404)
    key_rows = await _fetch_provider_key_rows(container, provider_id)
    return _serialize_provider(row, container.secrets, key_rows)


async def _sync_provider_summary_conn(conn: Any, provider_id: str, now: str) -> None:
    """Synchronize legacy providers.api_key_enc & models_json from enabled provider_keys."""
    async with conn.execute(
        """
        SELECT api_key_enc, models_json, enabled
        FROM provider_keys
        WHERE provider_id = ?
        ORDER BY sort_order ASC, created_at ASC, id ASC
        """,
        (provider_id,),
    ) as cur:
        key_rows = await cur.fetchall()

    primary_api_key_enc: str | None = None
    aggregated_models: list[str] = []
    seen_models: set[str] = set()

    for krow in key_rows:
        if not krow["enabled"]:
            continue
        if primary_api_key_enc is None and krow["api_key_enc"]:
            primary_api_key_enc = krow["api_key_enc"]
        for m in _parse_models_list(krow["models_json"]):
            if m not in seen_models:
                seen_models.add(m)
                aggregated_models.append(m)

    await conn.execute(
        """
        UPDATE providers
        SET api_key_enc = ?, models_json = ?, updated_at = ?
        WHERE id = ?
        """,
        (
            primary_api_key_enc,
            json.dumps(aggregated_models, ensure_ascii=False),
            now,
            provider_id,
        ),
    )


async def _allocate_default_key_id(conn: Any, provider_id: str) -> str:
    candidate = f"pkey_{provider_id}"
    async with conn.execute("SELECT 1 FROM provider_keys WHERE id = ? LIMIT 1", (candidate,)) as cur:
        if await cur.fetchone() is None:
            return candidate
    return f"pkey_{py_secrets.token_urlsafe(8)}"


class ProviderKeyGroupCreate(BaseModel):
    id: str | None = None
    name: str = Field(..., min_length=1, max_length=120)
    api_key: str | None = None
    models: list[str] = Field(default_factory=list)
    sort_order: int | None = None
    enabled: bool = True


class ProviderKeyGroupUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=120)
    api_key: str | None = None
    clear_api_key: bool = False
    models: list[str] | None = None
    sort_order: int | None = None
    enabled: bool | None = None


class ProviderCreate(BaseModel):
    id: str | None = None
    name: str = Field(..., min_length=1, max_length=120)
    protocol: ProviderProtocol
    base_url: str = Field(..., min_length=1, max_length=1000)
    api_key: str | None = None
    is_aether_tunnel: bool = False
    extra_headers: dict[str, str] = Field(default_factory=dict)
    models: list[str] = Field(default_factory=list)
    key_groups: list[ProviderKeyGroupCreate] | None = None
    enabled: bool = True

    @field_validator("base_url")
    @classmethod
    def _validate_base_url(cls, v: str) -> str:
        s = v.strip()
        if not (s.startswith("http://") or s.startswith("https://")):
            raise ValueError("base_url must start with http:// or https://")
        return s.rstrip("/")


class ProviderUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=120)
    protocol: ProviderProtocol | None = None
    base_url: str | None = Field(default=None, min_length=1, max_length=1000)
    api_key: str | None = None
    clear_api_key: bool = False
    is_aether_tunnel: bool | None = None
    extra_headers: dict[str, str] | None = None
    models: list[str] | None = None
    enabled: bool | None = None

    @field_validator("base_url")
    @classmethod
    def _validate_base_url(cls, v: str | None) -> str | None:
        if v is None:
            return None
        s = v.strip()
        if not (s.startswith("http://") or s.startswith("https://")):
            raise ValueError("base_url must start with http:// or https://")
        return s.rstrip("/")


class ModelRouteItemUpdate(BaseModel):
    purpose: str
    provider_id: str | None = None
    provider_key_id: str | None = None
    model_id: str | None = None
    fallback_provider_id: str | None = None
    fallback_provider_key_id: str | None = None
    fallback_model_id: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)


class ModelRoutesBatchUpdate(BaseModel):
    routes: list[ModelRouteItemUpdate] = Field(..., min_length=1)


class ModelRouteTestRequest(BaseModel):
    provider_id: str | None = None
    provider_key_id: str | None = None
    model_id: str | None = None


class ProviderTestModelRequest(BaseModel):
    model_id: str
    key_id: str | None = None
    test_mode: Literal["auto", "chat", "embedding", "rerank", "decision"] = "auto"


# Uniform result shape of `POST /api/providers/{provider_id}/test-model` across all modes.
_MODEL_TEST_RESULT_DEFAULTS: dict[str, Any] = {
    "ok": False,
    "mode": None,
    "provider_id": None,
    "key_id": None,
    "model_id": None,
    "endpoint_url": None,
    "latency_ms": 0,
    "status_code": None,
    "dimensions": None,
    "top_score": None,
    "scored_count": None,
    "reply_preview": None,
    "message": None,
    "error": None,
}

# protocol -> {test_mode -> effective mode}; a missing test_mode means the protocol cannot serve it.
_TEST_MODE_DISPATCH: dict[str, dict[str, str]] = {
    "openai_embeddings": {"auto": "embedding", "embedding": "embedding"},
    "openai_rerank": {"auto": "rerank", "rerank": "rerank"},
    "openai_chat": {
        "auto": "chat",
        "chat": "chat",
        "embedding": "embedding",
        "rerank": "rerank",
        "decision": "decision",
    },
    "openai_responses": {
        "auto": "chat",
        "chat": "chat",
        "embedding": "embedding",
        "rerank": "rerank",
        "decision": "decision",
    },
    "gemini_native": {
        "auto": "chat",
        "chat": "chat",
        "embedding": "embedding",
        "decision": "decision",
    },
    "decision_systemone": {"auto": "decision", "decision": "decision"},
    "decision_gemini": {"auto": "decision", "decision": "decision"},
}


def _allowed_protocols_for_purpose(purpose: str) -> frozenset[str]:
    if purpose == "embedding":
        return EMBEDDING_PROTOCOLS
    if purpose == "rerank":
        return RERANK_PROTOCOLS
    if purpose in DECISION_PURPOSES:
        return DECISION_PROTOCOLS
    return CHAT_PROTOCOLS


def _validate_route_protocols(
    normalized_items: list[dict[str, Any]],
    protocol_by_pid: dict[str, str],
    name_by_pid: dict[str, str],
) -> None:
    """Reject routes whose primary/fallback provider protocol (or decision model ID) cannot serve the route purpose."""
    for entry in normalized_items:
        purpose = entry["purpose"]
        allowed = _allowed_protocols_for_purpose(purpose)
        for pid_field, mid_field in (
            ("provider_id", "model_id"),
            ("fallback_provider_id", "fallback_model_id"),
        ):
            pid = entry[pid_field]
            if pid is None:
                continue
            protocol = protocol_by_pid.get(pid)
            model_id = _normalize_optional_str(entry.get(mid_field))

            if purpose in DECISION_PURPOSES:
                effective_protocol = infer_decision_protocol_for_model(protocol or "", model_id)
                if effective_protocol is not None:
                    continue
                prov_name = name_by_pid.get(pid)
                prov_label = f"「{prov_name}」({pid})" if prov_name else f"'{pid}'"
                logger.info(
                    "Rejected decision route protocol/model mismatch: purpose=%s field=%s provider_id=%s protocol=%s model_id=%r",
                    purpose,
                    pid_field,
                    pid,
                    protocol,
                    model_id,
                )
                if protocol in CHAT_PROTOCOLS:
                    if protocol == "gemini_native":
                        err_msg = (
                            f"供应商 {prov_label}（协议 '{protocol}'）的模型 '{model_id or ''}' "
                            f"不能用于决策路由 '{purpose}'：gemini_native 仅支持可识别的 Gemini 决策模型"
                            "（如 gemini-decision-*），普通对话模型或 Jev 模型不可用于读空气"
                        )
                    else:
                        err_msg = (
                            f"供应商 {prov_label}（协议 '{protocol}'）的模型 '{model_id or ''}' "
                            f"不是可识别的决策模型，不能用于决策路由 '{purpose}'："
                            "请改用决策模型名（如 gemini-decision-* / jev-* / Decider-*）或新建专用决策协议供应商"
                        )
                else:
                    err_msg = f"供应商 {prov_label} 的协议 '{protocol}' 不能用于模型路由 '{purpose}'"
                raise AppError(
                    "ERR_PROTOCOL_PURPOSE_MISMATCH",
                    err_msg,
                    status_code=400,
                    detail={
                        "purpose": purpose,
                        pid_field: pid,
                        mid_field: model_id,
                        "protocol": protocol,
                        "allowed_protocols": sorted(DECISION_PROTOCOLS),
                        "compatible_protocols": sorted(DECISION_PROTOCOLS | CHAT_PROTOCOLS),
                    },
                )

            if protocol not in allowed:
                prov_name = name_by_pid.get(pid)
                prov_label = f"「{prov_name}」({pid})" if prov_name else f"'{pid}'"
                logger.info(
                    "Rejected route protocol mismatch: purpose=%s field=%s provider_id=%s protocol=%s allowed=%s",
                    purpose,
                    pid_field,
                    pid,
                    protocol,
                    sorted(allowed),
                )
                raise AppError(
                    "ERR_PROTOCOL_PURPOSE_MISMATCH",
                    f"供应商 {prov_label} 的协议 '{protocol}' 不能用于模型路由 '{purpose}'",
                    status_code=400,
                    detail={
                        "purpose": purpose,
                        pid_field: pid,
                        "protocol": protocol,
                        "allowed_protocols": sorted(allowed),
                    },
                )


def _validate_and_normalize_route_params(
    purpose: str,
    raw_params: dict[str, Any] | None,
) -> dict[str, Any]:
    params = dict(raw_params or {})
    if "first_token_timeout_s" in params and params["first_token_timeout_s"] is not None:
        raw_ft = params["first_token_timeout_s"]
        invalid = False
        parsed_ft = 0.0
        if isinstance(raw_ft, bool):
            invalid = True
        else:
            try:
                parsed_ft = float(raw_ft)
            except (TypeError, ValueError):
                invalid = True
            else:
                if not math.isfinite(parsed_ft):
                    invalid = True
                elif parsed_ft < 0 or (0 < parsed_ft < 5) or parsed_ft > 300:
                    invalid = True
        if invalid:
            safe_val = str(raw_ft) if (isinstance(raw_ft, float) and not math.isfinite(raw_ft)) else raw_ft
            raise AppError(
                "ERR_VALIDATION",
                "首字生成超时需为 0（关闭）或 5~300 秒之间的数字",
                status_code=400,
                detail={"purpose": purpose, "field": "first_token_timeout_s", "value": safe_val},
            )
        if parsed_ft == 0:
            params["first_token_timeout_s"] = 0
        elif parsed_ft.is_integer():
            params["first_token_timeout_s"] = int(parsed_ft)
        else:
            params["first_token_timeout_s"] = parsed_ft

    if purpose in DECISION_PURPOSES and "timeout_s" in params and params["timeout_s"] is not None:
        raw_ts = params["timeout_s"]
        invalid_ts = False
        parsed_ts = 0.0
        if isinstance(raw_ts, bool):
            invalid_ts = True
        else:
            try:
                parsed_ts = float(raw_ts)
            except (TypeError, ValueError):
                invalid_ts = True
            else:
                if (
                    not math.isfinite(parsed_ts)
                    or parsed_ts < DECISION_ROUTE_MIN_TIMEOUT_S
                    or parsed_ts > DECISION_ROUTE_MAX_TIMEOUT_S
                ):
                    invalid_ts = True
        if invalid_ts:
            safe_val = str(raw_ts) if (isinstance(raw_ts, float) and not math.isfinite(raw_ts)) else raw_ts
            raise AppError(
                "ERR_VALIDATION",
                "决策模型超时需为 1~30 秒之间的数字",
                status_code=400,
                detail={"purpose": purpose, "field": "timeout_s", "value": safe_val},
            )
        if parsed_ts.is_integer():
            params["timeout_s"] = int(parsed_ts)
        else:
            params["timeout_s"] = parsed_ts

    return params


def _validate_and_normalize_route_items(
    items: list[ModelRouteItemUpdate],
) -> list[dict[str, Any]]:
    valid_purpose_set = set(MODEL_ROUTE_PURPOSES)
    normalized: list[dict[str, Any]] = []
    for item in items:
        if item.purpose not in valid_purpose_set:
            raise AppError(
                "ERR_INVALID_ROUTE_PURPOSE",
                f"非法的模型路由用途: '{item.purpose}'",
                status_code=400,
                detail={"purpose": item.purpose, "allowed": list(MODEL_ROUTE_PURPOSES)},
            )

        pid = _normalize_optional_str(item.provider_id)
        pkid = _normalize_optional_str(item.provider_key_id)
        mid = _normalize_optional_str(item.model_id)
        if pkid is not None and pid is None:
            raise AppError(
                "ERR_INVALID_PROVIDER_KEY",
                f"模型路由 '{item.purpose}' 指定了 provider_key_id，但未指定对应的 provider_id",
                status_code=400,
                detail={"purpose": item.purpose, "provider_key_id": pkid},
            )

        has_fallback_fields = bool(item.model_fields_set & _FALLBACK_REQUEST_FIELDS)
        fb_pid = _normalize_optional_str(item.fallback_provider_id) if has_fallback_fields else None
        fb_pkid = _normalize_optional_str(item.fallback_provider_key_id) if has_fallback_fields else None
        fb_mid = _normalize_optional_str(item.fallback_model_id) if has_fallback_fields else None

        if has_fallback_fields:
            if item.purpose in NON_FALLBACK_PURPOSES and (
                fb_pid is not None or fb_mid is not None or fb_pkid is not None
            ):
                raise AppError(
                    "ERR_FALLBACK_NOT_SUPPORTED",
                    "向量化与重排路由不支持配置文本回退模型",
                    status_code=400,
                    detail={"purpose": item.purpose},
                )
            if fb_pkid is not None and fb_pid is None:
                raise AppError(
                    "ERR_INVALID_PROVIDER_KEY",
                    f"模型路由 '{item.purpose}' 指定了 fallback_provider_key_id，但未指定对应的 fallback_provider_id",
                    status_code=400,
                    detail={"purpose": item.purpose, "fallback_provider_key_id": fb_pkid},
                )
            if (fb_pid is None) != (fb_mid is None):
                raise AppError(
                    "ERR_INVALID_FALLBACK_ROUTE",
                    f"模型路由 '{item.purpose}' 配置回退模型时必须同时指定 fallback_provider_id 与 fallback_model_id",
                    status_code=400,
                    detail={
                        "purpose": item.purpose,
                        "fallback_provider_id": fb_pid,
                        "fallback_model_id": fb_mid,
                    },
                )

        normalized_params = _validate_and_normalize_route_params(item.purpose, item.params)

        normalized.append(
            {
                "purpose": item.purpose,
                "provider_id": pid,
                "provider_key_id": pkid,
                "model_id": mid,
                "update_fallback": has_fallback_fields,
                "fallback_provider_id": fb_pid,
                "fallback_provider_key_id": fb_pkid,
                "fallback_model_id": fb_mid,
                "params": normalized_params,
            }
        )
    return normalized


_ORDERED_ROUTES_SQL = """
        SELECT mr.purpose, mr.provider_id, mr.provider_key_id,
               p.protocol AS provider_protocol,
               p.enabled AS provider_enabled,
               pk.name AS provider_key_name,
               mr.model_id,
               mr.fallback_provider_id, mr.fallback_provider_key_id,
               fp.name AS fallback_provider_name,
               fpk.name AS fallback_provider_key_label,
               mr.fallback_model_id,
               mr.params_json, mr.updated_at
        FROM model_routes mr
        LEFT JOIN providers p
          ON p.id = mr.provider_id
        LEFT JOIN provider_keys pk
          ON pk.id = mr.provider_key_id AND pk.provider_id = mr.provider_id
        LEFT JOIN providers fp
          ON fp.id = mr.fallback_provider_id
        LEFT JOIN provider_keys fpk
          ON fpk.id = mr.fallback_provider_key_id AND fpk.provider_id = mr.fallback_provider_id
        """


def _format_ordered_routes(rows: list[Any]) -> list[dict[str, Any]]:
    by_purpose = {r["purpose"]: r for r in rows}

    # Pre-compute directly active decision protocol per decision purpose so inheritance metadata matches runtime.
    active_decision_proto: dict[str, str] = {}
    direct_decision_proto: dict[str, str | None] = {}
    for dec_purpose in DECISION_PURPOSES:
        drow = by_purpose.get(dec_purpose)
        if drow is None or not drow["provider_id"] or not drow["model_id"]:
            direct_decision_proto[dec_purpose] = None
            continue
        inferred = infer_decision_protocol_for_model(
            str(drow["provider_protocol"] or ""),
            str(drow["model_id"] or ""),
        )
        direct_decision_proto[dec_purpose] = inferred
        if inferred is not None and bool(drow["provider_enabled"]):
            active_decision_proto[dec_purpose] = inferred

    ordered: list[dict[str, Any]] = []
    for purpose in MODEL_ROUTE_PURPOSES:
        meta = MODEL_ROUTE_PURPOSE_META.get(purpose, {})
        row = by_purpose.get(purpose)

        effective_decision_protocol: str | None = None
        inherited = False
        resolved_from_purpose: str | None = None
        if purpose in DECISION_PURPOSES:
            if purpose in active_decision_proto:
                effective_decision_protocol = active_decision_proto[purpose]
                resolved_from_purpose = purpose
            elif purpose != "decision_default" and "decision_default" in active_decision_proto:
                effective_decision_protocol = active_decision_proto["decision_default"]
                inherited = True
                resolved_from_purpose = "decision_default"
            elif purpose == "decision_default":
                for legacy_purpose in ("air_judge_a", "air_judge_b"):
                    if legacy_purpose in active_decision_proto:
                        effective_decision_protocol = active_decision_proto[legacy_purpose]
                        inherited = True
                        resolved_from_purpose = legacy_purpose
                        break
                else:
                    effective_decision_protocol = direct_decision_proto.get(purpose)
            else:
                effective_decision_protocol = direct_decision_proto.get(purpose)

        if row is not None:
            ordered.append(
                {
                    "purpose": row["purpose"],
                    "label": meta.get("label", purpose),
                    "description": meta.get("description", ""),
                    "provider_id": row["provider_id"],
                    "provider_key_id": row["provider_key_id"],
                    "provider_key_name": row["provider_key_name"],
                    "model_id": row["model_id"],
                    "fallback_provider_id": row["fallback_provider_id"],
                    "fallback_provider_key_id": row["fallback_provider_key_id"],
                    "fallback_model_id": row["fallback_model_id"],
                    "fallback_provider_name": row["fallback_provider_name"],
                    "fallback_provider_key_label": row["fallback_provider_key_label"],
                    "fallback_provider_key_name": row["fallback_provider_key_label"],
                    "effective_decision_protocol": effective_decision_protocol,
                    "inherited": inherited,
                    "resolved_from_purpose": resolved_from_purpose,
                    "params": _parse_json_or(row["params_json"], {}),
                    "updated_at": row["updated_at"],
                }
            )
        else:
            ordered.append(
                {
                    "purpose": purpose,
                    "label": meta.get("label", purpose),
                    "description": meta.get("description", ""),
                    "provider_id": None,
                    "provider_key_id": None,
                    "provider_key_name": None,
                    "model_id": None,
                    "fallback_provider_id": None,
                    "fallback_provider_key_id": None,
                    "fallback_model_id": None,
                    "fallback_provider_name": None,
                    "fallback_provider_key_label": None,
                    "fallback_provider_key_name": None,
                    "effective_decision_protocol": effective_decision_protocol,
                    "inherited": inherited,
                    "resolved_from_purpose": resolved_from_purpose,
                    "params": {},
                    "updated_at": None,
                }
            )
    return ordered


async def _fetch_ordered_routes_conn(conn: Any) -> list[dict[str, Any]]:
    async with conn.execute(_ORDERED_ROUTES_SQL) as cur:
        rows = list(await cur.fetchall())
    return _format_ordered_routes(rows)


async def _fetch_ordered_routes(container: AppContainer) -> list[dict[str, Any]]:
    rows = await container.db.fetchall(_ORDERED_ROUTES_SQL)
    return _format_ordered_routes(rows)


@router.get("/providers")
async def list_providers(container: AppContainer = Depends(get_container)) -> dict[str, Any]:
    rows = await container.db.fetchall("SELECT * FROM providers ORDER BY created_at ASC, id ASC")
    key_rows = await container.db.fetchall(
        "SELECT * FROM provider_keys ORDER BY sort_order ASC, created_at ASC, id ASC"
    )
    keys_by_provider: dict[str, list[Any]] = {}
    for kr in key_rows:
        keys_by_provider.setdefault(str(kr["provider_id"]), []).append(kr)

    return {
        "providers": [
            _serialize_provider(r, container.secrets, keys_by_provider.get(str(r["id"]), []))
            for r in rows
        ],
    }


@router.get("/providers/{provider_id}")
async def get_provider(
    provider_id: str,
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    return await _fetch_serialized_provider(container, provider_id)


@router.post("/providers", status_code=201)
async def create_provider(
    payload: ProviderCreate,
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    if payload.protocol not in VALID_PROTOCOLS:
        raise AppError("ERR_INVALID_PROTOCOL", f"不支持的协议: {payload.protocol}", status_code=400)

    clean_name = payload.name.strip()
    if not clean_name:
        raise AppError("ERR_INVALID_PAYLOAD", "供应商名称不能为空", status_code=400)

    provider_id = _normalize_optional_str(payload.id) or f"prov_{py_secrets.token_urlsafe(8)}"
    existing = await container.db.fetchone("SELECT id FROM providers WHERE id = ?", (provider_id,))
    if existing is not None:
        raise AppError("ERR_PROVIDER_EXISTS", f"供应商 ID '{provider_id}' 已存在", status_code=409)

    prepared_groups: list[tuple[str | None, str, str | None, list[str], int, int]] = []
    if payload.key_groups:
        seen_explicit_ids: set[str] = set()
        for idx, grp in enumerate(payload.key_groups):
            grp_name = grp.name.strip()
            if not grp_name:
                raise AppError("ERR_INVALID_PAYLOAD", "Key 分组名称不能为空", status_code=400)
            explicit_id = _normalize_optional_str(grp.id)
            if explicit_id is not None:
                if explicit_id in seen_explicit_ids:
                    raise AppError(
                        "ERR_INVALID_PAYLOAD",
                        f"请求中包含重复的 Key 分组 ID '{explicit_id}'",
                        status_code=400,
                    )
                seen_explicit_ids.add(explicit_id)
            grp_key_raw = _normalize_optional_str(grp.api_key)
            grp_key_enc = container.secrets.encrypt(grp_key_raw) if grp_key_raw else None
            grp_models = _normalize_models_list(grp.models)
            grp_order = grp.sort_order if grp.sort_order is not None else idx
            grp_enabled = 1 if grp.enabled else 0
            prepared_groups.append((explicit_id, grp_name, grp_key_enc, grp_models, grp_order, grp_enabled))

        if seen_explicit_ids:
            placeholders = ",".join("?" for _ in seen_explicit_ids)
            dup_rows = await container.db.fetchall(
                f"SELECT id FROM provider_keys WHERE id IN ({placeholders})",
                tuple(seen_explicit_ids),
            )
            if dup_rows:
                dup_id = str(dup_rows[0]["id"])
                raise AppError(
                    "ERR_PROVIDER_KEY_EXISTS",
                    f"Key 分组 ID '{dup_id}' 已存在",
                    status_code=409,
                )

    raw_top_key = _normalize_optional_str(payload.api_key)
    api_key_enc = container.secrets.encrypt(raw_top_key) if raw_top_key else None
    normalized_models = _normalize_models_list(payload.models)

    now = utc_now_iso()
    async with container.db.write_transaction() as conn:
        await conn.execute(
            """
            INSERT INTO providers
              (id, name, protocol, base_url, api_key_enc, is_aether_tunnel,
               extra_headers_json, models_json, enabled, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                provider_id,
                clean_name,
                payload.protocol,
                payload.base_url,
                api_key_enc,
                1 if payload.is_aether_tunnel else 0,
                json.dumps(payload.extra_headers, ensure_ascii=False),
                json.dumps(normalized_models, ensure_ascii=False),
                1 if payload.enabled else 0,
                now,
                now,
            ),
        )

        if prepared_groups:
            for explicit_id, grp_name, grp_key_enc, grp_models, grp_order, grp_enabled in prepared_groups:
                key_id = explicit_id or f"pkey_{py_secrets.token_urlsafe(8)}"
                await conn.execute(
                    """
                    INSERT INTO provider_keys
                      (id, provider_id, name, api_key_enc, models_json, sort_order, enabled, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        key_id,
                        provider_id,
                        grp_name,
                        grp_key_enc,
                        json.dumps(grp_models, ensure_ascii=False),
                        grp_order,
                        grp_enabled,
                        now,
                        now,
                    ),
                )
        else:
            default_key_id = await _allocate_default_key_id(conn, provider_id)
            await conn.execute(
                """
                INSERT INTO provider_keys
                  (id, provider_id, name, api_key_enc, models_json, sort_order, enabled, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, 0, 1, ?, ?)
                """,
                (
                    default_key_id,
                    provider_id,
                    "默认分组",
                    api_key_enc,
                    json.dumps(normalized_models, ensure_ascii=False),
                    now,
                    now,
                ),
            )

        await _sync_provider_summary_conn(conn, provider_id, now)

    _reset_decision_circuit_safe(container, provider_id=provider_id)
    return await _fetch_serialized_provider(container, provider_id)


@router.put("/providers/{provider_id}")
async def update_provider(
    provider_id: str,
    payload: ProviderUpdate,
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    raw_api_key = _normalize_optional_str(payload.api_key)
    if payload.clear_api_key and raw_api_key:
        raise AppError(
            "ERR_INVALID_PAYLOAD",
            "不能同时传入 api_key 与 clear_api_key=true",
            status_code=400,
        )

    clean_name: str | None = None
    if payload.name is not None:
        clean_name = payload.name.strip()
        if not clean_name:
            raise AppError("ERR_INVALID_PAYLOAD", "供应商名称不能为空", status_code=400)

    if payload.protocol is not None and payload.protocol not in VALID_PROTOCOLS:
        raise AppError("ERR_INVALID_PROTOCOL", f"不支持的协议: {payload.protocol}", status_code=400)

    encrypted_api_key = container.secrets.encrypt(raw_api_key) if raw_api_key else None
    headers_json_override = (
        json.dumps(payload.extra_headers, ensure_ascii=False)
        if payload.extra_headers is not None
        else None
    )
    normalized_models = _normalize_models_list(payload.models) if payload.models is not None else None
    models_json_override = (
        json.dumps(normalized_models, ensure_ascii=False)
        if normalized_models is not None
        else None
    )
    models_changed = normalized_models is not None
    key_changed = bool(payload.clear_api_key or raw_api_key)

    async with container.db.write_transaction() as conn:
        async with conn.execute("SELECT * FROM providers WHERE id = ?", (provider_id,)) as cur:
            existing = await cur.fetchone()
        if existing is None:
            raise AppError("ERR_PROVIDER_NOT_FOUND", f"供应商 '{provider_id}' 不存在", status_code=404)

        new_name = clean_name if clean_name is not None else existing["name"]
        new_protocol = payload.protocol if payload.protocol is not None else existing["protocol"]
        if new_protocol not in VALID_PROTOCOLS:
            raise AppError("ERR_INVALID_PROTOCOL", f"不支持的协议: {new_protocol}", status_code=400)

        if new_protocol != existing["protocol"]:
            # Keep saved routes consistent atomically inside the write transaction:
            # a protocol switch must not strand routes that reference this provider.
            async with conn.execute(
                """
                SELECT purpose, provider_id, model_id, fallback_provider_id, fallback_model_id
                FROM model_routes
                WHERE provider_id = ? OR fallback_provider_id = ?
                """,
                (provider_id, provider_id),
            ) as cur:
                route_rows = await cur.fetchall()
            _validate_route_protocols(
                [
                    {
                        "purpose": r["purpose"],
                        "provider_id": provider_id if r["provider_id"] == provider_id else None,
                        "model_id": r["model_id"] if r["provider_id"] == provider_id else None,
                        "fallback_provider_id": provider_id if r["fallback_provider_id"] == provider_id else None,
                        "fallback_model_id": r["fallback_model_id"] if r["fallback_provider_id"] == provider_id else None,
                    }
                    for r in route_rows
                ],
                {provider_id: new_protocol},
                {provider_id: new_name},
            )

        new_base_url = payload.base_url if payload.base_url is not None else existing["base_url"]
        new_is_aether = (
            (1 if payload.is_aether_tunnel else 0)
            if payload.is_aether_tunnel is not None
            else existing["is_aether_tunnel"]
        )
        new_headers_json = (
            headers_json_override if headers_json_override is not None else existing["extra_headers_json"]
        )
        new_models_json = (
            models_json_override if models_json_override is not None else existing["models_json"]
        )
        new_enabled = (1 if payload.enabled else 0) if payload.enabled is not None else existing["enabled"]

        new_api_key_enc = existing["api_key_enc"]
        if payload.clear_api_key:
            new_api_key_enc = None
        elif raw_api_key:
            new_api_key_enc = encrypted_api_key

        now = utc_now_iso()
        await conn.execute(
            """
            UPDATE providers
            SET name = ?, protocol = ?, base_url = ?, api_key_enc = ?,
                is_aether_tunnel = ?, extra_headers_json = ?, models_json = ?,
                enabled = ?, updated_at = ?
            WHERE id = ?
            """,
            (
                new_name,
                new_protocol,
                new_base_url,
                new_api_key_enc,
                new_is_aether,
                new_headers_json,
                new_models_json,
                new_enabled,
                now,
                provider_id,
            ),
        )

        async with conn.execute(
            """
            SELECT * FROM provider_keys
            WHERE provider_id = ?
            ORDER BY sort_order ASC, created_at ASC, id ASC
            """,
            (provider_id,),
        ) as cur:
            existing_keys = await cur.fetchall()

        if key_changed or models_changed:
            if existing_keys:
                default_key = next((k for k in existing_keys if k["enabled"]), existing_keys[0])
                updated_key_enc = new_api_key_enc if key_changed else default_key["api_key_enc"]
                updated_models_json = new_models_json if models_changed else default_key["models_json"]
                await conn.execute(
                    """
                    UPDATE provider_keys
                    SET api_key_enc = ?, models_json = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (updated_key_enc, updated_models_json, now, default_key["id"]),
                )
            elif raw_api_key or (normalized_models is not None and len(normalized_models) > 0):
                default_key_id = await _allocate_default_key_id(conn, provider_id)
                await conn.execute(
                    """
                    INSERT INTO provider_keys
                      (id, provider_id, name, api_key_enc, models_json, sort_order, enabled, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, 0, 1, ?, ?)
                    """,
                    (
                        default_key_id,
                        provider_id,
                        "默认分组",
                        new_api_key_enc,
                        new_models_json,
                        now,
                        now,
                    ),
                )
                existing_keys = [default_key_id]

        if existing_keys:
            await _sync_provider_summary_conn(conn, provider_id, now)

        serialized = await _fetch_serialized_provider_conn(conn, container.secrets, provider_id)

    _reset_decision_circuit_safe(container, provider_id=provider_id)
    return serialized


@router.delete("/providers/{provider_id}")
async def delete_provider(
    provider_id: str,
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    existing = await container.db.fetchone("SELECT id FROM providers WHERE id = ?", (provider_id,))
    if existing is None:
        raise AppError("ERR_PROVIDER_NOT_FOUND", f"供应商 '{provider_id}' 不存在", status_code=404)

    now = utc_now_iso()
    async with container.db.write_transaction() as conn:
        await conn.execute(
            """
            UPDATE model_routes
            SET fallback_provider_id = NULL,
                fallback_provider_key_id = NULL,
                fallback_model_id = NULL,
                updated_at = ?
            WHERE fallback_provider_id = ?
            """,
            (now, provider_id),
        )
        await conn.execute("DELETE FROM providers WHERE id = ?", (provider_id,))
    _reset_decision_circuit_safe(container, provider_id=provider_id)
    return {"ok": True, "deleted_id": provider_id}


@router.post("/providers/{provider_id}/probe")
async def probe_provider(
    provider_id: str,
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    if container.llm_client is None:
        raise AppError("ERR_LLM_CLIENT_UNAVAILABLE", "LLMClient 未初始化", status_code=503)
    return await container.llm_client.probe_provider(provider_id)


def _get_embedding_client(container: AppContainer) -> Any:
    """Return the runtime EmbeddingClient, or a transient one sharing the same DB/secrets/HTTP stack."""
    emb_client = getattr(container.memory_retriever, "embedding_client", None)
    if emb_client is not None:
        return emb_client
    from app.memory.retriever import EmbeddingClient

    return EmbeddingClient(
        db=container.db,
        settings=container.settings,
        llm_client=container.llm_client,
        secrets=container.secrets,
        wire_inspector=container.wire_inspector,
    )


def _get_decision_client(container: AppContainer) -> tuple[Any, bool]:
    """Return `(decision_client, is_transient)` using the runtime DecisionClient or a transient fallback."""
    if container.decision_client is not None:
        return container.decision_client, False
    from app.llm.decision_client import DecisionClient

    return (
        DecisionClient(
            db=container.db,
            settings=container.settings,
            secrets=container.secrets,
            wire_inspector=container.wire_inspector,
        ),
        True,
    )


def _unify_model_test_result(raw: dict[str, Any], *, mode: str, key_id: str | None) -> dict[str, Any]:
    unified = {key: raw.get(key, default) for key, default in _MODEL_TEST_RESULT_DEFAULTS.items()}
    unified["mode"] = mode
    unified["key_id"] = key_id if key_id is not None else raw.get("key_id")
    if mode in ("embedding", "rerank"):
        unified["reply_preview"] = None
    return unified


@router.post("/providers/{provider_id}/test-model")
async def test_provider_model(
    provider_id: str,
    payload: ProviderTestModelRequest,
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    """Single-model connectivity test dispatched by provider protocol + requested test mode."""
    prov = await container.db.fetchone("SELECT id, protocol FROM providers WHERE id = ?", (provider_id,))
    if prov is None:
        raise AppError("ERR_PROVIDER_NOT_FOUND", f"供应商 '{provider_id}' 不存在", status_code=404)
    model_id = payload.model_id.strip()
    if not model_id:
        raise AppError("ERR_INVALID_PAYLOAD", "模型 ID 不能为空", status_code=400)

    key_id = _normalize_optional_str(payload.key_id)
    if key_id is not None:
        key_row = await container.db.fetchone(
            "SELECT id, name, enabled FROM provider_keys WHERE id = ? AND provider_id = ?",
            (key_id, provider_id),
        )
        if key_row is None:
            raise AppError(
                "ERR_PROVIDER_KEY_NOT_FOUND",
                f"供应商 '{provider_id}' 下不存在 Key 分组 '{key_id}'",
                status_code=404,
                detail={"provider_id": provider_id, "key_id": key_id},
            )
        if not key_row["enabled"]:
            # Disabled groups would be silently replaced by another key during resolution: refuse instead.
            raise AppError(
                "ERR_PROVIDER_KEY_DISABLED",
                f"Key 分组 '{key_row['name']}' 已禁用，请先启用后再测试",
                status_code=400,
                detail={"provider_id": provider_id, "key_id": key_id},
            )

    protocol = str(prov["protocol"])
    mode = _TEST_MODE_DISPATCH.get(protocol, {}).get(payload.test_mode)
    if mode is None:
        logger.info(
            "Rejected provider test-model mode mismatch: provider_id=%s protocol=%s test_mode=%s",
            provider_id,
            protocol,
            payload.test_mode,
        )
        raise AppError(
            "ERR_PROTOCOL_PURPOSE_MISMATCH",
            f"协议 '{protocol}' 不支持 '{payload.test_mode}' 测试",
            status_code=400,
            detail={
                "protocol": protocol,
                "test_mode": payload.test_mode,
                "allowed_test_modes": sorted(_TEST_MODE_DISPATCH.get(protocol, {})),
            },
        )

    if mode == "chat":
        if container.llm_client is None:
            raise AppError("ERR_LLM_CLIENT_UNAVAILABLE", "LLMClient 未初始化", status_code=503)
        return await container.llm_client.test_model(provider_id, model_id, key_id=key_id)

    if mode == "decision":
        inferred_protocol = infer_decision_protocol_for_model(protocol, model_id)
        if inferred_protocol is None:
            logger.info(
                "Rejected provider test-model decision mismatch: provider_id=%s protocol=%s model_id=%s",
                provider_id,
                protocol,
                model_id,
            )
            hint = (
                "该协议仅支持可识别的 Gemini 决策模型（如 gemini-decision-*），或请新建专用决策协议供应商"
                if protocol == "gemini_native"
                else "普通对话模型不支持决策连通性测试；请使用可识别的决策模型名（如 gemini-decision-* / jev-* / Decider-*），或新建专用决策协议供应商"
            )
            raise AppError(
                "ERR_PROTOCOL_PURPOSE_MISMATCH",
                f"协议 '{protocol}' 下的模型 '{model_id}' 不支持决策连通测试：{hint}",
                status_code=400,
                detail={
                    "provider_id": provider_id,
                    "protocol": protocol,
                    "model_id": model_id,
                    "test_mode": payload.test_mode,
                    "allowed_protocols": sorted(DECISION_PROTOCOLS),
                },
            )
        decision_client, is_transient = _get_decision_client(container)
        try:
            raw = await decision_client.test_decision(
                provider_id=provider_id,
                provider_key_id=key_id,
                model_id=model_id,
            )
        finally:
            if is_transient:
                await decision_client.aclose()
        return _unify_model_test_result(raw, mode="decision", key_id=key_id)

    emb_client = _get_embedding_client(container)
    test_fn = emb_client.test_embedding if mode == "embedding" else emb_client.test_rerank
    raw = await test_fn(provider_id=provider_id, provider_key_id=key_id, model_id=model_id)
    return _unify_model_test_result(raw, mode=mode, key_id=key_id)


# ---------------------------------------------------------------------------
# Provider Key Groups CRUD & Probe
# ---------------------------------------------------------------------------


@router.get("/providers/{provider_id}/keys")
async def list_provider_keys(
    provider_id: str,
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    existing = await container.db.fetchone("SELECT id FROM providers WHERE id = ?", (provider_id,))
    if existing is None:
        raise AppError("ERR_PROVIDER_NOT_FOUND", f"供应商 '{provider_id}' 不存在", status_code=404)
    key_rows = await _fetch_provider_key_rows(container, provider_id)
    return {
        "provider_id": provider_id,
        "key_groups": [_serialize_key_group(kr, container.secrets) for kr in key_rows],
    }


@router.post("/providers/{provider_id}/keys", status_code=201)
async def create_provider_key(
    provider_id: str,
    payload: ProviderKeyGroupCreate,
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    prov = await container.db.fetchone("SELECT id FROM providers WHERE id = ?", (provider_id,))
    if prov is None:
        raise AppError("ERR_PROVIDER_NOT_FOUND", f"供应商 '{provider_id}' 不存在", status_code=404)

    clean_name = payload.name.strip()
    if not clean_name:
        raise AppError("ERR_INVALID_PAYLOAD", "Key 分组名称不能为空", status_code=400)

    key_id = _normalize_optional_str(payload.id) or f"pkey_{py_secrets.token_urlsafe(8)}"
    dup = await container.db.fetchone("SELECT id FROM provider_keys WHERE id = ?", (key_id,))
    if dup is not None:
        raise AppError("ERR_PROVIDER_KEY_EXISTS", f"Key 分组 ID '{key_id}' 已存在", status_code=409)

    raw_api_key = _normalize_optional_str(payload.api_key)
    api_key_enc = container.secrets.encrypt(raw_api_key) if raw_api_key else None
    models_json = json.dumps(_normalize_models_list(payload.models), ensure_ascii=False)
    now = utc_now_iso()

    async with container.db.write_transaction() as conn:
        if payload.sort_order is not None:
            sort_order = int(payload.sort_order)
        else:
            async with conn.execute(
                "SELECT COALESCE(MAX(sort_order), -1) + 1 AS next_order FROM provider_keys WHERE provider_id = ?",
                (provider_id,),
            ) as cur:
                order_row = await cur.fetchone()
                sort_order = int(order_row["next_order"] if order_row is not None else 0)

        await conn.execute(
            """
            INSERT INTO provider_keys
              (id, provider_id, name, api_key_enc, models_json, sort_order, enabled, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                key_id,
                provider_id,
                clean_name,
                api_key_enc,
                models_json,
                sort_order,
                1 if payload.enabled else 0,
                now,
                now,
            ),
        )
        await _sync_provider_summary_conn(conn, provider_id, now)

    _reset_decision_circuit_safe(container, provider_id=provider_id)
    krow = await container.db.fetchone("SELECT * FROM provider_keys WHERE id = ?", (key_id,))
    provider_data = await _fetch_serialized_provider(container, provider_id)
    return {
        "key_group": _serialize_key_group(krow, container.secrets),
        "provider": provider_data,
    }


@router.put("/providers/{provider_id}/keys/{key_id}")
async def update_provider_key(
    provider_id: str,
    key_id: str,
    payload: ProviderKeyGroupUpdate,
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    prov = await container.db.fetchone("SELECT id FROM providers WHERE id = ?", (provider_id,))
    if prov is None:
        raise AppError("ERR_PROVIDER_NOT_FOUND", f"供应商 '{provider_id}' 不存在", status_code=404)

    existing = await container.db.fetchone(
        "SELECT * FROM provider_keys WHERE id = ? AND provider_id = ?",
        (key_id, provider_id),
    )
    if existing is None:
        raise AppError(
            "ERR_PROVIDER_KEY_NOT_FOUND",
            f"供应商 '{provider_id}' 下不存在 Key 分组 '{key_id}'",
            status_code=404,
        )

    raw_api_key = _normalize_optional_str(payload.api_key)
    if payload.clear_api_key and raw_api_key:
        raise AppError(
            "ERR_INVALID_PAYLOAD",
            "不能同时传入 api_key 与 clear_api_key=true",
            status_code=400,
        )

    if payload.name is not None:
        new_name = payload.name.strip()
        if not new_name:
            raise AppError("ERR_INVALID_PAYLOAD", "Key 分组名称不能为空", status_code=400)
    else:
        new_name = existing["name"]

    new_api_key_enc = existing["api_key_enc"]
    if payload.clear_api_key:
        new_api_key_enc = None
    elif raw_api_key:
        new_api_key_enc = container.secrets.encrypt(raw_api_key)

    new_models_json = (
        json.dumps(_normalize_models_list(payload.models), ensure_ascii=False)
        if payload.models is not None
        else existing["models_json"]
    )
    new_sort_order = int(payload.sort_order) if payload.sort_order is not None else int(existing["sort_order"] or 0)
    new_enabled = (1 if payload.enabled else 0) if payload.enabled is not None else int(existing["enabled"])
    now = utc_now_iso()

    async with container.db.write_transaction() as conn:
        await conn.execute(
            """
            UPDATE provider_keys
            SET name = ?, api_key_enc = ?, models_json = ?, sort_order = ?, enabled = ?, updated_at = ?
            WHERE id = ? AND provider_id = ?
            """,
            (
                new_name,
                new_api_key_enc,
                new_models_json,
                new_sort_order,
                new_enabled,
                now,
                key_id,
                provider_id,
            ),
        )
        await _sync_provider_summary_conn(conn, provider_id, now)

    _reset_decision_circuit_safe(container, provider_id=provider_id)
    krow = await container.db.fetchone("SELECT * FROM provider_keys WHERE id = ?", (key_id,))
    provider_data = await _fetch_serialized_provider(container, provider_id)
    return {
        "key_group": _serialize_key_group(krow, container.secrets),
        "provider": provider_data,
    }


@router.delete("/providers/{provider_id}/keys/{key_id}")
async def delete_provider_key(
    provider_id: str,
    key_id: str,
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    prov = await container.db.fetchone("SELECT id FROM providers WHERE id = ?", (provider_id,))
    if prov is None:
        raise AppError("ERR_PROVIDER_NOT_FOUND", f"供应商 '{provider_id}' 不存在", status_code=404)

    existing = await container.db.fetchone(
        "SELECT id FROM provider_keys WHERE id = ? AND provider_id = ?",
        (key_id, provider_id),
    )
    if existing is None:
        raise AppError(
            "ERR_PROVIDER_KEY_NOT_FOUND",
            f"供应商 '{provider_id}' 下不存在 Key 分组 '{key_id}'",
            status_code=404,
        )

    now = utc_now_iso()
    async with container.db.write_transaction() as conn:
        await conn.execute(
            "UPDATE model_routes SET provider_key_id = NULL, updated_at = ? WHERE provider_key_id = ?",
            (now, key_id),
        )
        await conn.execute(
            "UPDATE model_routes SET fallback_provider_key_id = NULL, updated_at = ? WHERE fallback_provider_key_id = ?",
            (now, key_id),
        )
        await conn.execute(
            "DELETE FROM provider_keys WHERE id = ? AND provider_id = ?",
            (key_id, provider_id),
        )
        await _sync_provider_summary_conn(conn, provider_id, now)

    _reset_decision_circuit_safe(container, provider_id=provider_id)
    provider_data = await _fetch_serialized_provider(container, provider_id)
    return {
        "ok": True,
        "deleted_id": key_id,
        "provider_id": provider_id,
        "provider": provider_data,
    }


@router.post("/providers/{provider_id}/keys/{key_id}/probe")
async def probe_provider_key(
    provider_id: str,
    key_id: str,
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    if container.llm_client is None:
        raise AppError("ERR_LLM_CLIENT_UNAVAILABLE", "LLMClient 未初始化", status_code=503)
    return await container.llm_client.probe_provider(provider_id, key_id=key_id)


# ---------------------------------------------------------------------------
# Model Routes
# ---------------------------------------------------------------------------


@router.get("/model-routes")
async def list_model_routes(
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    return {"routes": await _fetch_ordered_routes(container)}


@router.put("/model-routes")
async def update_model_routes(
    payload: ModelRoutesBatchUpdate | ModelRouteItemUpdate,
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    items = payload.routes if isinstance(payload, ModelRoutesBatchUpdate) else [payload]
    normalized_items = _validate_and_normalize_route_items(items)

    referenced_pids = {
        pid
        for entry in normalized_items
        for pid in (entry["provider_id"], entry["fallback_provider_id"])
        if pid is not None
    }
    referenced_kids = {
        pkid
        for entry in normalized_items
        for pkid in (entry["provider_key_id"], entry["fallback_provider_key_id"])
        if pkid is not None
    }

    async with container.db.write_transaction() as conn:
        # Validate all referenced providers (both primary & fallback) exist & match protocol inside the write transaction.
        if referenced_pids:
            placeholders = ",".join("?" for _ in referenced_pids)
            async with conn.execute(
                f"SELECT id, name, protocol FROM providers WHERE id IN ({placeholders})",
                tuple(referenced_pids),
            ) as cur:
                rows = await cur.fetchall()
            protocol_by_pid = {str(r["id"]): str(r["protocol"]) for r in rows}
            name_by_pid = {str(r["id"]): str(r["name"]) for r in rows}
            missing = sorted(referenced_pids - set(protocol_by_pid))
            if missing:
                raise AppError(
                    "ERR_PROVIDER_NOT_FOUND",
                    f"模型路由引用的供应商不存在: {', '.join(missing)}",
                    status_code=400,
                    detail={"missing_provider_ids": missing},
                )
            _validate_route_protocols(normalized_items, protocol_by_pid, name_by_pid)

        # Validate all referenced provider_key_ids (primary & fallback) exist and belong to their provider_id.
        if referenced_kids:
            placeholders = ",".join("?" for _ in referenced_kids)
            async with conn.execute(
                f"SELECT id, provider_id FROM provider_keys WHERE id IN ({placeholders})",
                tuple(referenced_kids),
            ) as cur:
                krows = await cur.fetchall()
            key_owner_map = {str(r["id"]): str(r["provider_id"]) for r in krows}
            for entry in normalized_items:
                purpose = entry["purpose"]
                for pid_field, pkid_field in (
                    ("provider_id", "provider_key_id"),
                    ("fallback_provider_id", "fallback_provider_key_id"),
                ):
                    pid = entry[pid_field]
                    pkid = entry[pkid_field]
                    if pkid is None:
                        continue
                    owner_pid = key_owner_map.get(pkid)
                    if owner_pid is None:
                        raise AppError(
                            "ERR_PROVIDER_KEY_NOT_FOUND",
                            f"模型路由 '{purpose}' 引用的 Key 分组不存在: '{pkid}'",
                            status_code=400,
                            detail={"purpose": purpose, pid_field: pid, pkid_field: pkid},
                        )
                    if owner_pid != pid:
                        raise AppError(
                            "ERR_PROVIDER_KEY_MISMATCH",
                            f"Key 分组 '{pkid}' 不属于供应商 '{pid}'",
                            status_code=400,
                            detail={
                                "purpose": purpose,
                                pid_field: pid,
                                pkid_field: pkid,
                                "actual_provider_id": owner_pid,
                            },
                        )

        now = utc_now_iso()
        for entry in normalized_items:
            params_json = json.dumps(entry["params"], ensure_ascii=False)
            if entry["update_fallback"]:
                await conn.execute(
                    """
                    INSERT INTO model_routes (
                      purpose, provider_id, provider_key_id, model_id,
                      fallback_provider_id, fallback_provider_key_id, fallback_model_id,
                      params_json, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(purpose) DO UPDATE SET
                      provider_id = excluded.provider_id,
                      provider_key_id = excluded.provider_key_id,
                      model_id = excluded.model_id,
                      fallback_provider_id = excluded.fallback_provider_id,
                      fallback_provider_key_id = excluded.fallback_provider_key_id,
                      fallback_model_id = excluded.fallback_model_id,
                      params_json = excluded.params_json,
                      updated_at = excluded.updated_at
                    """,
                    (
                        entry["purpose"],
                        entry["provider_id"],
                        entry["provider_key_id"],
                        entry["model_id"],
                        entry["fallback_provider_id"],
                        entry["fallback_provider_key_id"],
                        entry["fallback_model_id"],
                        params_json,
                        now,
                    ),
                )
            else:
                await conn.execute(
                    """
                    INSERT INTO model_routes (purpose, provider_id, provider_key_id, model_id, params_json, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(purpose) DO UPDATE SET
                      provider_id = excluded.provider_id,
                      provider_key_id = excluded.provider_key_id,
                      model_id = excluded.model_id,
                      params_json = excluded.params_json,
                      updated_at = excluded.updated_at
                    """,
                    (
                        entry["purpose"],
                        entry["provider_id"],
                        entry["provider_key_id"],
                        entry["model_id"],
                        params_json,
                        now,
                    ),
                )

        ordered_routes = await _fetch_ordered_routes_conn(conn)

    _reset_decision_circuit_safe(container)
    return {"routes": ordered_routes}


@router.post("/model-routes/apply-utility-default")
async def apply_utility_default(
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    async with container.db.write_transaction() as conn:
        async with conn.execute(
            "SELECT provider_id, provider_key_id, model_id, params_json "
            "FROM model_routes WHERE purpose = 'utility_default'"
        ) as cur:
            default_row = await cur.fetchone()
        if default_row is None or not default_row["provider_id"] or not default_row["model_id"]:
            raise AppError(
                "ERR_UTILITY_DEFAULT_UNCONFIGURED",
                "请先配置默认便宜小模型 (utility_default) 再执行一键套用",
                status_code=400,
            )

        async with conn.execute(
            "SELECT id, protocol FROM providers WHERE id = ?",
            (default_row["provider_id"],),
        ) as cur:
            prov_row = await cur.fetchone()
        if prov_row is None:
            raise AppError(
                "ERR_PROVIDER_NOT_FOUND",
                f"默认便宜小模型引用的供应商不存在: '{default_row['provider_id']}'",
                status_code=400,
                detail={"purpose": "utility_default", "provider_id": str(default_row["provider_id"])},
            )
        if str(prov_row["protocol"]) not in CHAT_PROTOCOLS:
            logger.warning(
                "Rejected apply_utility_default: provider=%s has non-chat protocol=%s",
                prov_row["id"],
                prov_row["protocol"],
            )
            raise AppError(
                "ERR_PROTOCOL_PURPOSE_MISMATCH",
                f"默认便宜小模型引用的供应商协议 '{prov_row['protocol']}' 不能套用到文本小功能路由",
                status_code=400,
                detail={
                    "purpose": "utility_default",
                    "provider_id": str(prov_row["id"]),
                    "protocol": str(prov_row["protocol"]),
                    "allowed_protocols": sorted(CHAT_PROTOCOLS),
                },
            )

        now = utc_now_iso()
        for target_purpose in UTILITY_APPLY_TARGET_PURPOSES:
            await conn.execute(
                """
                INSERT INTO model_routes (purpose, provider_id, provider_key_id, model_id, params_json, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(purpose) DO UPDATE SET
                  provider_id = excluded.provider_id,
                  provider_key_id = excluded.provider_key_id,
                  model_id = excluded.model_id,
                  params_json = excluded.params_json,
                  updated_at = excluded.updated_at
                """,
                (
                    target_purpose,
                    default_row["provider_id"],
                    default_row["provider_key_id"],
                    default_row["model_id"],
                    default_row["params_json"],
                    now,
                ),
            )

        applied_provider_id = default_row["provider_id"]
        applied_model_id = default_row["model_id"]
        ordered_routes = await _fetch_ordered_routes_conn(conn)

    skipped_purposes = ["decision_default", "air_judge_a", "air_judge_b", "embedding", "rerank"]
    logger.info(
        "Applied utility_default (provider=%s, model=%s) to %d text utility routes (%s); skipped=%s",
        applied_provider_id,
        applied_model_id,
        len(UTILITY_APPLY_TARGET_PURPOSES),
        ", ".join(UTILITY_APPLY_TARGET_PURPOSES),
        ", ".join(skipped_purposes),
    )
    return {
        "applied_purposes": list(UTILITY_APPLY_TARGET_PURPOSES),
        "applied_count": len(UTILITY_APPLY_TARGET_PURPOSES),
        "skipped_purposes": skipped_purposes,
        "routes": ordered_routes,
    }


@router.post("/model-routes/{purpose}/test")
async def test_model_route(
    purpose: str,
    payload: ModelRouteTestRequest | None = Body(default=None),
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    if purpose not in TESTABLE_ROUTE_PURPOSES:
        logger.info("Rejected model-route connectivity test for unsupported purpose=%s", purpose)
        raise AppError(
            "ERR_INVALID_PAYLOAD",
            f"模型路由连通测试仅支持 decision_default、air_judge_a、air_judge_b、embedding 与 rerank，不支持 '{purpose}'",
            status_code=400,
            detail={"purpose": purpose, "allowed": list(TESTABLE_ROUTE_PURPOSES)},
        )

    req = payload or ModelRouteTestRequest()
    provider_id = _normalize_optional_str(req.provider_id)
    provider_key_id = _normalize_optional_str(req.provider_key_id)
    model_id = _normalize_optional_str(req.model_id)

    if purpose in DECISION_PURPOSES:
        decision_client, is_transient = _get_decision_client(container)
        try:
            raw = await decision_client.test_decision(
                provider_id=provider_id,
                provider_key_id=provider_key_id,
                model_id=model_id,
                purpose=purpose,
            )
        finally:
            if is_transient:
                await decision_client.aclose()
        return {**raw, "purpose": purpose}

    emb_client = _get_embedding_client(container)
    if purpose == "embedding":
        return await emb_client.test_embedding(
            provider_id=provider_id,
            provider_key_id=provider_key_id,
            model_id=model_id,
        )
    return await emb_client.test_rerank(
        provider_id=provider_id,
        provider_key_id=provider_key_id,
        model_id=model_id,
    )
