"""Dedicated dual-protocol HTTP client for specialized decision models.

Supports:
- ``decision_systemone``: SystemOne / Jev / Decider (OpenAI Bearer style, ``POST .../systemone``, body key ``state``).
- ``decision_gemini``: Gemini Decisions native API (``x-goog-api-key``, ``POST .../v1beta/decisions``, body key ``input``).

Design guarantees:
- Strict protocol & model isolation: accepts enabled dedicated decision providers
  (``DECISION_PROTOCOLS``) for any custom model ID, and auto-routes generic chat providers
  (``openai_chat`` / ``openai_responses`` / ``gemini_native``) ONLY when the configured model ID
  is recognized as a compatible decision model via ``infer_decision_protocol_for_model()``.
  Ordinary chat models are strictly rejected and NEVER fall back to ``utility_default`` or
  regular chat completion endpoints.
- Dedicated self-healing HTTP connection pool isolated from ``chat_main`` streaming traffic, with
  single-retry ``PoolTimeout`` pool recycling and bounded connect/pool timeouts.
- Cooperative ``cancel_event`` abort with immediate HTTP task cancellation and ``aborted`` trace recording.
- Sanitized wire traces persisted to ``llm_call_traces`` via ``WireInspector`` (headers & URL secrets redacted).
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import sqlite3
import time
import uuid
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Callable, Literal
from urllib.parse import parse_qsl, quote, quote_plus, unquote, urlsplit, urlunsplit

import httpx

from app.config import AppError, Settings
from app.db.crypto import SecretManager, redact_headers
from app.db.database import Database
from app.llm.client import normalize_gemini_base_url, redact_url_secrets, resolve_provider_key
from app.llm.wire_inspector import WireInspector

logger = logging.getLogger(__name__)

DECISION_PROTOCOLS: frozenset[str] = frozenset({"decision_systemone", "decision_gemini"})
DECISION_PURPOSES: frozenset[str] = frozenset({"air_judge_a", "air_judge_b"})
_GENERIC_OPENAI_DECISION_COMPAT_PROTOCOLS: frozenset[str] = frozenset(
    {"openai_chat", "openai_responses"}
)
GEMINI_DECISION_MODEL_RE: re.Pattern[str] = re.compile(
    r"(?:^|[/:\s_-])gemini[-_\s]?decision(?:$|[-_\s.:/\d])",
    re.IGNORECASE,
)
SYSTEMONE_DECISION_MODEL_RE: re.Pattern[str] = re.compile(
    r"(?:^|[/:\s])(?:jev(?:$|[-_\s.:/\d])|decider(?:$|[-_\s.:/\d]))",
    re.IGNORECASE,
)
_SUPPORTED_DECISION_QUESTION_TYPES: frozenset[str] = frozenset({"noul", "choice", "score"})
DEFAULT_DECISION_TIMEOUT_S: float = 6.0

DECISION_HTTP_MAX_CONNECTIONS: int = 24
DECISION_HTTP_MAX_KEEPALIVE_CONNECTIONS: int = 12
DECISION_HTTP_KEEPALIVE_EXPIRY_S: float = 30.0
DECISION_POOL_CONNECT_ERROR_RECYCLE_THRESHOLD: int = 3

_PROB_EPSILON: float = 1e-6
_URL_IN_TEXT_RE = re.compile(r"https?://[^\s'\"<>]+")
_URL_USERINFO_RE = re.compile(r"://[^/\s@]+@")
_SENSITIVE_HEADER_KEYS: frozenset[str] = frozenset(
    {
        "authorization",
        "x-goog-api-key",
        "x-api-key",
        "api-key",
        "proxy-authorization",
        "cookie",
        "set-cookie",
    }
)
_SENSITIVE_QUERY_KEYS: frozenset[str] = frozenset(
    {"key", "api_key", "apikey", "token", "access_token"}
)
_AUTH_SCHEME_VALUE_RE = re.compile(r"^(?:bearer|basic|token)\s+(.+)$", re.IGNORECASE)
_SENSITIVE_HEADER_IN_TEXT_RE = re.compile(
    r"""(?i)(["']?\b(?:authorization|x-goog-api-key|x-api-key|api-key|proxy-authorization)\b["']?\s*[:=]\s*["']?)(?:(bearer|basic|token)\s+)?([^\s,;"'<>}\]]+)"""
)
_BEARER_IN_TEXT_RE = re.compile(r"(?i)\b(bearer)\s+(?!\[REDACTED\])([^\s,;\"'<>}\]]{4,})")
_SK_TOKEN_RE = re.compile(r"\bsk-[A-Za-z0-9._-]{8,}")
_AIZA_TOKEN_RE = re.compile(r"\bAIza[0-9A-Za-z_-]{12,}")

_DECISION_TEST_STATE: str = "Connectivity check. The user says: 'Hello, are you there?'"


@dataclass(slots=True)
class DecisionQuestion:
    """Single structured decision prompt item (noul / choice / score)."""

    type: Literal["noul", "choice", "score"]
    instructions: str
    criteria: dict[str, str] | list[str] | None = None

    def to_wire_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "type": self.type,
            "instructions": self.instructions,
        }
        if self.criteria is not None:
            payload["criteria"] = (
                dict(self.criteria) if isinstance(self.criteria, dict) else list(self.criteria)
            )
        return payload


@dataclass(slots=True)
class DecisionAnswer:
    """Normalized answer returned by a decision model for a single question ID."""

    type: str
    noul: float | None = None
    choice: str | None = None
    probabilities: dict[str, float] | list[float] | None = None
    score: float | None = None
    confidence: float | None = None


@dataclass(slots=True)
class DecisionResult:
    """Complete result of a single ``DecisionClient.decide()`` invocation."""

    answers: dict[str, DecisionAnswer]
    model_id: str
    provider_id: str
    protocol: str
    trace_id: str
    usage: dict[str, Any] = field(default_factory=dict)
    latency_ms: int = 0


_DECISION_TEST_QUESTIONS: dict[str, DecisionQuestion] = {
    "check_choice": DecisionQuestion(
        type="choice",
        instructions="Is the user greeting you?",
        criteria={
            "yes": "The user is saying hello or checking if you are present.",
            "no": "The user is not greeting.",
        },
    ),
    "check_noul": DecisionQuestion(
        type="noul",
        instructions="Should you acknowledge the user's greeting?",
    ),
}


def build_decision_http_client(timeout_s: float = DEFAULT_DECISION_TIMEOUT_S) -> httpx.AsyncClient:
    """Create an isolated ``httpx.AsyncClient`` pool dedicated to decision-model requests."""
    return httpx.AsyncClient(
        limits=httpx.Limits(
            max_connections=DECISION_HTTP_MAX_CONNECTIONS,
            max_keepalive_connections=DECISION_HTTP_MAX_KEEPALIVE_CONNECTIONS,
            keepalive_expiry=DECISION_HTTP_KEEPALIVE_EXPIRY_S,
        ),
        timeout=_build_decision_timeout(timeout_s),
    )


def _build_decision_timeout(timeout_s: float) -> httpx.Timeout:
    safe = max(0.5, float(timeout_s))
    return httpx.Timeout(
        safe,
        connect=min(3.0, safe),
        pool=min(3.0, safe),
    )


def _parse_json_dict(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return dict(raw)
    if not raw:
        return {}
    try:
        parsed = json.loads(str(raw))
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def _collect_request_secrets(
    *,
    api_key: str | None = None,
    headers: Mapping[str, str] | None = None,
    url: str | None = None,
) -> tuple[str, ...]:
    """Extract request-scoped credentials (API key, sensitive header values, URL credentials)."""
    collected: list[str] = []
    seen: set[str] = set()

    def _add(val: str | None) -> None:
        if not val or not isinstance(val, str):
            return
        cleaned = val.strip()
        if not cleaned or cleaned in seen:
            return
        seen.add(cleaned)
        collected.append(cleaned)

    _add(api_key)
    if headers:
        for hk, hv in headers.items():
            if str(hk).strip().lower() in _SENSITIVE_HEADER_KEYS:
                val_str = str(hv or "").strip()
                _add(val_str)
                m = _AUTH_SCHEME_VALUE_RE.match(val_str)
                if m:
                    _add(m.group(1))
    if url:
        try:
            parts = urlsplit(str(url))
        except Exception:
            parts = None
        if parts is not None:
            if "@" in parts.netloc:
                userinfo = parts.netloc.rsplit("@", 1)[0]
                if ":" in userinfo:
                    _add(userinfo)
                    _user, pwd = userinfo.split(":", 1)
                    _add(pwd)
                elif len(userinfo) >= 4:
                    _add(userinfo)
            if parts.query:
                for qk, qv in parse_qsl(parts.query, keep_blank_values=True):
                    if qk.lower() in _SENSITIVE_QUERY_KEYS and qv:
                        _add(qv)

    return tuple(collected)


def _redact_diagnostic_text(
    raw: Any,
    limit: int = 240,
    *,
    secrets_to_redact: Iterable[str] = (),
) -> str:
    """Redact URL credentials/queries, known request secrets (raw & URL-encoded), and token patterns."""
    text = str(raw or "")
    text = _URL_IN_TEXT_RE.sub(lambda m: redact_url_secrets(m.group(0)), text)
    text = _URL_USERINFO_RE.sub("://***@", text)

    exact_variants: set[str] = set()
    for secret in secrets_to_redact:
        if not secret or not isinstance(secret, str):
            continue
        for candidate in (
            secret,
            secret.strip(),
            quote(secret, safe=""),
            quote_plus(secret),
            unquote(secret),
        ):
            if candidate:
                exact_variants.add(candidate)
    if exact_variants:
        for variant in sorted(exact_variants, key=len, reverse=True):
            if variant in text:
                text = text.replace(variant, "[REDACTED]")

    def _mask_header_match(m: re.Match[str]) -> str:
        prefix = m.group(1)
        scheme = m.group(2)
        if scheme:
            return f"{prefix}{scheme} [REDACTED]"
        return f"{prefix}[REDACTED]"

    text = _SENSITIVE_HEADER_IN_TEXT_RE.sub(_mask_header_match, text)
    text = _BEARER_IN_TEXT_RE.sub(r"\1 [REDACTED]", text)
    text = _SK_TOKEN_RE.sub("[REDACTED]", text)
    text = _AIZA_TOKEN_RE.sub("[REDACTED]", text)
    return text.strip()[:limit]


def _extract_http_error_detail(
    resp: httpx.Response,
    limit: int = 240,
    *,
    secrets_to_redact: Iterable[str] = (),
) -> str:
    """Extract a concise redacted error detail snippet from an HTTP error response."""
    try:
        data: Any = resp.json()
    except Exception:
        data = None
    if isinstance(data, dict):
        err = data.get("error")
        if isinstance(err, dict):
            msg = err.get("message") or err.get("detail") or err.get("status") or err.get("type")
            if msg:
                return _redact_diagnostic_text(
                    msg, limit=limit, secrets_to_redact=secrets_to_redact
                )
        elif isinstance(err, str) and err.strip():
            return _redact_diagnostic_text(
                err, limit=limit, secrets_to_redact=secrets_to_redact
            )
        for key in ("message", "detail"):
            val = data.get(key)
            if isinstance(val, str) and val.strip():
                return _redact_diagnostic_text(
                    val, limit=limit, secrets_to_redact=secrets_to_redact
                )
    return _redact_diagnostic_text(
        resp.text, limit=limit, secrets_to_redact=secrets_to_redact
    )


def infer_decision_protocol_for_model(
    provider_protocol: str,
    model_id: str | None,
) -> str | None:
    """Infer the effective wire decision protocol for a ``(provider_protocol, model_id)`` pair.

    Mirrors the frontend ``providerProtocolHelpers.ts`` contract rule-for-rule:
    - Dedicated decision protocols (``decision_systemone`` / ``decision_gemini``) return
      themselves directly (any custom model ID is accepted).
    - ``gemini_native`` returns ``"decision_gemini"`` only when ``model_id`` matches
      ``GEMINI_DECISION_MODEL_RE``; otherwise ``None``.
    - ``openai_chat`` / ``openai_responses`` return ``"decision_gemini"`` when ``model_id``
      matches ``GEMINI_DECISION_MODEL_RE``, ``"decision_systemone"`` when it matches
      ``SYSTEMONE_DECISION_MODEL_RE``; otherwise ``None``.
    - All other protocols (``openai_embeddings``, ``openai_rerank``, unknown) return ``None``.
    """
    clean_protocol = str(provider_protocol or "").strip()
    if clean_protocol in DECISION_PROTOCOLS:
        return clean_protocol

    clean_model = str(model_id or "").strip()
    if not clean_model:
        return None

    if clean_protocol == "gemini_native":
        return "decision_gemini" if GEMINI_DECISION_MODEL_RE.search(clean_model) else None

    if clean_protocol in _GENERIC_OPENAI_DECISION_COMPAT_PROTOCOLS:
        if GEMINI_DECISION_MODEL_RE.search(clean_model):
            return "decision_gemini"
        if SYSTEMONE_DECISION_MODEL_RE.search(clean_model):
            return "decision_systemone"
        return None

    return None


def is_decision_compatible_provider_model(
    provider_protocol: str,
    model_id: str | None,
) -> bool:
    """Return True iff ``(provider_protocol, model_id)`` resolves to a valid decision wire protocol."""
    return infer_decision_protocol_for_model(provider_protocol, model_id) is not None


def _validate_decision_purpose(purpose: str, *, caller: str) -> str:
    """Ensure ``purpose`` belongs to ``DECISION_PURPOSES``; raise ``ERR_PROTOCOL_PURPOSE_MISMATCH`` otherwise."""
    clean_purpose = str(purpose or "").strip()
    if clean_purpose not in DECISION_PURPOSES:
        logger.info(
            "DecisionClient.%s rejected non-decision purpose '%s' (allowed=%s)",
            caller,
            clean_purpose,
            sorted(DECISION_PURPOSES),
        )
        raise AppError(
            "ERR_PROTOCOL_PURPOSE_MISMATCH",
            f"DecisionClient 不接受路由用途 '{clean_purpose}'（仅允许: {', '.join(sorted(DECISION_PURPOSES))}）",
            status_code=400,
            detail={"purpose": clean_purpose, "allowed_purposes": sorted(DECISION_PURPOSES)},
        )
    return clean_purpose


def _serialize_questions(
    questions: dict[str, DecisionQuestion | dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    if not isinstance(questions, dict) or not questions:
        raise AppError(
            "ERR_INVALID_DECISION_REQUEST",
            "决策请求必须包含至少一个问题 (questions)",
            status_code=400,
        )
    serialized: dict[str, dict[str, Any]] = {}
    for raw_qid, item in questions.items():
        qid = str(raw_qid).strip()
        if not qid:
            raise AppError(
                "ERR_INVALID_DECISION_REQUEST",
                "决策问题 ID 不能为空",
                status_code=400,
            )
        if isinstance(item, DecisionQuestion):
            serialized[qid] = item.to_wire_dict()
        elif isinstance(item, dict):
            q_dict = {str(k): v for k, v in item.items() if v is not None}
            if not str(q_dict.get("type") or "").strip():
                raise AppError(
                    "ERR_INVALID_DECISION_REQUEST",
                    f"决策问题 '{qid}' 缺少 type 字段",
                    status_code=400,
                    detail={"question_id": qid},
                )
            serialized[qid] = q_dict
        else:
            raise AppError(
                "ERR_INVALID_DECISION_REQUEST",
                f"决策问题 '{qid}' 类型无效: {type(item).__name__}",
                status_code=400,
                detail={"question_id": qid},
            )
    return serialized


def build_decision_endpoint_url(protocol: str, base_url: str) -> str:
    """Build the final decision endpoint URL for ``protocol`` without duplicating path segments.

    - ``decision_systemone``: preserves URLs already ending in ``/systemone``, else appends ``/systemone``.
    - ``decision_gemini``: preserves URLs already ending in ``/decisions`` or ``/decisions:create``,
      else normalizes via ``normalize_gemini_base_url()`` and appends ``/decisions`` (never producing
      ``/v1beta/v1beta/decisions``).
    """
    clean_protocol = str(protocol or "").strip()
    if clean_protocol not in DECISION_PROTOCOLS:
        raise AppError(
            "ERR_UNSUPPORTED_PROTOCOL",
            f"不支持的决策协议: {clean_protocol}",
            status_code=400,
            detail={"protocol": clean_protocol},
        )
    cleaned = str(base_url or "").strip()
    if not cleaned:
        raise AppError(
            "ERR_INVALID_DECISION_REQUEST",
            "决策供应商 Base URL 不能为空",
            status_code=400,
            detail={"protocol": clean_protocol},
        )

    parts = urlsplit(cleaned)
    path = parts.path.rstrip("/")

    if clean_protocol == "decision_systemone":
        if not path.endswith("/systemone"):
            path = f"{path}/systemone"
        return urlunsplit((parts.scheme, parts.netloc, path, parts.query, parts.fragment))

    # decision_gemini
    if path.endswith("/decisions") or path.endswith("/decisions:create"):
        return urlunsplit((parts.scheme, parts.netloc, path, parts.query, parts.fragment))

    # Strip accidental trailing `/models` segment so Gemini base URLs resolve cleanly to `/v1beta/decisions`.
    if path.endswith("/models"):
        path = path[: -len("/models")].rstrip("/")

    # Google Decisions API lives under v1beta; upgrade trailing `/v1` base paths to `/v1beta`.
    if path == "/v1" or path.endswith("/v1"):
        path = f"{path[:-3]}/v1beta"

    base_for_norm = urlunsplit((parts.scheme, parts.netloc, path, parts.query, parts.fragment))
    normalized = normalize_gemini_base_url(base_for_norm)
    norm_parts = urlsplit(normalized)
    norm_path = norm_parts.path.rstrip("/")
    if not norm_path.endswith("/decisions") and not norm_path.endswith("/decisions:create"):
        norm_path = f"{norm_path}/decisions"
    return urlunsplit(
        (norm_parts.scheme, norm_parts.netloc, norm_path, norm_parts.query, norm_parts.fragment)
    )


def _parse_finite_float(
    raw: Any,
    *,
    qid: str,
    field_name: str,
    secrets_to_redact: Iterable[str] = (),
) -> float:
    if isinstance(raw, bool):
        raise AppError(
            "ERR_DECISION_PARSE_ERROR",
            f"决策问题 '{qid}' 的 {field_name} 字段不能为布尔值",
            status_code=502,
            detail={"question_id": qid, "field": field_name},
        )
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        safe_val = _redact_diagnostic_text(
            repr(raw), limit=80, secrets_to_redact=secrets_to_redact
        )
        raise AppError(
            "ERR_DECISION_PARSE_ERROR",
            f"决策问题 '{qid}' 的 {field_name} 字段不是有效数字: {safe_val}",
            status_code=502,
            detail={"question_id": qid, "field": field_name},
        ) from exc
    if not math.isfinite(val):
        raise AppError(
            "ERR_DECISION_PARSE_ERROR",
            f"决策问题 '{qid}' 的 {field_name} 字段不是有限数值",
            status_code=502,
            detail={"question_id": qid, "field": field_name},
        )
    return val


def _parse_unit_probability(
    raw: Any,
    *,
    qid: str,
    field_name: str,
    secrets_to_redact: Iterable[str] = (),
) -> float:
    val = _parse_finite_float(
        raw, qid=qid, field_name=field_name, secrets_to_redact=secrets_to_redact
    )
    if val < -_PROB_EPSILON or val > 1.0 + _PROB_EPSILON:
        raise AppError(
            "ERR_DECISION_PARSE_ERROR",
            f"决策问题 '{qid}' 的 {field_name} 超出 [0, 1] 范围: {val}",
            status_code=502,
            detail={"question_id": qid, "field": field_name, "value": val},
        )
    return max(0.0, min(1.0, val))


def _normalize_decision_usage(data: dict[str, Any]) -> dict[str, int]:
    """Allowlist-normalize SystemOne (`usage`) and Gemini (`usage` / `usageMetadata`) token counters.

    Strictly retains only non-negative integer ``input_tokens``, ``output_tokens``, and ``total_tokens``;
    never copies arbitrary unknown upstream fields.
    """
    usage: dict[str, int] = {}
    raw_usage = data.get("usage")
    raw_meta = data.get("usageMetadata")

    def _as_int(val: Any) -> int | None:
        if isinstance(val, bool) or val is None:
            return None
        if isinstance(val, float):
            if not math.isfinite(val) or not val.is_integer():
                return None
            num = int(val)
            return num if num >= 0 else None
        try:
            num = int(val)
            return num if num >= 0 else None
        except (TypeError, ValueError):
            return None

    in_tokens: int | None = None
    out_tokens: int | None = None
    total_tokens: int | None = None

    if isinstance(raw_usage, dict):
        for k in (
            "input_tokens",
            "total_input_tokens",
            "totalInputTokens",
            "initial_input_tokens",
            "initialInputTokens",
            "prompt_tokens",
        ):
            parsed = _as_int(raw_usage.get(k))
            if parsed is not None:
                in_tokens = parsed
                break
        for k in (
            "output_tokens",
            "total_output_tokens",
            "totalOutputTokens",
            "completion_tokens",
            "outputTokens",
        ):
            parsed = _as_int(raw_usage.get(k))
            if parsed is not None:
                out_tokens = parsed
                break
        for k in ("total_tokens", "totalTokens"):
            parsed = _as_int(raw_usage.get(k))
            if parsed is not None:
                total_tokens = parsed
                break

    if isinstance(raw_meta, dict):
        if in_tokens is None:
            in_tokens = _as_int(raw_meta.get("promptTokenCount"))
        if out_tokens is None:
            out_tokens = _as_int(raw_meta.get("candidatesTokenCount"))
        if total_tokens is None:
            total_tokens = _as_int(raw_meta.get("totalTokenCount"))

    if in_tokens is not None:
        usage["input_tokens"] = in_tokens
        if out_tokens is None:
            out_tokens = 0
    if out_tokens is not None:
        usage["output_tokens"] = out_tokens
    if total_tokens is not None:
        usage["total_tokens"] = total_tokens
    elif in_tokens is not None:
        usage["total_tokens"] = in_tokens + (out_tokens or 0)

    return usage


def _expected_question_type(spec: Any) -> str:
    if isinstance(spec, DecisionQuestion):
        return str(spec.type).strip().lower()
    if isinstance(spec, dict):
        return str(spec.get("type") or "").strip().lower()
    return ""


def _expected_question_criteria(spec: Any) -> set[str] | None:
    raw_criteria: Any = None
    if isinstance(spec, DecisionQuestion):
        raw_criteria = spec.criteria
    elif isinstance(spec, Mapping):
        raw_criteria = spec.get("criteria")

    if isinstance(raw_criteria, Mapping) and raw_criteria:
        keys = {str(k).strip() for k in raw_criteria.keys() if str(k).strip()}
        return keys or None
    if isinstance(raw_criteria, (list, tuple)) and raw_criteria:
        items = {str(item).strip() for item in raw_criteria if str(item).strip()}
        return items or None
    return None


def parse_decision_response(
    data: dict[str, Any],
    expected_questions: dict[str, Any],
    *,
    secrets_to_redact: Iterable[str] = (),
) -> tuple[dict[str, DecisionAnswer], dict[str, int]]:
    """Parse & strictly validate a SystemOne or Gemini Decisions response payload.

    Returns ``(answers_by_qid, normalized_usage)``.
    Raises ``AppError("ERR_DECISION_PARSE_ERROR", ...)`` on malformed payload, missing answers,
    unsupported/mismatched answer types, out-of-criteria choices, or out-of-range numeric probabilities.
    """
    if not isinstance(data, dict):
        raise AppError(
            "ERR_DECISION_PARSE_ERROR",
            "决策模型响应不是有效的 JSON 对象",
            status_code=502,
        )

    if data.get("error") and "answers" not in data:
        err_obj = data.get("error")
        err_msg = (
            str(err_obj.get("message") or err_obj)
            if isinstance(err_obj, dict)
            else str(err_obj)
        )
        raise AppError(
            "ERR_DECISION_PARSE_ERROR",
            f"决策模型返回错误响应: {_redact_diagnostic_text(err_msg, secrets_to_redact=secrets_to_redact)}",
            status_code=502,
        )

    raw_answers = data.get("answers")
    if not isinstance(raw_answers, dict) or not raw_answers:
        raise AppError(
            "ERR_DECISION_PARSE_ERROR",
            "决策模型响应缺少有效的 answers 字段",
            status_code=502,
        )

    expected_map = expected_questions if isinstance(expected_questions, dict) else {}
    if expected_map:
        missing = [str(qid) for qid in expected_map if str(qid) not in raw_answers]
        if missing:
            raise AppError(
                "ERR_DECISION_PARSE_ERROR",
                f"决策模型响应缺少预期问题答案: {', '.join(missing)}",
                status_code=502,
                detail={"missing_questions": missing},
            )
        target_qids = [str(qid) for qid in expected_map]
    else:
        target_qids = [str(qid) for qid in raw_answers]

    parsed_answers: dict[str, DecisionAnswer] = {}
    for qid in target_qids:
        raw_ans = raw_answers.get(qid)
        if not isinstance(raw_ans, dict):
            raise AppError(
                "ERR_DECISION_PARSE_ERROR",
                f"决策问题 '{qid}' 的答案不是有效的对象",
                status_code=502,
                detail={"question_id": qid},
            )

        raw_type_field = raw_ans.get("type")
        raw_type = ""
        if raw_type_field is not None:
            if not isinstance(raw_type_field, str):
                raise AppError(
                    "ERR_DECISION_PARSE_ERROR",
                    f"决策问题 '{qid}' 的 type 字段类型无效",
                    status_code=502,
                    detail={"question_id": qid, "field": "type"},
                )
            raw_type = raw_type_field.strip().lower()
            if raw_type not in _SUPPORTED_DECISION_QUESTION_TYPES:
                safe_type = _redact_diagnostic_text(
                    raw_type_field, limit=48, secrets_to_redact=secrets_to_redact
                )
                raise AppError(
                    "ERR_DECISION_PARSE_ERROR",
                    f"决策问题 '{qid}' 返回了不支持的答案类型: {safe_type or '<empty>'}",
                    status_code=502,
                    detail={"question_id": qid, "actual_type": safe_type},
                )

        exp_type = _expected_question_type(expected_map.get(qid))
        if exp_type and exp_type not in _SUPPORTED_DECISION_QUESTION_TYPES:
            raise AppError(
                "ERR_DECISION_PARSE_ERROR",
                f"决策问题 '{qid}' 的预期类型不受支持: {exp_type}",
                status_code=502,
                detail={"question_id": qid, "expected_type": exp_type},
            )
        if raw_type and exp_type and raw_type != exp_type:
            raise AppError(
                "ERR_DECISION_PARSE_ERROR",
                f"决策问题 '{qid}' 的答案类型 '{raw_type}' 与预期类型 '{exp_type}' 不匹配",
                status_code=502,
                detail={"question_id": qid, "expected_type": exp_type, "actual_type": raw_type},
            )

        ans_type = raw_type or exp_type
        if not ans_type:
            if raw_ans.get("noul") is not None:
                ans_type = "noul"
            elif raw_ans.get("choice") is not None:
                ans_type = "choice"
            elif raw_ans.get("score") is not None:
                ans_type = "score"
            else:
                raise AppError(
                    "ERR_DECISION_PARSE_ERROR",
                    f"决策问题 '{qid}' 缺少有效的答案类型及字段",
                    status_code=502,
                    detail={"question_id": qid},
                )

        noul_val: float | None = None
        if raw_ans.get("noul") is not None:
            noul_val = _parse_unit_probability(
                raw_ans["noul"],
                qid=qid,
                field_name="noul",
                secrets_to_redact=secrets_to_redact,
            )

        choice_val: str | None = None
        if raw_ans.get("choice") is not None:
            raw_choice = raw_ans["choice"]
            if isinstance(raw_choice, (dict, list, bool)):
                raise AppError(
                    "ERR_DECISION_PARSE_ERROR",
                    f"决策问题 '{qid}' 的 choice 字段类型无效",
                    status_code=502,
                    detail={"question_id": qid, "field": "choice"},
                )
            choice_str = str(raw_choice).strip()
            if not choice_str:
                raise AppError(
                    "ERR_DECISION_PARSE_ERROR",
                    f"决策问题 '{qid}' 的 choice 字段不能为空",
                    status_code=502,
                    detail={"question_id": qid, "field": "choice"},
                )
            choice_val = choice_str

        score_val: float | None = None
        if raw_ans.get("score") is not None:
            score_val = _parse_finite_float(
                raw_ans["score"],
                qid=qid,
                field_name="score",
                secrets_to_redact=secrets_to_redact,
            )

        confidence_val: float | None = None
        if raw_ans.get("confidence") is not None:
            confidence_val = _parse_unit_probability(
                raw_ans["confidence"],
                qid=qid,
                field_name="confidence",
                secrets_to_redact=secrets_to_redact,
            )

        probs_val: dict[str, float] | list[float] | None = None
        raw_probs = raw_ans.get("probabilities")
        if raw_probs is not None:
            if isinstance(raw_probs, dict):
                probs_val = {
                    str(k): _parse_unit_probability(
                        v,
                        qid=qid,
                        field_name=f"probabilities[{k!r}]",
                        secrets_to_redact=secrets_to_redact,
                    )
                    for k, v in raw_probs.items()
                }
            elif isinstance(raw_probs, list):
                probs_val = [
                    _parse_unit_probability(
                        v,
                        qid=qid,
                        field_name=f"probabilities[{idx}]",
                        secrets_to_redact=secrets_to_redact,
                    )
                    for idx, v in enumerate(raw_probs)
                ]
            else:
                raise AppError(
                    "ERR_DECISION_PARSE_ERROR",
                    f"决策问题 '{qid}' 的 probabilities 字段格式无效",
                    status_code=502,
                    detail={"question_id": qid, "field": "probabilities"},
                )

        if ans_type == "noul" and noul_val is None:
            raise AppError(
                "ERR_DECISION_PARSE_ERROR",
                f"noul 决策问题 '{qid}' 缺少有效的 noul 概率值",
                status_code=502,
                detail={"question_id": qid, "expected_type": "noul"},
            )
        if ans_type == "choice":
            if choice_val is None:
                raise AppError(
                    "ERR_DECISION_PARSE_ERROR",
                    f"choice 决策问题 '{qid}' 缺少有效的 choice 选项值",
                    status_code=502,
                    detail={"question_id": qid, "expected_type": "choice"},
                )
            allowed_choices = _expected_question_criteria(expected_map.get(qid))
            if allowed_choices is not None and choice_val not in allowed_choices:
                safe_choice = _redact_diagnostic_text(
                    choice_val, limit=48, secrets_to_redact=secrets_to_redact
                )
                raise AppError(
                    "ERR_DECISION_PARSE_ERROR",
                    f"choice 决策问题 '{qid}' 返回了非法选项 '{safe_choice}'",
                    status_code=502,
                    detail={
                        "question_id": qid,
                        "expected_type": "choice",
                        "choice": safe_choice,
                        "allowed_choices": sorted(allowed_choices),
                    },
                )
        if ans_type == "score" and score_val is None:
            raise AppError(
                "ERR_DECISION_PARSE_ERROR",
                f"score 决策问题 '{qid}' 缺少有效的 score 数值",
                status_code=502,
                detail={"question_id": qid, "expected_type": "score"},
            )

        parsed_answers[qid] = DecisionAnswer(
            type=ans_type,
            noul=noul_val,
            choice=choice_val,
            probabilities=probs_val,
            score=score_val,
            confidence=confidence_val,
        )

    usage = _normalize_decision_usage(data)
    return parsed_answers, usage


def _summarize_answers_for_trace(answers: dict[str, DecisionAnswer]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for qid, ans in answers.items():
        item: dict[str, Any] = {"type": ans.type}
        if ans.noul is not None:
            item["noul"] = round(ans.noul, 4)
        if ans.choice is not None:
            item["choice"] = ans.choice
        if ans.score is not None:
            item["score"] = round(ans.score, 4)
        if ans.confidence is not None:
            item["confidence"] = round(ans.confidence, 4)
        summary[qid] = item
    return summary


def _format_decision_test_preview(answers: dict[str, DecisionAnswer]) -> str:
    parts: list[str] = []
    choice_ans = answers.get("check_choice")
    if choice_ans is not None and choice_ans.choice is not None:
        prob: float | None = None
        if isinstance(choice_ans.probabilities, dict):
            raw_p = choice_ans.probabilities.get(choice_ans.choice)
            if isinstance(raw_p, (int, float)):
                prob = float(raw_p)
        if prob is None and choice_ans.confidence is not None:
            prob = choice_ans.confidence
        if prob is not None:
            parts.append(f"choice={choice_ans.choice} (p={prob:.2f})")
        else:
            parts.append(f"choice={choice_ans.choice}")

    noul_ans = answers.get("check_noul")
    if noul_ans is not None and noul_ans.noul is not None:
        parts.append(f"noul={noul_ans.noul:.2f}")

    return ", ".join(parts) if parts else "ok"


@dataclass(eq=False)
class _ManagedHttpPool:
    """Reference-counted HTTP client pool container supporting drain-safe retirement."""

    client: httpx.AsyncClient
    owned: bool
    in_flight: int = 0
    retired: bool = False
    closing: bool = False
    consecutive_connect_errors: int = 0
    drained_event: asyncio.Event = field(default_factory=asyncio.Event)
    closed_event: asyncio.Event = field(default_factory=asyncio.Event)

    def __post_init__(self) -> None:
        self.drained_event.set()


class DecisionClient:
    """Dedicated HTTP client for ``decision_systemone`` and ``decision_gemini`` decision routes."""

    def __init__(
        self,
        db: Database,
        settings: Settings,
        *,
        secrets: SecretManager | None = None,
        wire_inspector: WireInspector | None = None,
        http_client: httpx.AsyncClient | None = None,
        http_client_factory: Callable[[], httpx.AsyncClient] | None = None,
    ) -> None:
        self.db = db
        self.settings = settings
        self._secrets: SecretManager | None = secrets
        self.wire_inspector: WireInspector = (
            wire_inspector if wire_inspector is not None else WireInspector(db, settings)
        )
        self._pool: _ManagedHttpPool | None = (
            _ManagedHttpPool(client=http_client, owned=False) if http_client is not None else None
        )
        self._retired_pools: set[_ManagedHttpPool] = set()
        self._owns_http_client: bool = http_client is None
        self._http_client_factory: Callable[[], httpx.AsyncClient] = (
            http_client_factory if http_client_factory is not None else build_decision_http_client
        )
        self._pool_lock = asyncio.Lock()

    @property
    def _http_client(self) -> httpx.AsyncClient | None:
        return self._pool.client if self._pool is not None else None

    def _get_secrets(self) -> SecretManager:
        if self._secrets is None:
            self._secrets = SecretManager(self.settings.secret_path)
        return self._secrets

    async def _close_pool_client_safe(self, pool: _ManagedHttpPool, *, reason: str) -> None:
        try:
            if not pool.owned or getattr(pool.client, "is_closed", False):
                return
            try:
                await pool.client.aclose()
            except Exception as close_exc:
                logger.debug(
                    "Ignoring error while closing retired decision HTTP pool (reason=%s): %s",
                    reason,
                    _redact_diagnostic_text(close_exc),
                )
        finally:
            pool.closed_event.set()

    async def aclose(self, *, drain_timeout_s: float = 5.0) -> None:
        """Wait for active requests to drain and close all owned HTTP pools safely.

        Externally injected clients remain caller-managed and are never closed here.
        """
        async with self._pool_lock:
            active = self._pool
            if active is not None and active.owned:
                active.retired = True
                self._retired_pools.add(active)
                self._pool = None
            pools_to_close = [p for p in self._retired_pools if p.owned]

        deadline = time.monotonic() + max(0.0, float(drain_timeout_s))
        for pool in pools_to_close:
            remaining = deadline - time.monotonic()
            if remaining > 0 and not pool.drained_event.is_set():
                try:
                    await asyncio.wait_for(pool.drained_event.wait(), timeout=remaining)
                except asyncio.TimeoutError:
                    logger.warning(
                        "Timed out waiting for decision HTTP pool to drain (in_flight=%d); closing pool",
                        pool.in_flight,
                    )

        for pool in pools_to_close:
            should_close = False
            async with self._pool_lock:
                self._retired_pools.discard(pool)
                if not pool.closing:
                    pool.closing = True
                    should_close = True
            if should_close:
                await self._close_pool_client_safe(pool, reason="aclose")
            else:
                await pool.closed_event.wait()

    async def _acquire_http_pool(self) -> _ManagedHttpPool:
        async with self._pool_lock:
            pool = self._pool
            if pool is None or pool.retired or getattr(pool.client, "is_closed", False):
                if pool is not None and pool.owned and not pool.retired:
                    pool.retired = True
                    if pool.in_flight > 0:
                        self._retired_pools.add(pool)
                pool = _ManagedHttpPool(client=self._http_client_factory(), owned=True)
                self._pool = pool
                self._owns_http_client = True
            pool.in_flight += 1
            pool.drained_event.clear()
            return pool

    async def _release_http_pool(self, pool: _ManagedHttpPool, *, reason: str = "drain") -> None:
        should_close = False
        async with self._pool_lock:
            if pool.in_flight > 0:
                pool.in_flight -= 1
            if pool.in_flight == 0:
                pool.drained_event.set()
                if pool.retired and pool.owned and not pool.closing:
                    pool.closing = True
                    self._retired_pools.discard(pool)
                    should_close = True
        if should_close:
            await self._close_pool_client_safe(pool, reason=reason)

    async def _shield_release_http_pool(
        self, pool: _ManagedHttpPool, *, reason: str = "drain"
    ) -> None:
        """Guarantee pool reference count decrements and drained retired pools close even on cancellation."""
        release_task = asyncio.ensure_future(self._release_http_pool(pool, reason=reason))
        pending_cancel: asyncio.CancelledError | None = None
        while not release_task.done():
            try:
                await asyncio.shield(release_task)
            except asyncio.CancelledError as cancel_exc:
                pending_cancel = cancel_exc
            except BaseException:
                break
        if pending_cancel is not None:
            if not release_task.cancelled():
                exc = release_task.exception()
                if exc is not None:
                    logger.debug(
                        "Decision pool release finished with error during cancellation: %s",
                        _redact_diagnostic_text(exc),
                    )
            raise pending_cancel
        release_task.result()

    async def _retire_idle_pool_on_timeout(
        self,
        *,
        failed_pool: _ManagedHttpPool,
        url: str,
    ) -> bool:
        """Handle ``httpx.PoolTimeout`` without disrupting other healthy in-flight requests.

        Returns True iff ``failed_pool`` had 0 other in-flight requests (wedged pool) and was
        retired/replaced so the caller may retry once on a fresh pool. When other requests are
        actively using ``failed_pool`` (pool saturation), keeps the active pool intact and returns False.
        """
        async with self._pool_lock:
            if not failed_pool.owned:
                return False
            other_in_flight = max(0, failed_pool.in_flight - 1)
            if other_in_flight > 0:
                logger.warning(
                    "Decision HTTP pool saturated (PoolTimeout, other_in_flight=%d, url=%s); "
                    "keeping active pool alive without interrupting healthy in-flight requests",
                    other_in_flight,
                    redact_url_secrets(url),
                )
                return False
            if self._pool is failed_pool:
                failed_pool.retired = True
                self._retired_pools.add(failed_pool)
                self._pool = _ManagedHttpPool(client=self._http_client_factory(), owned=True)
                logger.warning(
                    "Decision HTTP pool hit PoolTimeout with 0 other in-flight requests (url=%s); "
                    "retiring wedged pool and retrying once on fresh pool",
                    redact_url_secrets(url),
                )
            return True

    async def _record_connect_error_and_maybe_retire(
        self,
        *,
        failed_pool: _ManagedHttpPool,
        exc: Exception,
        url: str,
    ) -> None:
        if not failed_pool.owned:
            return
        async with self._pool_lock:
            if self._pool is not failed_pool:
                return
            failed_pool.consecutive_connect_errors += 1
            error_count = failed_pool.consecutive_connect_errors
            if error_count < DECISION_POOL_CONNECT_ERROR_RECYCLE_THRESHOLD:
                return
            failed_pool.retired = True
            self._retired_pools.add(failed_pool)
            self._pool = _ManagedHttpPool(client=self._http_client_factory(), owned=True)
            other_in_flight = max(0, failed_pool.in_flight - 1)
            logger.warning(
                "Decision HTTP pool reached %d consecutive %s errors (url=%s, other_in_flight=%d); "
                "retiring old pool for drain-safe close and switching to fresh pool",
                error_count,
                type(exc).__name__,
                redact_url_secrets(url),
                other_in_flight,
            )

    async def _post_json(
        self,
        url: str,
        *,
        headers: dict[str, str],
        body: dict[str, Any],
        req_timeout: httpx.Timeout,
    ) -> httpx.Response:
        """Execute a JSON POST with drain-safe reference-counted pool management."""
        pool = await self._acquire_http_pool()
        should_retry_fresh = False
        try:
            try:
                resp = await pool.client.post(url, headers=headers, json=body, timeout=req_timeout)
                if pool.owned and not pool.retired:
                    pool.consecutive_connect_errors = 0
                return resp
            except httpx.PoolTimeout:
                if not pool.owned:
                    raise
                should_retry_fresh = await self._retire_idle_pool_on_timeout(
                    failed_pool=pool,
                    url=url,
                )
                if not should_retry_fresh:
                    raise
            except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
                if pool.owned:
                    await self._record_connect_error_and_maybe_retire(
                        failed_pool=pool,
                        exc=exc,
                        url=url,
                    )
                raise
        finally:
            await self._shield_release_http_pool(pool)

        # Single retry on a fresh pool (only reached when the retired pool had 0 other in-flight requests).
        retry_pool = await self._acquire_http_pool()
        try:
            resp = await retry_pool.client.post(url, headers=headers, json=body, timeout=req_timeout)
            if retry_pool.owned and not retry_pool.retired:
                retry_pool.consecutive_connect_errors = 0
            return resp
        except httpx.PoolTimeout:
            logger.warning(
                "Decision HTTP pool retry after idle retirement still hit PoolTimeout (url=%s)",
                redact_url_secrets(url),
            )
            raise
        except (httpx.ConnectError, httpx.ConnectTimeout) as retry_exc:
            if retry_pool.owned:
                await self._record_connect_error_and_maybe_retire(
                    failed_pool=retry_pool,
                    exc=retry_exc,
                    url=url,
                )
            raise
        finally:
            await self._shield_release_http_pool(retry_pool)

    async def _post_json_cancellable(
        self,
        url: str,
        *,
        headers: dict[str, str],
        body: dict[str, Any],
        req_timeout: httpx.Timeout,
        cancel_event: asyncio.Event | None,
    ) -> httpx.Response:
        """Execute ``_post_json`` while racing against ``cancel_event`` for millisecond cancellation."""
        if cancel_event is None:
            return await self._post_json(url, headers=headers, body=body, req_timeout=req_timeout)
        if cancel_event.is_set():
            raise asyncio.CancelledError("Decision call cancelled by cancel_event")

        post_task = asyncio.create_task(
            self._post_json(url, headers=headers, body=body, req_timeout=req_timeout)
        )
        cancel_task = asyncio.create_task(cancel_event.wait())
        try:
            done, _pending = await asyncio.wait(
                {post_task, cancel_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if cancel_task in done and cancel_event.is_set():
                if not post_task.done():
                    post_task.cancel()
                try:
                    await post_task
                except BaseException:
                    pass
                raise asyncio.CancelledError("Decision call cancelled by cancel_event")

            if not cancel_task.done():
                cancel_task.cancel()
                try:
                    await cancel_task
                except asyncio.CancelledError:
                    pass
            return post_task.result()
        except BaseException:
            for task in (post_task, cancel_task):
                if not task.done():
                    task.cancel()
            await asyncio.gather(post_task, cancel_task, return_exceptions=True)
            raise

    async def _build_target_entry(
        self,
        prov_row: Any,
        *,
        model_id: str,
        purpose: str,
        requested_key_id: str | None,
        effective_protocol: str | None = None,
    ) -> dict[str, Any] | None:
        resolved_key = await resolve_provider_key(
            self.db,
            self._get_secrets(),
            prov_row,
            purpose=purpose,
            model_id=model_id,
            requested_key_id=requested_key_id,
            strict=False,
        )
        if resolved_key is None:
            logger.warning(
                "Decision route '%s' failed to decrypt API key for provider '%s'; skipping",
                purpose,
                prov_row["id"],
            )
            return None

        raw_protocol = str(prov_row["protocol"] or "").strip()
        protocol = str(effective_protocol or raw_protocol).strip()
        base_url = str(prov_row["base_url"] or "").strip().rstrip("/")
        extra_headers = _parse_json_dict(prov_row["extra_headers_json"])
        provider_dict: dict[str, Any] = {
            "id": str(prov_row["id"]),
            "name": str(prov_row["name"]),
            "protocol": protocol,
            "provider_protocol": raw_protocol,
            "base_url": base_url,
            "api_key": resolved_key.api_key,
            "provider_key_id": resolved_key.provider_key_id,
            "provider_key_name": resolved_key.provider_key_name,
            "extra_headers": extra_headers,
            "enabled": bool(prov_row["enabled"]),
        }
        return {
            "provider": provider_dict,
            "provider_id": provider_dict["id"],
            "provider_name": provider_dict["name"],
            "protocol": protocol,
            "provider_protocol": raw_protocol,
            "base_url": base_url,
            "api_key": resolved_key.api_key,
            "provider_key_id": resolved_key.provider_key_id,
            "provider_key_name": resolved_key.provider_key_name,
            "extra_headers": extra_headers,
            "model_id": model_id,
        }

    async def resolve_decision_route(self, purpose: str) -> dict[str, Any] | None:
        """Resolve an explicit decision-model route (and optional decision fallback) for ``purpose``.

        Strictly requires ``purpose in DECISION_PURPOSES``, ``provider.enabled == 1``, and a valid
        effective decision protocol from ``infer_decision_protocol_for_model(provider.protocol, model_id)``.
        If unconfigured, disabled, or bound to an incompatible protocol/model (e.g. ordinary chat model
        on ``openai_responses``), logs a clear INFO message and returns ``None`` — NEVER falls back to
        ``utility_default`` or regular chat endpoints.
        """
        purpose = _validate_decision_purpose(purpose, caller="resolve_decision_route")
        try:
            route_row = await self.db.fetchone(
                """
                SELECT purpose, provider_id, provider_key_id, model_id,
                       fallback_provider_id, fallback_provider_key_id, fallback_model_id,
                       params_json
                FROM model_routes
                WHERE purpose = ?
                """,
                (purpose,),
            )
        except sqlite3.OperationalError as exc:
            if "no such column" in str(exc).lower():
                route_row = await self.db.fetchone(
                    "SELECT purpose, provider_id, provider_key_id, model_id, params_json FROM model_routes WHERE purpose = ?",
                    (purpose,),
                )
            else:
                raise

        if route_row is None:
            logger.info(
                "Decision route '%s' not found in model_routes; skipping decision model (no utility_default fallback)",
                purpose,
            )
            return None

        provider_id = str(route_row["provider_id"] or "").strip() or None
        provider_key_id = str(route_row["provider_key_id"] or "").strip() or None
        model_id = str(route_row["model_id"] or "").strip() or None
        route_params = _parse_json_dict(route_row["params_json"])

        if not provider_id or not model_id:
            logger.info(
                "Decision route '%s' is unconfigured (provider_id=%r, model_id=%r); "
                "skipping decision model (no utility_default fallback)",
                purpose,
                provider_id,
                model_id,
            )
            return None

        prov_row = await self.db.fetchone("SELECT * FROM providers WHERE id = ?", (provider_id,))
        if prov_row is None:
            logger.info(
                "Decision route '%s' references missing provider '%s'; skipping decision model",
                purpose,
                provider_id,
            )
            return None
        if not prov_row["enabled"]:
            logger.info(
                "Decision route '%s' provider '%s' (%s) is disabled; skipping decision model",
                purpose,
                provider_id,
                prov_row["name"],
            )
            return None

        raw_protocol = str(prov_row["protocol"] or "").strip()
        effective_protocol = infer_decision_protocol_for_model(raw_protocol, model_id)
        if effective_protocol is None:
            logger.info(
                "Decision route '%s' is bound to non-decision protocol/model "
                "(protocol='%s', model='%s', provider='%s'); "
                "skipping decision model (no utility_default fallback)",
                purpose,
                raw_protocol,
                model_id,
                provider_id,
            )
            return None

        if effective_protocol != raw_protocol:
            logger.debug(
                "Decision route '%s' auto-routed provider '%s' (%s -> %s) for model '%s'",
                purpose,
                provider_id,
                raw_protocol,
                effective_protocol,
                model_id,
            )

        primary = await self._build_target_entry(
            prov_row,
            model_id=model_id,
            purpose=purpose,
            requested_key_id=provider_key_id,
            effective_protocol=effective_protocol,
        )
        if primary is None:
            return None

        # Optional fallback route: must ALSO be enabled and resolve to a valid decision wire protocol.
        fallback_entry: dict[str, Any] | None = None
        row_keys = set(route_row.keys()) if hasattr(route_row, "keys") else set()
        fb_pid = (
            str(route_row["fallback_provider_id"] or "").strip() or None
            if "fallback_provider_id" in row_keys
            else None
        )
        fb_pkid = (
            str(route_row["fallback_provider_key_id"] or "").strip() or None
            if "fallback_provider_key_id" in row_keys
            else None
        )
        fb_mid = (
            str(route_row["fallback_model_id"] or "").strip() or None
            if "fallback_model_id" in row_keys
            else None
        )

        if bool(fb_pid) != bool(fb_mid):
            logger.info(
                "Decision route '%s' has incomplete fallback config (provider_id=%r, model_id=%r); ignoring fallback",
                purpose,
                fb_pid,
                fb_mid,
            )
        elif fb_pid and fb_mid:
            fb_prov_row = await self.db.fetchone("SELECT * FROM providers WHERE id = ?", (fb_pid,))
            if fb_prov_row is None or not fb_prov_row["enabled"]:
                logger.info(
                    "Decision route '%s' fallback provider '%s' is missing or disabled; ignoring fallback",
                    purpose,
                    fb_pid,
                )
            else:
                fb_raw_protocol = str(fb_prov_row["protocol"] or "").strip()
                fb_effective_protocol = infer_decision_protocol_for_model(fb_raw_protocol, fb_mid)
                if fb_effective_protocol is None:
                    logger.info(
                        "Decision route '%s' fallback provider '%s' uses non-decision protocol/model "
                        "(protocol='%s', model='%s'); ignoring fallback",
                        purpose,
                        fb_pid,
                        fb_raw_protocol,
                        fb_mid,
                    )
                else:
                    if fb_effective_protocol != fb_raw_protocol:
                        logger.debug(
                            "Decision route '%s' fallback auto-routed provider '%s' (%s -> %s) for model '%s'",
                            purpose,
                            fb_pid,
                            fb_raw_protocol,
                            fb_effective_protocol,
                            fb_mid,
                        )
                    candidate_fb = await self._build_target_entry(
                        fb_prov_row,
                        model_id=fb_mid,
                        purpose=f"{purpose}:fallback",
                        requested_key_id=fb_pkid,
                        effective_protocol=fb_effective_protocol,
                    )
                    if candidate_fb is not None:
                        primary_triple = (
                            primary["provider_id"],
                            primary["provider_key_id"],
                            primary["model_id"],
                        )
                        fb_triple = (
                            candidate_fb["provider_id"],
                            candidate_fb["provider_key_id"],
                            candidate_fb["model_id"],
                        )
                        if primary_triple == fb_triple:
                            logger.info(
                                "Decision route '%s' fallback matches primary target %s; ignoring fallback",
                                purpose,
                                fb_triple,
                            )
                        else:
                            fallback_entry = candidate_fb

        return {
            "purpose": purpose,
            **primary,
            "params": route_params,
            "fallback": fallback_entry,
        }

    @staticmethod
    def _build_decision_request(
        target: dict[str, Any],
        *,
        state: str,
        wire_questions: dict[str, dict[str, Any]],
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        protocol = str(target["protocol"])
        base_url = str(target["base_url"])
        model_id = str(target["model_id"])
        api_key = target.get("api_key")

        url = build_decision_endpoint_url(protocol, base_url)
        headers: dict[str, str] = {"Content-Type": "application/json"}
        for hk, hv in (target.get("extra_headers") or {}).items():
            headers[str(hk)] = str(hv)

        if protocol == "decision_systemone":
            if api_key and not any(k.lower() == "authorization" for k in headers):
                headers["Authorization"] = f"Bearer {api_key}"
            body: dict[str, Any] = {
                "model": model_id,
                "state": state,
                "questions": wire_questions,
            }
            return url, headers, body

        if protocol == "decision_gemini":
            clean_model = model_id[len("models/") :] if model_id.startswith("models/") else model_id
            if api_key and not any(k.lower() == "x-goog-api-key" for k in headers):
                headers["x-goog-api-key"] = api_key
            body = {
                "model": clean_model,
                "input": state,
                "questions": wire_questions,
            }
            return url, headers, body

        raise AppError(
            "ERR_UNSUPPORTED_PROTOCOL",
            f"不支持的决策协议: {protocol}",
            status_code=400,
            detail={"protocol": protocol},
        )

    async def _record_trace_safe(
        self,
        *,
        trace_id: str,
        purpose: str,
        provider_id: str,
        model_id: str,
        manifest: dict[str, Any],
        wire_request: dict[str, Any],
        response_meta: dict[str, Any],
        status: str,
    ) -> str:
        try:
            return await self.wire_inspector.record_trace(
                trace_id=trace_id,
                purpose=purpose,
                character_id=None,
                provider_id=provider_id,
                model_id=model_id,
                manifest=manifest,
                wire_request=wire_request,
                response_meta=response_meta,
                status=status,
            )
        except Exception as exc:
            logger.warning(
                "Failed to persist decision trace (trace_id=%s, purpose=%s, status=%s): %s",
                trace_id,
                purpose,
                status,
                _redact_diagnostic_text(exc),
            )
            return trace_id

    @staticmethod
    def _is_fallback_eligible(exc: AppError) -> bool:
        """Network errors, timeouts, and 5xx HTTP responses trigger fallback; 4xx never retries."""
        if exc.code == "ERR_DECISION_NETWORK":
            return True
        if exc.code == "ERR_DECISION_UPSTREAM_HTTP":
            detail = exc.detail if isinstance(exc.detail, dict) else {}
            raw_status = detail.get("upstream_status")
            try:
                status_int = int(raw_status) if raw_status is not None else exc.status_code
            except (TypeError, ValueError):
                return False
            return status_int >= 500
        return False

    async def _execute_single_attempt(
        self,
        *,
        purpose: str,
        target: dict[str, Any],
        state: str,
        wire_questions: dict[str, dict[str, Any]],
        expected_questions: dict[str, Any],
        eff_timeout: float,
        cancel_event: asyncio.Event | None,
        base_manifest: dict[str, Any],
        trace_id: str,
        extra_meta: dict[str, Any],
    ) -> DecisionResult:
        protocol = str(target["protocol"])
        provider_protocol = str(target.get("provider_protocol") or protocol)
        provider_id = str(target["provider_id"])
        model_id = str(target["model_id"])
        req_timeout = _build_decision_timeout(eff_timeout)
        url, headers, body = self._build_decision_request(
            target,
            state=state,
            wire_questions=wire_questions,
        )
        req_secrets = _collect_request_secrets(
            api_key=target.get("api_key"),
            headers=headers,
            url=url,
        )
        wire_request = {
            "url": redact_url_secrets(url),
            "method": "POST",
            "protocol": protocol,
            "headers": redact_headers(headers),
            "body": body,
        }
        trace_manifest = {
            **base_manifest,
            "mode": "decision",
            "protocol": protocol,
            "question_ids": list(wire_questions.keys()),
        }
        if provider_protocol != protocol:
            trace_manifest["provider_protocol"] = provider_protocol

        start = time.monotonic()
        try:
            resp = await self._post_json_cancellable(
                url,
                headers=headers,
                body=body,
                req_timeout=req_timeout,
                cancel_event=cancel_event,
            )
        except asyncio.CancelledError:
            latency_ms = int((time.monotonic() - start) * 1000)
            await self._record_trace_safe(
                trace_id=trace_id,
                purpose=purpose,
                provider_id=provider_id,
                model_id=model_id,
                manifest=trace_manifest,
                wire_request=wire_request,
                response_meta={
                    **extra_meta,
                    "protocol": protocol,
                    "latency_ms": latency_ms,
                    "reason": "cancelled",
                },
                status="aborted",
            )
            raise
        except httpx.TimeoutException as exc:
            latency_ms = int((time.monotonic() - start) * 1000)
            err = AppError(
                "ERR_DECISION_NETWORK",
                f"决策模型请求超时（{eff_timeout:g}s，{type(exc).__name__}）",
                status_code=504,
                detail={
                    "purpose": purpose,
                    "provider_id": provider_id,
                    "model_id": model_id,
                    "protocol": protocol,
                    "error_type": type(exc).__name__,
                    "trace_id": trace_id,
                },
            )
            await self._record_trace_safe(
                trace_id=trace_id,
                purpose=purpose,
                provider_id=provider_id,
                model_id=model_id,
                manifest=trace_manifest,
                wire_request=wire_request,
                response_meta={
                    **extra_meta,
                    "protocol": protocol,
                    "latency_ms": latency_ms,
                    "error_code": err.code,
                    "error_type": type(exc).__name__,
                    "error": err.message,
                },
                status="error",
            )
            raise err from exc
        except httpx.HTTPError as exc:
            latency_ms = int((time.monotonic() - start) * 1000)
            err_text = _redact_diagnostic_text(exc, secrets_to_redact=req_secrets)
            err = AppError(
                "ERR_DECISION_NETWORK",
                f"决策模型网络请求失败（{type(exc).__name__}）: {err_text}",
                status_code=502,
                detail={
                    "purpose": purpose,
                    "provider_id": provider_id,
                    "model_id": model_id,
                    "protocol": protocol,
                    "error_type": type(exc).__name__,
                    "trace_id": trace_id,
                },
            )
            await self._record_trace_safe(
                trace_id=trace_id,
                purpose=purpose,
                provider_id=provider_id,
                model_id=model_id,
                manifest=trace_manifest,
                wire_request=wire_request,
                response_meta={
                    **extra_meta,
                    "protocol": protocol,
                    "latency_ms": latency_ms,
                    "error_code": err.code,
                    "error_type": type(exc).__name__,
                    "error": _redact_diagnostic_text(err.message, secrets_to_redact=req_secrets),
                },
                status="error",
            )
            raise err from exc

        latency_ms = int((time.monotonic() - start) * 1000)
        if resp.status_code != 200:
            detail_text = _extract_http_error_detail(resp, secrets_to_redact=req_secrets)
            err_msg = (
                f"决策模型上游返回 HTTP {resp.status_code}: {detail_text}"
                if detail_text
                else f"决策模型上游返回 HTTP {resp.status_code}"
            )
            err_msg = _redact_diagnostic_text(err_msg, limit=300, secrets_to_redact=req_secrets)
            mapped_status = (
                resp.status_code
                if resp.status_code in (400, 401, 403, 404, 422, 429)
                else 502
            )
            err = AppError(
                "ERR_DECISION_UPSTREAM_HTTP",
                err_msg,
                status_code=mapped_status,
                detail={
                    "purpose": purpose,
                    "provider_id": provider_id,
                    "model_id": model_id,
                    "protocol": protocol,
                    "upstream_status": resp.status_code,
                    "trace_id": trace_id,
                },
            )
            await self._record_trace_safe(
                trace_id=trace_id,
                purpose=purpose,
                provider_id=provider_id,
                model_id=model_id,
                manifest=trace_manifest,
                wire_request=wire_request,
                response_meta={
                    **extra_meta,
                    "protocol": protocol,
                    "status_code": resp.status_code,
                    "latency_ms": latency_ms,
                    "error_code": err.code,
                    "error": err_msg,
                },
                status="error",
            )
            raise err

        try:
            payload = resp.json()
        except Exception as exc:
            err = AppError(
                "ERR_DECISION_PARSE_ERROR",
                "决策模型上游返回 200 但响应不是合法 JSON",
                status_code=502,
                detail={
                    "purpose": purpose,
                    "provider_id": provider_id,
                    "model_id": model_id,
                    "protocol": protocol,
                    "trace_id": trace_id,
                },
            )
            await self._record_trace_safe(
                trace_id=trace_id,
                purpose=purpose,
                provider_id=provider_id,
                model_id=model_id,
                manifest=trace_manifest,
                wire_request=wire_request,
                response_meta={
                    **extra_meta,
                    "protocol": protocol,
                    "status_code": 200,
                    "latency_ms": latency_ms,
                    "error_code": err.code,
                    "error": err.message,
                },
                status="error",
            )
            raise err from exc

        try:
            answers, usage = parse_decision_response(
                payload,
                expected_questions,
                secrets_to_redact=req_secrets,
            )
        except AppError as exc:
            safe_parse_err = _redact_diagnostic_text(
                exc.message, limit=300, secrets_to_redact=req_secrets
            )
            exc.message = safe_parse_err
            await self._record_trace_safe(
                trace_id=trace_id,
                purpose=purpose,
                provider_id=provider_id,
                model_id=model_id,
                manifest=trace_manifest,
                wire_request=wire_request,
                response_meta={
                    **extra_meta,
                    "protocol": protocol,
                    "status_code": 200,
                    "latency_ms": latency_ms,
                    "error_code": exc.code,
                    "error": safe_parse_err,
                },
                status="error",
            )
            raise

        await self._record_trace_safe(
            trace_id=trace_id,
            purpose=purpose,
            provider_id=provider_id,
            model_id=model_id,
            manifest=trace_manifest,
            wire_request=wire_request,
            response_meta={
                **extra_meta,
                "protocol": protocol,
                "status_code": 200,
                "latency_ms": latency_ms,
                "usage": usage,
                "answers": _summarize_answers_for_trace(answers),
            },
            status="ok",
        )
        return DecisionResult(
            answers=answers,
            model_id=model_id,
            provider_id=provider_id,
            protocol=protocol,
            trace_id=trace_id,
            usage=usage,
            latency_ms=latency_ms,
        )

    @staticmethod
    def _resolve_effective_timeout(timeout_s: float, route_params: dict[str, Any]) -> float:
        eff_timeout = max(0.5, float(timeout_s))
        if timeout_s == DEFAULT_DECISION_TIMEOUT_S and "timeout_s" in route_params:
            raw_param = route_params.get("timeout_s")
            if raw_param is not None and not isinstance(raw_param, bool):
                try:
                    parsed = float(raw_param)
                    if math.isfinite(parsed) and parsed > 0:
                        eff_timeout = max(0.5, min(60.0, parsed))
                except (TypeError, ValueError):
                    pass
        return eff_timeout

    async def decide(
        self,
        *,
        purpose: str,
        state: str,
        questions: dict[str, DecisionQuestion | dict[str, Any]],
        timeout_s: float = DEFAULT_DECISION_TIMEOUT_S,
        cancel_event: asyncio.Event | None = None,
        manifest: dict[str, Any] | None = None,
        allow_fallback: bool = True,
    ) -> DecisionResult:
        """Execute a structured decision query against the configured decision model route."""
        purpose = _validate_decision_purpose(purpose, caller="decide")
        if cancel_event is not None and cancel_event.is_set():
            raise asyncio.CancelledError("Decision call cancelled before start")

        wire_questions = _serialize_questions(questions)
        route = await self.resolve_decision_route(purpose)
        if route is None:
            raise AppError(
                "ERR_DECISION_ROUTE_UNCONFIGURED",
                f"决策模型路由 '{purpose}' 未配置有效的决策协议供应商",
                status_code=400,
                detail={"purpose": purpose},
            )

        eff_timeout = self._resolve_effective_timeout(timeout_s, route.get("params") or {})
        base_manifest = dict(manifest) if isinstance(manifest, dict) else {}
        primary_trace_id = f"tr_{uuid.uuid4().hex[:16]}"

        try:
            return await self._execute_single_attempt(
                purpose=purpose,
                target=route,
                state=state,
                wire_questions=wire_questions,
                expected_questions=questions,
                eff_timeout=eff_timeout,
                cancel_event=cancel_event,
                base_manifest=base_manifest,
                trace_id=primary_trace_id,
                extra_meta={"attempt_role": "primary"},
            )
        except AppError as primary_exc:
            fallback_target = route.get("fallback") if allow_fallback else None
            if fallback_target is None or not self._is_fallback_eligible(primary_exc):
                raise
            if cancel_event is not None and cancel_event.is_set():
                raise asyncio.CancelledError("Decision call cancelled before fallback")

            logger.warning(
                "Decision primary route failed for purpose='%s' (provider=%s, model=%s, code=%s); "
                "switching once to fallback (provider=%s, model=%s)",
                purpose,
                route["provider_id"],
                route["model_id"],
                primary_exc.code,
                fallback_target["provider_id"],
                fallback_target["model_id"],
            )
            fallback_trace_id = f"tr_{uuid.uuid4().hex[:16]}"
            try:
                return await self._execute_single_attempt(
                    purpose=purpose,
                    target=fallback_target,
                    state=state,
                    wire_questions=wire_questions,
                    expected_questions=questions,
                    eff_timeout=eff_timeout,
                    cancel_event=cancel_event,
                    base_manifest=base_manifest,
                    trace_id=fallback_trace_id,
                    extra_meta={
                        "attempt_role": "fallback",
                        "fallback_used": True,
                        "fallback_from_trace_id": primary_trace_id,
                        "primary_provider_id": route["provider_id"],
                        "primary_model_id": route["model_id"],
                        "primary_error_code": primary_exc.code,
                    },
                )
            except AppError as fb_exc:
                detail = dict(fb_exc.detail) if isinstance(fb_exc.detail, dict) else {}
                detail.setdefault("fallback_used", True)
                detail.setdefault("fallback_from_trace_id", primary_trace_id)
                detail.setdefault("primary_error_code", primary_exc.code)
                fb_exc.detail = detail
                raise

    async def _resolve_test_target(
        self,
        *,
        provider_id: str | None,
        model_id: str | None,
        provider_key_id: str | None,
        purpose: str | None,
    ) -> tuple[dict[str, Any] | None, str | None, int | None, dict[str, Any]]:
        """Resolve `(target_dict, error_message, error_status_code, meta)` for ``test_decision``."""
        clean_pid = str(provider_id).strip() if provider_id is not None and str(provider_id).strip() else None
        clean_mid = str(model_id).strip() if model_id is not None and str(model_id).strip() else None
        clean_kid = (
            str(provider_key_id).strip()
            if provider_key_id is not None and str(provider_key_id).strip()
            else None
        )

        if purpose and (clean_pid is None or clean_mid is None):
            route_row = await self.db.fetchone(
                "SELECT provider_id, provider_key_id, model_id FROM model_routes WHERE purpose = ?",
                (purpose,),
            )
            saved_pid = (
                str(route_row["provider_id"]).strip()
                if route_row is not None and route_row["provider_id"]
                else None
            )
            saved_kid = (
                str(route_row["provider_key_id"]).strip()
                if route_row is not None and route_row["provider_key_id"]
                else None
            )
            saved_mid = (
                str(route_row["model_id"]).strip()
                if route_row is not None and route_row["model_id"]
                else None
            )
            eff_pid = clean_pid if clean_pid is not None else saved_pid
            if clean_pid is not None and clean_pid != saved_pid:
                eff_kid = clean_kid
                eff_mid = clean_mid
            else:
                eff_kid = clean_kid if (clean_pid is not None or clean_kid is not None) else saved_kid
                eff_mid = clean_mid if clean_mid is not None else saved_mid
            clean_pid, clean_kid, clean_mid = eff_pid, eff_kid, eff_mid

        meta: dict[str, Any] = {
            "provider_id": clean_pid,
            "key_id": clean_kid,
            "model_id": clean_mid,
            "protocol": None,
        }
        if not clean_pid:
            return None, "尚未选择决策供应商", None, meta
        if not clean_mid:
            return None, "模型 ID 不能为空", None, meta

        prov_row = await self.db.fetchone("SELECT * FROM providers WHERE id = ?", (clean_pid,))
        if prov_row is None:
            return None, f"供应商 '{clean_pid}' 不存在", 404, meta

        raw_protocol = str(prov_row["protocol"] or "").strip()
        effective_protocol = infer_decision_protocol_for_model(raw_protocol, clean_mid)
        if effective_protocol is None:
            meta["protocol"] = raw_protocol
            meta["error_code"] = "ERR_PROTOCOL_PURPOSE_MISMATCH"
            logger.info(
                "DecisionClient.test_decision rejected incompatible protocol/model "
                "(provider_id=%s, protocol=%s, model_id=%s)",
                clean_pid,
                raw_protocol,
                clean_mid,
            )
            if raw_protocol == "gemini_native":
                err_msg = (
                    f"模型 '{clean_mid}' 不是可识别的 Gemini 决策模型（协议 '{raw_protocol}' 不支持决策连通测试），"
                    "请改用 gemini-decision-* 模型名，或新建专用决策协议供应商"
                )
            elif raw_protocol in _GENERIC_OPENAI_DECISION_COMPAT_PROTOCOLS:
                err_msg = (
                    f"模型 '{clean_mid}' 不是可识别的决策模型（协议 '{raw_protocol}' 下普通对话模型不支持决策连通测试），"
                    "请改用 gemini-decision-* / jev-* / Decider-* 决策模型名，或新建专用决策协议供应商"
                )
            else:
                err_msg = f"协议 '{raw_protocol}' 不支持决策连通测试"
            return None, err_msg, None, meta

        meta["protocol"] = effective_protocol

        api_key: str | None = None
        effective_key_id: str | None = clean_kid
        if clean_kid is not None:
            key_row = await self.db.fetchone(
                "SELECT id, name, api_key_enc, enabled FROM provider_keys WHERE id = ? AND provider_id = ?",
                (clean_kid, clean_pid),
            )
            if key_row is None:
                return None, f"供应商下不存在 Key 分组 '{clean_kid}'", 404, meta
            if not key_row["enabled"]:
                return None, f"Key 分组 '{key_row['name']}' 已禁用，请先启用后再测试", None, meta
            if key_row["api_key_enc"]:
                try:
                    api_key = self._get_secrets().decrypt(key_row["api_key_enc"])
                except Exception:
                    return None, f"Key 分组 '{key_row['name']}' 的 API Key 解密失败", None, meta
        else:
            resolved = await resolve_provider_key(
                self.db,
                self._get_secrets(),
                prov_row,
                purpose=purpose or "decision_test",
                model_id=clean_mid,
                strict=False,
            )
            if resolved is None:
                return None, "供应商 API Key 解密失败或密钥不可用", None, meta
            api_key = resolved.api_key
            effective_key_id = resolved.provider_key_id

        meta["key_id"] = effective_key_id
        target: dict[str, Any] = {
            "provider_id": str(prov_row["id"]),
            "provider_name": str(prov_row["name"]),
            "protocol": effective_protocol,
            "provider_protocol": raw_protocol,
            "base_url": str(prov_row["base_url"] or "").strip().rstrip("/"),
            "api_key": api_key,
            "provider_key_id": effective_key_id,
            "extra_headers": _parse_json_dict(prov_row["extra_headers_json"]),
            "model_id": clean_mid,
        }
        return target, None, None, meta

    async def test_decision(
        self,
        *,
        provider_id: str | None = None,
        model_id: str | None = None,
        provider_key_id: str | None = None,
        purpose: str | None = None,
        timeout_s: float = 12.0,
    ) -> dict[str, Any]:
        """Pure connectivity check for decision protocols (1 ``noul`` + 1 ``choice`` probe).

        Never mutates DB, never records wire traces. When ``purpose`` is supplied, it must be
        in ``DECISION_PURPOSES`` (else raises ``ERR_PROTOCOL_PURPOSE_MISMATCH``). Returns a
        structured dictionary aligned with ``api/providers.py``'s unified model test result shape.
        """
        validated_purpose: str | None = (
            _validate_decision_purpose(purpose, caller="test_decision")
            if purpose is not None
            else None
        )
        result: dict[str, Any] = {
            "ok": False,
            "mode": "decision",
            "protocol": None,
            "provider_id": provider_id,
            "key_id": provider_key_id,
            "model_id": model_id,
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

        target, err_msg, err_status, meta = await self._resolve_test_target(
            provider_id=provider_id,
            model_id=model_id,
            provider_key_id=provider_key_id,
            purpose=validated_purpose,
        )
        result.update(
            protocol=meta.get("protocol"),
            provider_id=meta.get("provider_id"),
            key_id=meta.get("key_id"),
            model_id=meta.get("model_id"),
        )
        if target is None:
            result.update(error=err_msg, status_code=err_status)
            if meta.get("error_code"):
                result["error_code"] = meta["error_code"]
            return result

        wire_questions = _serialize_questions(_DECISION_TEST_QUESTIONS)
        base_secrets = _collect_request_secrets(
            api_key=target.get("api_key"),
            headers=target.get("extra_headers"),
            url=target.get("base_url"),
        )
        try:
            url, headers, body = self._build_decision_request(
                target,
                state=_DECISION_TEST_STATE,
                wire_questions=wire_questions,
            )
        except AppError as exc:
            result["error"] = _redact_diagnostic_text(
                exc.message, limit=300, secrets_to_redact=base_secrets
            )
            return result

        req_secrets = _collect_request_secrets(
            api_key=target.get("api_key"),
            headers=headers,
            url=url,
        )
        result["endpoint_url"] = redact_url_secrets(url)
        eff_timeout = max(1.0, float(timeout_s))
        req_timeout = _build_decision_timeout(eff_timeout)
        start = time.monotonic()

        try:
            resp = await self._post_json(
                url,
                headers=headers,
                body=body,
                req_timeout=req_timeout,
            )
        except httpx.TimeoutException as exc:
            result.update(
                latency_ms=int((time.monotonic() - start) * 1000),
                error=f"请求超时（{eff_timeout:g}s，{type(exc).__name__}）",
            )
            return result
        except Exception as exc:
            result.update(
                latency_ms=int((time.monotonic() - start) * 1000),
                error=(
                    f"请求失败（{type(exc).__name__}）: "
                    f"{_redact_diagnostic_text(exc, secrets_to_redact=req_secrets)}"
                ),
            )
            return result

        latency_ms = int((time.monotonic() - start) * 1000)
        result.update(latency_ms=latency_ms, status_code=resp.status_code)
        if resp.status_code != 200:
            detail = _extract_http_error_detail(resp, secrets_to_redact=req_secrets)
            raw_err = (
                f"上游返回 HTTP {resp.status_code}: {detail}"
                if detail
                else f"上游返回 HTTP {resp.status_code}"
            )
            result["error"] = _redact_diagnostic_text(
                raw_err, limit=300, secrets_to_redact=req_secrets
            )
            return result

        try:
            payload: Any = resp.json()
        except Exception:
            result["error"] = "上游返回 200 但响应不是合法 JSON"
            return result

        try:
            answers, _usage = parse_decision_response(
                payload,
                _DECISION_TEST_QUESTIONS,
                secrets_to_redact=req_secrets,
            )
        except AppError as exc:
            result["error"] = _redact_diagnostic_text(
                exc.message, limit=300, secrets_to_redact=req_secrets
            )
            return result

        preview = _format_decision_test_preview(answers)
        result.update(
            ok=True,
            reply_preview=preview,
            message=f"已连通 · {latency_ms} ms（{preview}）",
        )
        return result
