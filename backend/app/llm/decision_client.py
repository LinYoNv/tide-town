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
from app.llm.route_registry import DECISION_PURPOSES
from app.llm.wire_inspector import WireInspector

logger = logging.getLogger(__name__)

DECISION_PROTOCOLS: frozenset[str] = frozenset({"decision_systemone", "decision_gemini"})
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
DECISION_ROUTE_MIN_TIMEOUT_S: float = 1.0
DECISION_ROUTE_MAX_TIMEOUT_S: float = 30.0
DECISION_FALLBACK_MIN_TIMEOUT_S: float = 1.5
DECISION_MAX_CONCURRENT_REQUESTS: int = 12
DECISION_CIRCUIT_FAILURE_THRESHOLD: int = 3
DECISION_CIRCUIT_COOLDOWN_S: float = 30.0
DECISION_TRANSIENT_RETRY_DELAY_S: float = 0.12
DECISION_TRANSIENT_RETRY_MIN_REMAINING_S: float = 1.5
DECISION_TRACE_PERSIST_MAX_TIMEOUT_S: float = 0.25
DECISION_TRACE_PERSIST_MIN_REMAINING_S: float = 0.05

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
    primary_partial_answers: dict[str, Any] | None = None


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


def _safe_parse_json_int(raw: str) -> int | float:
    """Decode JSON integers safely without triggering Python's int_max_str_digits limit."""
    stripped = raw.lstrip("-")
    if len(stripped) > 300:
        return float("-inf") if raw.startswith("-") else float("inf")
    return int(raw)


def _decode_decision_response_json(resp: httpx.Response) -> Any:
    """Decode an upstream HTTP JSON response safely for arbitrarily large integers."""
    raw_text = getattr(resp, "text", None)
    if isinstance(raw_text, str):
        return json.loads(raw_text, parse_int=_safe_parse_json_int)
    return resp.json()


def _skip_json_ws(text: str, pos: int) -> int:
    """Advance ``pos`` past JSON whitespace characters."""
    n = len(text)
    while pos < n and text[pos] in (" ", "\t", "\r", "\n"):
        pos += 1
    return pos


def _scan_json_string_end(text: str, start_quote: int) -> tuple[int, bool]:
    """Scan linearly from opening ``"`` to index past closing ``"``, honoring JSON escapes."""
    n = len(text)
    pos = start_quote + 1
    while pos < n:
        ch = text[pos]
        if ch == "\\":
            pos += 2
            continue
        if ch == '"':
            return pos + 1, True
        pos += 1
    return n, False


def _decode_json_string_slice(text: str, start_quote: int, end_pos: int, closed: bool) -> str:
    """Decode a scanned JSON string slice (supports strings truncated right at EOF)."""
    raw_slice = text[start_quote:end_pos]
    try:
        candidate = raw_slice if closed else f'{raw_slice}"'
        decoded = json.loads(candidate)
        if isinstance(decoded, str):
            return decoded
    except Exception:
        pass
    return text[start_quote + 1 : end_pos - 1] if closed else text[start_quote + 1 : end_pos]


def _skip_json_value(text: str, pos: int) -> int:
    """Skip one JSON value (string, nested object/array, or arbitrary-length primitive) in O(L)."""
    n = len(text)
    if pos >= n:
        return n
    ch = text[pos]
    if ch == '"':
        end_pos, _ = _scan_json_string_end(text, pos)
        return end_pos
    if ch in ("{", "["):
        depth = 0
        while pos < n:
            cur = text[pos]
            if cur == '"':
                pos, _ = _scan_json_string_end(text, pos)
                continue
            if cur in ("{", "["):
                depth += 1
            elif cur in ("}", "]"):
                depth -= 1
                if depth <= 0:
                    return pos + 1
            pos += 1
        return n
    while pos < n and text[pos] not in (",", "}", "]", " ", "\t", "\r", "\n"):
        pos += 1
    return pos


def _find_object_key_open_brace(text: str, obj_open_pos: int, target_key: str) -> int | None:
    """Locate the opening ``{`` of direct key ``target_key`` inside the object at ``obj_open_pos``."""
    n = len(text)
    pos = obj_open_pos + 1
    while pos < n:
        pos = _skip_json_ws(text, pos)
        if pos >= n or text[pos] == "}":
            return None
        if text[pos] == ",":
            pos += 1
            continue
        if text[pos] != '"':
            nxt = _skip_json_value(text, pos)
            pos = nxt if nxt > pos else pos + 1
            continue
        key_end, key_closed = _scan_json_string_end(text, pos)
        if not key_closed:
            return None
        key = _decode_json_string_slice(text, pos, key_end, True)
        pos = _skip_json_ws(text, key_end)
        if pos >= n or text[pos] != ":":
            return None
        pos = _skip_json_ws(text, pos + 1)
        if pos >= n:
            return None
        if key == target_key and text[pos] == "{":
            return pos
        nxt = _skip_json_value(text, pos)
        pos = nxt if nxt > pos else pos + 1
    return None


def _scan_should_send_object_for_drop(text: str, obj_open_pos: int) -> bool:
    """Scan direct keys (rel_depth == 1) of a ``should_send`` object for ``choice == "drop"``."""
    n = len(text)
    pos = obj_open_pos + 1
    while pos < n:
        pos = _skip_json_ws(text, pos)
        if pos >= n or text[pos] == "}":
            return False
        if text[pos] == ",":
            pos += 1
            continue
        if text[pos] != '"':
            nxt = _skip_json_value(text, pos)
            pos = nxt if nxt > pos else pos + 1
            continue
        key_end, key_closed = _scan_json_string_end(text, pos)
        if not key_closed:
            return False
        key = _decode_json_string_slice(text, pos, key_end, True)
        pos = _skip_json_ws(text, key_end)
        if pos >= n or text[pos] != ":":
            return False
        pos = _skip_json_ws(text, pos + 1)
        if pos >= n:
            return False
        if key == "choice" and text[pos] == '"':
            val_end, val_closed = _scan_json_string_end(text, pos)
            val_str = _decode_json_string_slice(text, pos, val_end, val_closed)
            if val_str.strip().lower() == "drop":
                return True
            pos = val_end
            continue
        nxt = _skip_json_value(text, pos)
        pos = nxt if nxt > pos else pos + 1
    return False


def _extract_truncated_raw_drop_partial(
    raw_text: Any,
    expected_questions: Mapping[str, Any] | None,
) -> dict[str, dict[str, Any]]:
    """Recover an explicit ``should_send=drop`` signal from truncated/unparseable JSON via O(N) scan."""
    if not isinstance(raw_text, str) or not raw_text:
        return {}
    if not isinstance(expected_questions, Mapping) or "should_send" not in expected_questions:
        return {}
    allowed_choices = _expected_question_criteria(expected_questions.get("should_send"))
    if allowed_choices is not None and not any(c.casefold() == "drop" for c in allowed_choices):
        return {}
    text = raw_text[1:] if raw_text.startswith("\ufeff") else raw_text
    pos = _skip_json_ws(text, 0)
    if pos >= len(text) or text[pos] != "{":
        return {}
    answers_open = _find_object_key_open_brace(text, pos, "answers")
    if answers_open is not None:
        should_send_open = _find_object_key_open_brace(text, answers_open, "should_send")
    else:
        should_send_open = _find_object_key_open_brace(text, pos, "should_send")
    if should_send_open is not None and _scan_should_send_object_for_drop(text, should_send_open):
        return {"should_send": {"type": "choice", "choice": "drop"}}
    return {}


def _extract_http_error_detail(
    resp: httpx.Response,
    limit: int = 240,
    *,
    secrets_to_redact: Iterable[str] = (),
) -> str:
    """Extract a concise redacted error detail snippet from an HTTP error response."""
    try:
        data: Any = _decode_decision_response_json(resp)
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
        while True:
            stripped = False
            for suffix in ("/chat/completions", "/responses"):
                if path.endswith(suffix):
                    path = path[: -len(suffix)].rstrip("/")
                    stripped = True
                    break
            if not stripped:
                break
        if not path.endswith("/systemone"):
            path = f"{path}/systemone"
        return urlunsplit((parts.scheme, parts.netloc, path, parts.query, parts.fragment))

    # decision_gemini
    if path.endswith("/decisions") or path.endswith("/decisions:create"):
        return urlunsplit((parts.scheme, parts.netloc, path, parts.query, parts.fragment))

    # Strip trailing OpenAI-compat/chat/models segments so Gemini base URLs resolve cleanly to `/v1beta/decisions`.
    while True:
        stripped = False
        for suffix in ("/chat/completions", "/responses", "/models", "/openai"):
            if path.endswith(suffix):
                path = path[: -len(suffix)].rstrip("/")
                stripped = True
                break
        if not stripped:
            break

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
    except (TypeError, ValueError, OverflowError) as exc:
        if isinstance(exc, OverflowError):
            raise AppError(
                "ERR_DECISION_PARSE_ERROR",
                f"决策问题 '{qid}' 的 {field_name} 字段数值溢出",
                status_code=502,
                detail={"question_id": qid, "field": field_name},
            ) from exc
        try:
            raw_preview = repr(raw)
        except ValueError:
            raw_preview = f"<{type(raw).__name__}>"
        safe_val = _redact_diagnostic_text(
            raw_preview, limit=80, secrets_to_redact=secrets_to_redact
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

    Strictly retains only non-negative integer ``input_tokens``, ``output_tokens``, ``total_tokens``,
    and optional ``cached_tokens`` (only when reported by upstream); never copies unknown fields.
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
        except (TypeError, ValueError, OverflowError):
            return None

    in_tokens: int | None = None
    out_tokens: int | None = None
    total_tokens: int | None = None
    cached_tokens: int | None = None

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
        prompt_details = (
            raw_usage.get("prompt_tokens_details")
            if isinstance(raw_usage.get("prompt_tokens_details"), dict)
            else {}
        )
        input_details = (
            raw_usage.get("input_tokens_details")
            if isinstance(raw_usage.get("input_tokens_details"), dict)
            else {}
        )
        for cand in (
            raw_usage.get("cached_tokens"),
            raw_usage.get("cachedContentTokenCount"),
            prompt_details.get("cached_tokens"),
            input_details.get("cached_tokens"),
            raw_usage.get("prompt_cache_hit_tokens"),
            raw_usage.get("cache_read_input_tokens"),
        ):
            parsed = _as_int(cand)
            if parsed is not None:
                cached_tokens = parsed
                break

    if isinstance(raw_meta, dict):
        if in_tokens is None:
            in_tokens = _as_int(raw_meta.get("promptTokenCount"))
        if out_tokens is None:
            out_tokens = _as_int(raw_meta.get("candidatesTokenCount"))
        if total_tokens is None:
            total_tokens = _as_int(raw_meta.get("totalTokenCount"))
        if cached_tokens is None:
            for cand in (
                raw_meta.get("cachedContentTokenCount"),
                raw_meta.get("cached_tokens"),
            ):
                parsed = _as_int(cand)
                if parsed is not None:
                    cached_tokens = parsed
                    break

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
    if cached_tokens is not None:
        usage["cached_tokens"] = cached_tokens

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


_SAFE_PARTIAL_CHOICE_TOKENS: frozenset[str] = frozenset(
    {"send", "drop", "yes", "no", "true", "false"}
)
_SAFE_PARTIAL_QID_RE: re.Pattern[str] = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _parse_single_decision_answer(
    qid: str,
    raw_ans: Any,
    expected_spec: Any,
    *,
    secrets_to_redact: Iterable[str] = (),
) -> DecisionAnswer:
    """Strictly parse and validate one question answer from a decision response."""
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

    exp_type = _expected_question_type(expected_spec)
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

    allowed_choices = _expected_question_criteria(expected_spec)

    choice_val: str | None = None
    if raw_ans.get("choice") is not None:
        raw_choice = raw_ans["choice"]
        if isinstance(raw_choice, (dict, list)):
            raise AppError(
                "ERR_DECISION_PARSE_ERROR",
                f"决策问题 '{qid}' 的 choice 字段类型无效",
                status_code=502,
                detail={"question_id": qid, "field": "choice"},
            )
        if isinstance(raw_choice, bool):
            bool_str = "true" if raw_choice else "false"
            if allowed_choices is not None and bool_str in allowed_choices:
                logger.info(
                    "Decision choice for question '%s' coerced JSON bool %r -> %r",
                    qid,
                    raw_choice,
                    bool_str,
                )
                choice_val = bool_str
            else:
                raise AppError(
                    "ERR_DECISION_PARSE_ERROR",
                    f"决策问题 '{qid}' 的 choice 字段类型无效",
                    status_code=502,
                    detail={"question_id": qid, "field": "choice"},
                )
        else:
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
        if allowed_choices is not None and choice_val not in allowed_choices:
            cf_matches = [c for c in allowed_choices if c.casefold() == choice_val.casefold()]
            if len(cf_matches) == 1:
                canonical_choice = cf_matches[0]
                logger.info(
                    "Decision choice for question '%s' matched via case-fold: %r -> %r",
                    qid,
                    choice_val,
                    canonical_choice,
                )
                choice_val = canonical_choice
            else:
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

    return DecisionAnswer(
        type=ans_type,
        noul=noul_val,
        choice=choice_val,
        probabilities=probs_val,
        score=score_val,
        confidence=confidence_val,
    )


def _try_parse_unit_probability(raw: Any) -> float | None:
    """Best-effort parse of a finite probability in [0, 1] without raising."""
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(val) or val < -_PROB_EPSILON or val > 1.0 + _PROB_EPSILON:
        return None
    return max(0.0, min(1.0, val))


def _match_safe_partial_choice(
    raw_choice: Any,
    *,
    allowed_choices: set[str] | None,
) -> str | None:
    """Validate a choice string against ``allowed_choices`` or fixed safe tokens."""
    if not isinstance(raw_choice, str):
        return None
    choice_str = raw_choice.strip()
    if not choice_str:
        return None
    if allowed_choices is not None:
        if choice_str in allowed_choices:
            return choice_str
        cf_matches = [c for c in allowed_choices if c.casefold() == choice_str.casefold()]
        return cf_matches[0] if len(cf_matches) == 1 else None
    norm = choice_str.lower()
    return norm if norm in _SAFE_PARTIAL_CHOICE_TOKENS else None


def _filter_safe_partial_probabilities(
    raw_probs: Any,
    *,
    allowed_choices: set[str] | None,
) -> dict[str, float] | list[float] | None:
    """Best-effort extract safe allowlisted probabilities without leaking unknown keys."""
    if isinstance(raw_probs, list):
        vals: list[float] = []
        for item in raw_probs:
            p = _try_parse_unit_probability(item)
            if p is None:
                return None
            vals.append(p)
        return vals or None
    if not isinstance(raw_probs, dict):
        return None
    safe_probs: dict[str, float] = {}
    if allowed_choices is not None:
        cf_allowed: dict[str, str] = {}
        ambiguous_cf: set[str] = set()
        for c in allowed_choices:
            cf = c.casefold()
            if cf in cf_allowed and cf_allowed[cf] != c:
                ambiguous_cf.add(cf)
            else:
                cf_allowed[cf] = c
        for k, v in raw_probs.items():
            p = _try_parse_unit_probability(v)
            if p is None:
                continue
            k_str = str(k).strip()
            if k_str in allowed_choices:
                safe_probs[k_str] = p
            else:
                cf = k_str.casefold()
                if cf in cf_allowed and cf not in ambiguous_cf:
                    safe_probs.setdefault(cf_allowed[cf], p)
    else:
        for k, v in raw_probs.items():
            p = _try_parse_unit_probability(v)
            if p is None:
                continue
            k_norm = str(k).strip().lower()
            if k_norm in _SAFE_PARTIAL_CHOICE_TOKENS:
                safe_probs[k_norm] = p
    return safe_probs or None


def _extract_safe_partial_from_raw(
    raw_ans: Any,
    *,
    expected_spec: Any,
) -> dict[str, Any] | None:
    """Extract validated primary signal (choice or noul) from a raw answer dict when auxiliary fields fail.

    Ensures an explicit ``drop`` or high-risk probability is preserved even if ``confidence`` or
    ``probabilities`` fails strict validation. Never emits unvalidated free text or unknown keys.
    """
    if not isinstance(raw_ans, dict):
        return None

    exp_type = _expected_question_type(expected_spec)
    raw_type_field = raw_ans.get("type")
    raw_type = raw_type_field.strip().lower() if isinstance(raw_type_field, str) else ""
    allowed_choices = _expected_question_criteria(expected_spec)

    is_choice_q = (
        exp_type == "choice"
        or (not exp_type and raw_type == "choice")
        or (not exp_type and not raw_type and raw_ans.get("choice") is not None)
    )
    if is_choice_q:
        mapped_choice = _match_safe_partial_choice(
            raw_ans.get("choice"),
            allowed_choices=allowed_choices,
        )
        safe_probs = _filter_safe_partial_probabilities(
            raw_ans.get("probabilities"),
            allowed_choices=allowed_choices,
        )
        has_labeled_probs = isinstance(safe_probs, dict) and bool(safe_probs)
        if mapped_choice is None and not has_labeled_probs:
            return None
        item: dict[str, Any] = {"type": "choice"}
        if mapped_choice is not None:
            item["choice"] = mapped_choice
        if safe_probs is not None and (mapped_choice is not None or has_labeled_probs):
            item["probabilities"] = safe_probs
        return item

    is_noul_q = (
        exp_type == "noul"
        or (not exp_type and raw_type in ("noul", "probability"))
        or (not exp_type and not raw_type and raw_ans.get("noul") is not None)
    )
    if is_noul_q:
        noul_val = _try_parse_unit_probability(raw_ans.get("noul"))
        if noul_val is None:
            return None
        return {"type": "noul", "noul": noul_val}

    return None


def _summarize_partial_answer(
    ans: DecisionAnswer,
    *,
    allowed_choices: set[str] | None = None,
) -> dict[str, Any]:
    """Build a safe structured summary (type/choice/noul/probabilities only; zero raw text)."""
    item: dict[str, Any] = {"type": ans.type}
    if ans.type == "choice" and ans.choice is not None:
        mapped_choice = _match_safe_partial_choice(
            ans.choice,
            allowed_choices=allowed_choices,
        )
        if mapped_choice is not None:
            item["choice"] = mapped_choice
    if ans.noul is not None:
        item["noul"] = float(ans.noul)
    if ans.probabilities is not None:
        safe_probs = _filter_safe_partial_probabilities(
            ans.probabilities,
            allowed_choices=allowed_choices,
        )
        if safe_probs is not None:
            item["probabilities"] = safe_probs
    return item


def _summarize_partial_answers(
    answers: dict[str, DecisionAnswer],
    *,
    expected_map: dict[str, Any],
    raw_answers: Mapping[str, Any] | None = None,
    candidate_qids: Iterable[str] = (),
) -> dict[str, dict[str, Any]]:
    """Summarize validly parsed answers plus safe primary signals from partially invalid items."""
    summary: dict[str, dict[str, Any]] = {}
    has_expected = bool(expected_map)
    for qid, ans in answers.items():
        if not has_expected and not _SAFE_PARTIAL_QID_RE.fullmatch(qid):
            continue
        allowed_choices = _expected_question_criteria(expected_map.get(qid))
        summary[qid] = _summarize_partial_answer(ans, allowed_choices=allowed_choices)

    if isinstance(raw_answers, Mapping):
        for qid in candidate_qids:
            if qid in summary:
                continue
            if not has_expected and not _SAFE_PARTIAL_QID_RE.fullmatch(qid):
                continue
            extracted = _extract_safe_partial_from_raw(
                raw_answers.get(qid),
                expected_spec=expected_map.get(qid),
            )
            if extracted is not None:
                summary[qid] = extracted
    return summary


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
    When ``answers`` contains some valid expected items alongside missing/invalid ones, attaches a
    sanitized ``detail["partial_answers"]`` summary so callers can still detect explicit rejections.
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
    missing: list[str] = []
    if expected_map:
        expected_qids = [str(qid) for qid in expected_map]
        missing = [qid for qid in expected_qids if qid not in raw_answers]
        present_qids = [qid for qid in expected_qids if qid in raw_answers]
    else:
        present_qids = [str(qid) for qid in raw_answers]

    parsed_answers: dict[str, DecisionAnswer] = {}
    first_error: AppError | None = None
    for qid in present_qids:
        try:
            parsed_answers[qid] = _parse_single_decision_answer(
                qid,
                raw_answers.get(qid),
                expected_map.get(qid),
                secrets_to_redact=secrets_to_redact,
            )
        except AppError as exc:
            if first_error is None:
                first_error = exc

    if missing:
        partial_answers = _summarize_partial_answers(
            parsed_answers,
            expected_map=expected_map,
            raw_answers=raw_answers,
            candidate_qids=present_qids,
        )
        raise AppError(
            "ERR_DECISION_PARSE_ERROR",
            f"决策模型响应缺少预期问题答案: {', '.join(missing)}",
            status_code=502,
            detail={
                "missing_questions": missing,
                "partial_answers": partial_answers,
            },
        )

    if first_error is not None:
        partial_answers = _summarize_partial_answers(
            parsed_answers,
            expected_map=expected_map,
            raw_answers=raw_answers,
            candidate_qids=present_qids,
        )
        detail = dict(first_error.detail) if isinstance(first_error.detail, dict) else {}
        detail["partial_answers"] = partial_answers
        first_error.detail = detail
        raise first_error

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
        if ans.probabilities is not None:
            if isinstance(ans.probabilities, dict):
                item["probabilities"] = {
                    str(k): round(float(v), 4) for k, v in ans.probabilities.items()
                }
            elif isinstance(ans.probabilities, list):
                item["probabilities"] = [round(float(v), 4) for v in ans.probabilities]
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
        max_concurrent: int = DECISION_MAX_CONCURRENT_REQUESTS,
        circuit_failure_threshold: int = DECISION_CIRCUIT_FAILURE_THRESHOLD,
        circuit_cooldown_s: float = DECISION_CIRCUIT_COOLDOWN_S,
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
        self._concurrency_sem = asyncio.Semaphore(max(1, int(max_concurrent)))
        self._circuit_failure_threshold = max(1, int(circuit_failure_threshold))
        self._circuit_cooldown_s = max(0.0, float(circuit_cooldown_s))
        self._circuit_failures: dict[tuple[str, str], int] = {}
        self._circuit_open_until: dict[tuple[str, str], float] = {}
        self._circuit_probe_in_flight: set[tuple[str, str]] = set()
        self._circuit_probe_tokens: dict[tuple[str, str], object] = {}

    def reset_circuit(
        self,
        provider_id: str | None = None,
        model_id: str | None = None,
    ) -> None:
        """Reset lightweight per-(provider_id, model_id) circuit breaker state."""
        if provider_id is None:
            self._circuit_failures.clear()
            self._circuit_open_until.clear()
            self._circuit_probe_in_flight.clear()
            self._circuit_probe_tokens.clear()
            return
        clean_pid = str(provider_id).strip()
        if model_id is not None:
            key = (clean_pid, str(model_id).strip())
            self._circuit_failures.pop(key, None)
            self._circuit_open_until.pop(key, None)
            self._circuit_probe_in_flight.discard(key)
            self._circuit_probe_tokens.pop(key, None)
            return
        for key in [k for k in self._circuit_failures if k[0] == clean_pid]:
            self._circuit_failures.pop(key, None)
        for key in [k for k in self._circuit_open_until if k[0] == clean_pid]:
            self._circuit_open_until.pop(key, None)
        for key in [k for k in self._circuit_probe_in_flight if k[0] == clean_pid]:
            self._circuit_probe_in_flight.discard(key)
        for key in [k for k in self._circuit_probe_tokens if k[0] == clean_pid]:
            self._circuit_probe_tokens.pop(key, None)

    def _check_circuit_open(self, provider_id: str, model_id: str) -> float | None:
        """Read-only check: return remaining cooldown seconds if OPEN or half-open probe is in flight, else None."""
        key = (provider_id, model_id)
        if key in self._circuit_probe_in_flight:
            return 0.0
        open_until = self._circuit_open_until.get(key)
        if open_until is None:
            return None
        remaining = open_until - time.monotonic()
        if remaining > 0:
            return remaining
        return None

    def _try_acquire_circuit_slot(
        self,
        provider_id: str,
        model_id: str,
    ) -> tuple[float | None, object | None]:
        """Atomically check circuit state before HTTP send and claim the single half-open probe slot if due.

        Returns ``(retry_after_s, probe_token)``:
        - ``(retry_after_s, None)`` when blocked (OPEN cooldown or another half-open probe is already in flight).
        - ``(None, probe_token)`` when this caller owns the single half-open probe slot.
        - ``(None, None)`` when circuit is CLOSED.
        """
        key = (provider_id, model_id)
        if key in self._circuit_probe_in_flight:
            return 0.0, None
        open_until = self._circuit_open_until.get(key)
        if open_until is None:
            return None, None
        remaining = open_until - time.monotonic()
        if remaining > 0:
            return remaining, None
        # Cooldown elapsed -> allow strictly one half-open probe; another failure re-opens immediately.
        token = object()
        self._circuit_probe_in_flight.add(key)
        self._circuit_probe_tokens[key] = token
        self._circuit_failures[key] = max(0, self._circuit_failure_threshold - 1)
        return None, token

    def _release_circuit_probe(
        self,
        provider_id: str,
        model_id: str,
        probe_token: object | None,
    ) -> None:
        """Release a half-open probe slot owned by ``probe_token`` (idempotent & reset-safe)."""
        if probe_token is None:
            return
        key = (provider_id, model_id)
        if self._circuit_probe_tokens.get(key) is probe_token:
            self._circuit_probe_tokens.pop(key, None)
            self._circuit_probe_in_flight.discard(key)

    def _record_circuit_success(self, provider_id: str, model_id: str) -> None:
        key = (provider_id, model_id)
        self._circuit_failures.pop(key, None)
        self._circuit_open_until.pop(key, None)
        self._circuit_probe_in_flight.discard(key)
        self._circuit_probe_tokens.pop(key, None)

    def _record_circuit_failure(self, provider_id: str, model_id: str, *, reason: str) -> None:
        key = (provider_id, model_id)
        count = self._circuit_failures.get(key, 0) + 1
        self._circuit_failures[key] = count
        if count >= self._circuit_failure_threshold and self._circuit_cooldown_s > 0:
            self._circuit_open_until[key] = time.monotonic() + self._circuit_cooldown_s
            logger.warning(
                "Decision circuit OPEN for (%s, %s) after %d consecutive failure(s) (%s); "
                "cooling down for %.1fs",
                provider_id,
                model_id,
                count,
                reason,
                self._circuit_cooldown_s,
            )

    @staticmethod
    def _should_trip_circuit_for_http_status(status_code: int) -> bool:
        return status_code >= 500 or status_code in (401, 403)

    @staticmethod
    async def _sleep_cancellable(seconds: float, cancel_event: asyncio.Event | None) -> None:
        if seconds <= 0:
            if cancel_event is not None and cancel_event.is_set():
                raise asyncio.CancelledError("Decision call cancelled")
            return
        if cancel_event is None:
            await asyncio.sleep(seconds)
            return
        if cancel_event.is_set():
            raise asyncio.CancelledError("Decision call cancelled")
        try:
            await asyncio.wait_for(cancel_event.wait(), timeout=seconds)
            raise asyncio.CancelledError("Decision call cancelled during retry backoff")
        except asyncio.TimeoutError:
            return

    @staticmethod
    async def _acquire_semaphore_cancellable(
        sem: asyncio.Semaphore,
        cancel_event: asyncio.Event | None,
        timeout_s: float | None = None,
    ) -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise asyncio.CancelledError("Decision call cancelled before semaphore acquire")
        if timeout_s is not None and timeout_s <= 0:
            raise asyncio.TimeoutError("Decision call timed out waiting for concurrency semaphore")
        if not sem.locked():
            await sem.acquire()
            return
        if cancel_event is None and timeout_s is None:
            await sem.acquire()
            return

        acq_task = asyncio.create_task(sem.acquire())
        cancel_task: asyncio.Task[bool] | None = (
            asyncio.create_task(cancel_event.wait()) if cancel_event is not None else None
        )
        wait_set: set[asyncio.Task[Any]] = {acq_task}
        if cancel_task is not None:
            wait_set.add(cancel_task)

        acquired = False
        try:
            done, _pending = await asyncio.wait(
                wait_set,
                timeout=timeout_s,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if acq_task in done and not acq_task.cancelled() and acq_task.exception() is None:
                acquired = True
            if (
                cancel_task is not None
                and cancel_task in done
                and cancel_event is not None
                and cancel_event.is_set()
            ):
                raise asyncio.CancelledError("Decision call cancelled while waiting for semaphore")
            if not done:
                raise asyncio.TimeoutError(
                    "Decision call timed out waiting for concurrency semaphore"
                )
            if not acquired:
                await acq_task
                acquired = True
            if cancel_task is not None:
                if not cancel_task.done():
                    cancel_task.cancel()
                await asyncio.gather(cancel_task, return_exceptions=True)
        except BaseException:
            if not acq_task.done():
                acq_task.cancel()
                try:
                    await acq_task
                    acquired = True
                except BaseException:
                    pass
            elif not acquired and not acq_task.cancelled() and acq_task.exception() is None:
                acquired = True
            if cancel_task is not None:
                if not cancel_task.done():
                    cancel_task.cancel()
                await asyncio.gather(cancel_task, return_exceptions=True)
            if acquired:
                sem.release()
                acquired = False
            raise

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

    async def _fetch_route_row(self, purpose: str) -> Any:
        try:
            return await self.db.fetchone(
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
                return await self.db.fetchone(
                    "SELECT purpose, provider_id, provider_key_id, model_id, params_json "
                    "FROM model_routes WHERE purpose = ?",
                    (purpose,),
                )
            raise

    async def _resolve_fallback_from_row(
        self,
        route_row: Any,
        *,
        purpose: str,
        primary: dict[str, Any],
        quiet: bool = False,
    ) -> dict[str, Any] | None:
        """Resolve a valid, deduplicated decision fallback entry from a `model_routes` row."""
        if route_row is None:
            return None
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
        log_fn = logger.debug if quiet else logger.info

        if bool(fb_pid) != bool(fb_mid):
            log_fn(
                "Decision route '%s' has incomplete fallback config (provider_id=%r, model_id=%r); ignoring fallback",
                purpose,
                fb_pid,
                fb_mid,
            )
            return None
        if not fb_pid or not fb_mid:
            return None

        fb_prov_row = await self.db.fetchone("SELECT * FROM providers WHERE id = ?", (fb_pid,))
        if fb_prov_row is None or not fb_prov_row["enabled"]:
            log_fn(
                "Decision route '%s' fallback provider '%s' is missing or disabled; ignoring fallback",
                purpose,
                fb_pid,
            )
            return None

        fb_raw_protocol = str(fb_prov_row["protocol"] or "").strip()
        fb_effective_protocol = infer_decision_protocol_for_model(fb_raw_protocol, fb_mid)
        if fb_effective_protocol is None:
            log_fn(
                "Decision route '%s' fallback provider '%s' uses non-decision protocol/model "
                "(protocol='%s', model='%s'); ignoring fallback",
                purpose,
                fb_pid,
                fb_raw_protocol,
                fb_mid,
            )
            return None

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
        if candidate_fb is None:
            return None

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
            log_fn(
                "Decision route '%s' fallback matches primary target %s; ignoring fallback",
                purpose,
                fb_triple,
            )
            return None
        return candidate_fb

    async def _resolve_direct_decision_route(
        self,
        purpose: str,
        *,
        quiet: bool = False,
    ) -> dict[str, Any] | None:
        """Resolve only the direct `model_routes` binding for `purpose` (without inheritance)."""
        log_fn = logger.debug if quiet else logger.info
        route_row = await self._fetch_route_row(purpose)
        if route_row is None:
            log_fn(
                "Decision route '%s' not found in model_routes; skipping decision model (no utility_default fallback)",
                purpose,
            )
            return None

        provider_id = str(route_row["provider_id"] or "").strip() or None
        provider_key_id = str(route_row["provider_key_id"] or "").strip() or None
        model_id = str(route_row["model_id"] or "").strip() or None
        route_params = _parse_json_dict(route_row["params_json"])

        if not provider_id or not model_id:
            log_fn(
                "Decision route '%s' is unconfigured (provider_id=%r, model_id=%r); "
                "skipping decision model (no utility_default fallback)",
                purpose,
                provider_id,
                model_id,
            )
            return None

        prov_row = await self.db.fetchone("SELECT * FROM providers WHERE id = ?", (provider_id,))
        if prov_row is None:
            log_fn(
                "Decision route '%s' references missing provider '%s'; skipping decision model",
                purpose,
                provider_id,
            )
            return None
        if not prov_row["enabled"]:
            log_fn(
                "Decision route '%s' provider '%s' (%s) is disabled; skipping decision model",
                purpose,
                provider_id,
                prov_row["name"],
            )
            return None

        raw_protocol = str(prov_row["protocol"] or "").strip()
        effective_protocol = infer_decision_protocol_for_model(raw_protocol, model_id)
        if effective_protocol is None:
            log_fn(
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

        fallback_entry = await self._resolve_fallback_from_row(
            route_row,
            purpose=purpose,
            primary=primary,
            quiet=quiet,
        )
        return {
            "purpose": purpose,
            **primary,
            "params": route_params,
            "fallback": fallback_entry,
            "inherited": False,
            "resolved_from_purpose": purpose,
        }

    async def _resolve_decision_route_internal(
        self,
        purpose: str,
        *,
        quiet: bool = False,
        caller: str = "resolve_decision_route",
    ) -> dict[str, Any] | None:
        purpose = _validate_decision_purpose(purpose, caller=caller)
        direct = await self._resolve_direct_decision_route(purpose, quiet=quiet)

        if purpose != "decision_default":
            if direct is not None:
                if direct["fallback"] is None:
                    default_row = await self._fetch_route_row("decision_default")
                    inherited_fb = await self._resolve_fallback_from_row(
                        default_row,
                        purpose=f"{purpose}<-decision_default",
                        primary=direct,
                        quiet=True,
                    )
                    if inherited_fb is not None:
                        direct["fallback"] = inherited_fb
                return direct

            default_route = await self._resolve_direct_decision_route("decision_default", quiet=True)
            if default_route is not None:
                return {
                    **default_route,
                    "purpose": purpose,
                    "inherited": True,
                    "resolved_from_purpose": "decision_default",
                }
            return None

        # purpose == "decision_default"
        if direct is not None:
            return direct

        for legacy_purpose in ("air_judge_a", "air_judge_b"):
            legacy_route = await self._resolve_direct_decision_route(legacy_purpose, quiet=True)
            if legacy_route is not None:
                return {
                    **legacy_route,
                    "purpose": "decision_default",
                    "inherited": True,
                    "resolved_from_purpose": legacy_purpose,
                }
        return None

    async def resolve_decision_route(self, purpose: str) -> dict[str, Any] | None:
        """Resolve an effective decision-model route (with transparent `decision_default` inheritance).

        Strictly requires ``purpose in DECISION_PURPOSES``, ``provider.enabled == 1``, and a valid
        effective decision protocol from ``infer_decision_protocol_for_model(provider.protocol, model_id)``.
        - ``air_judge_a`` / ``air_judge_b`` inherit from ``decision_default`` when unconfigured, and
          inherit ``decision_default``'s deduplicated fallback when their own fallback is unset.
        - ``decision_default`` falls back to ``air_judge_a`` -> ``air_judge_b`` for legacy compatibility.
        - NEVER falls back to ``utility_default`` or regular chat endpoints.
        """
        return await self._resolve_decision_route_internal(purpose, quiet=False)

    async def has_active_decision_route(self, purpose: str = "decision_default") -> bool:
        """Lightweight read-only check for whether a valid decision route is active for ``purpose``."""
        return (
            await self._resolve_decision_route_internal(
                purpose, quiet=True, caller="has_active_decision_route"
            )
        ) is not None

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

    @staticmethod
    def _compute_trace_timeout_s(deadline: float | None) -> float:
        """Compute bounded trace persistence budget; returns 0.0 when remaining budget is tight."""
        if deadline is None:
            return DECISION_TRACE_PERSIST_MAX_TIMEOUT_S
        remaining = deadline - time.monotonic()
        if remaining <= DECISION_TRACE_PERSIST_MIN_REMAINING_S:
            return 0.0
        return min(DECISION_TRACE_PERSIST_MAX_TIMEOUT_S, remaining * 0.2)

    def _is_trace_write_lock_busy(self) -> bool:
        """Return True when the trace DB's asyncio write lock is currently held by another task."""
        inspector_db = getattr(self.wire_inspector, "db", None)
        db_obj = inspector_db if inspector_db is not None else self.db
        write_lock = getattr(db_obj, "_write_lock", None)
        locked_fn = getattr(write_lock, "locked", None)
        if callable(locked_fn):
            try:
                return bool(locked_fn())
            except Exception:
                return False
        return False

    async def _record_trace_safe(
        self,
        *,
        trace_id: str,
        purpose: str,
        character_id: str | None = None,
        provider_id: str,
        model_id: str,
        manifest: dict[str, Any],
        wire_request: dict[str, Any],
        response_meta: dict[str, Any],
        status: str,
        timeout_s: float | None = None,
    ) -> str:
        if self._is_trace_write_lock_busy():
            logger.debug(
                "Skipped decision trace persistence (db write lock busy): "
                "trace_id=%s purpose=%s status=%s",
                trace_id,
                purpose,
                status,
            )
            return trace_id

        if timeout_s is not None:
            try:
                eff_trace_timeout = min(DECISION_TRACE_PERSIST_MAX_TIMEOUT_S, float(timeout_s))
            except (TypeError, ValueError, OverflowError):
                eff_trace_timeout = 0.0
            if not math.isfinite(eff_trace_timeout) or eff_trace_timeout <= 0.0:
                logger.debug(
                    "Skipped decision trace persistence (tight deadline budget): "
                    "trace_id=%s purpose=%s status=%s",
                    trace_id,
                    purpose,
                    status,
                )
                return trace_id
        else:
            eff_trace_timeout = DECISION_TRACE_PERSIST_MAX_TIMEOUT_S

        try:
            return await asyncio.wait_for(
                self.wire_inspector.record_trace(
                    trace_id=trace_id,
                    purpose=purpose,
                    character_id=character_id,
                    provider_id=provider_id,
                    model_id=model_id,
                    manifest=manifest,
                    wire_request=wire_request,
                    response_meta=response_meta,
                    status=status,
                ),
                timeout=eff_trace_timeout,
            )
        except asyncio.TimeoutError:
            logger.warning(
                "Skipped decision trace persistence after %.3fs timeout "
                "(trace_id=%s, purpose=%s, status=%s)",
                eff_trace_timeout,
                trace_id,
                purpose,
                status,
            )
            return trace_id
        except Exception as exc:
            logger.warning(
                "Failed to persist decision trace (trace_id=%s, purpose=%s, status=%s, err_type=%s)",
                trace_id,
                purpose,
                status,
                type(exc).__name__,
            )
            return trace_id

    async def _record_aborted_trace_shielded(
        self,
        *,
        trace_id: str,
        purpose: str,
        character_id: str | None,
        provider_id: str,
        model_id: str,
        manifest: dict[str, Any],
        wire_request: dict[str, Any],
        response_meta: dict[str, Any],
        timeout_s: float | None = None,
    ) -> None:
        """Write an aborted trace protected by ``asyncio.shield`` without masking caller cancellation."""
        try:
            await asyncio.shield(
                self._record_trace_safe(
                    trace_id=trace_id,
                    purpose=purpose,
                    character_id=character_id,
                    provider_id=provider_id,
                    model_id=model_id,
                    manifest=manifest,
                    wire_request=wire_request,
                    response_meta=response_meta,
                    status="aborted",
                    timeout_s=timeout_s,
                )
            )
        except (asyncio.CancelledError, Exception):
            pass

    @staticmethod
    def _is_fallback_eligible(exc: AppError) -> bool:
        """Network/circuit/parse errors and HTTP 5xx/429/408 trigger fallback; other 4xx never retries."""
        if exc.code in (
            "ERR_DECISION_NETWORK",
            "ERR_DECISION_CIRCUIT_OPEN",
            "ERR_DECISION_PARSE_ERROR",
        ):
            return True
        if exc.code == "ERR_DECISION_UPSTREAM_HTTP":
            detail = exc.detail if isinstance(exc.detail, dict) else {}
            raw_status = detail.get("upstream_status")
            try:
                status_int = int(raw_status) if raw_status is not None else exc.status_code
            except (TypeError, ValueError, OverflowError):
                return False
            return status_int >= 500 or status_int in (429, 408)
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
        character_id: str | None = None,
        error_trace_sink: dict[str, Any] | None = None,
        trace_deadline: float | None = None,
    ) -> DecisionResult:
        protocol = str(target["protocol"])
        provider_protocol = str(target.get("provider_protocol") or protocol)
        provider_id = str(target["provider_id"])
        model_id = str(target["model_id"])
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

        effective_trace_deadline = (
            trace_deadline
            if trace_deadline is not None
            else (time.monotonic() + max(0.5, float(eff_timeout)))
        )

        async def _emit_error_trace(response_meta: dict[str, Any]) -> None:
            if error_trace_sink is not None:
                error_trace_sink.clear()
                error_trace_sink.update(
                    {
                        "trace_id": trace_id,
                        "purpose": purpose,
                        "character_id": character_id,
                        "provider_id": provider_id,
                        "model_id": model_id,
                        "manifest": trace_manifest,
                        "wire_request": wire_request,
                        "response_meta": response_meta,
                        "status": "error",
                    }
                )
                return
            err_trace_timeout = (
                DECISION_TRACE_PERSIST_MAX_TIMEOUT_S
                if response_meta.get("error_code") == "ERR_DECISION_QUEUE_TIMEOUT"
                else self._compute_trace_timeout_s(effective_trace_deadline)
            )
            await self._record_trace_safe(
                trace_id=trace_id,
                purpose=purpose,
                character_id=character_id,
                provider_id=provider_id,
                model_id=model_id,
                manifest=trace_manifest,
                wire_request=wire_request,
                response_meta=response_meta,
                status="error",
                timeout_s=err_trace_timeout,
            )

        async def _raise_circuit_open(
            retry_after: float,
            *,
            probe_busy: bool,
            latency_ms: int,
        ) -> None:
            safe_retry = round(max(0.0, float(retry_after)), 2)
            msg = (
                f"决策模型 ({provider_id}/{model_id}) 处于半开熔断探测中，暂拒并发请求"
                if probe_busy
                else f"决策模型 ({provider_id}/{model_id}) 连续失败已触发熔断冷却（剩余 {safe_retry:.1f}s）"
            )
            err = AppError(
                "ERR_DECISION_CIRCUIT_OPEN",
                msg,
                status_code=503,
                detail={
                    "purpose": purpose,
                    "provider_id": provider_id,
                    "model_id": model_id,
                    "protocol": protocol,
                    "retry_after_s": safe_retry,
                    "probe_in_flight": probe_busy,
                    "trace_id": trace_id,
                },
            )
            await _emit_error_trace(
                {
                    **extra_meta,
                    "protocol": protocol,
                    "latency_ms": latency_ms,
                    "error_code": err.code,
                    "retry_after_s": safe_retry,
                    "probe_in_flight": probe_busy,
                    "error": err.message,
                }
            )
            raise err

        async def _raise_local_queue_timeout(
            exc: BaseException | None,
            *,
            message: str,
            stage: str,
            latency_ms: int,
        ) -> None:
            err = AppError(
                "ERR_DECISION_QUEUE_TIMEOUT",
                message,
                status_code=504,
                detail={
                    "purpose": purpose,
                    "provider_id": provider_id,
                    "model_id": model_id,
                    "protocol": protocol,
                    "error_type": "TimeoutError",
                    "stage": stage,
                    "trace_id": trace_id,
                },
            )
            await _emit_error_trace(
                {
                    **extra_meta,
                    "protocol": protocol,
                    "latency_ms": latency_ms,
                    "error_code": err.code,
                    "error_type": "TimeoutError",
                    "stage": stage,
                    "error": err.message,
                }
            )
            if exc is not None:
                raise err from exc
            raise err

        circuit_retry_after = self._check_circuit_open(provider_id, model_id)
        if circuit_retry_after is not None:
            await _raise_circuit_open(
                circuit_retry_after,
                probe_busy=(provider_id, model_id) in self._circuit_probe_in_flight,
                latency_ms=0,
            )

        start = time.monotonic()
        attempt_deadline = start + max(0.5, float(eff_timeout))
        retries_done = 0
        resp: httpx.Response | None = None
        probe_token: object | None = None

        try:
            sem_acquired = False
            try:
                sem_timeout = attempt_deadline - time.monotonic()
                try:
                    await self._acquire_semaphore_cancellable(
                        self._concurrency_sem,
                        cancel_event,
                        timeout_s=sem_timeout,
                    )
                    sem_acquired = True
                except asyncio.TimeoutError as exc:
                    await _raise_local_queue_timeout(
                        exc,
                        message=f"决策模型本地并发排队超时（{eff_timeout:g}s，TimeoutError）",
                        stage="semaphore_queue",
                        latency_ms=int((time.monotonic() - start) * 1000),
                    )

                try:
                    if cancel_event is not None and cancel_event.is_set():
                        raise asyncio.CancelledError(
                            "Decision call cancelled after semaphore acquire"
                        )

                    remaining_after_sem = attempt_deadline - time.monotonic()
                    if remaining_after_sem <= 0.05:
                        self._concurrency_sem.release()
                        sem_acquired = False
                        await _raise_local_queue_timeout(
                            None,
                            message=f"决策模型排队后剩余超时预算不足（{eff_timeout:g}s，TimeoutError）",
                            stage="post_semaphore_budget",
                            latency_ms=int((time.monotonic() - start) * 1000),
                        )

                    # Re-check circuit breaker AFTER acquiring semaphore & atomically claim single half-open probe.
                    recheck_retry_after, probe_token = self._try_acquire_circuit_slot(
                        provider_id, model_id
                    )
                    if recheck_retry_after is not None:
                        probe_busy = (provider_id, model_id) in self._circuit_probe_in_flight
                        self._concurrency_sem.release()
                        sem_acquired = False
                        await _raise_circuit_open(
                            recheck_retry_after,
                            probe_busy=probe_busy,
                            latency_ms=int((time.monotonic() - start) * 1000),
                        )

                    for retry_idx in range(2):
                        remaining_s = attempt_deadline - time.monotonic()
                        if remaining_s <= 0.05:
                            if retry_idx == 0:
                                self._release_circuit_probe(provider_id, model_id, probe_token)
                                probe_token = None
                                self._concurrency_sem.release()
                                sem_acquired = False
                                await _raise_local_queue_timeout(
                                    None,
                                    message=f"决策模型排队后剩余超时预算不足（{eff_timeout:g}s，TimeoutError）",
                                    stage="post_semaphore_budget",
                                    latency_ms=int((time.monotonic() - start) * 1000),
                                )
                            raise httpx.ReadTimeout("Decision retry budget exhausted before resend")
                        cur_timeout = min(eff_timeout, max(0.5, remaining_s))
                        req_timeout = _build_decision_timeout(cur_timeout)
                        try:
                            resp = await self._post_json_cancellable(
                                url,
                                headers=headers,
                                body=body,
                                req_timeout=req_timeout,
                                cancel_event=cancel_event,
                            )
                            break
                        except (httpx.RemoteProtocolError, httpx.ReadError) as transient_exc:
                            remaining_after = attempt_deadline - time.monotonic()
                            if (
                                retry_idx == 0
                                and remaining_after > DECISION_TRANSIENT_RETRY_MIN_REMAINING_S
                                and not (cancel_event is not None and cancel_event.is_set())
                            ):
                                logger.warning(
                                    "Decision transient %s (purpose=%s, provider=%s, model=%s); "
                                    "fast-retrying once after %.2fs (remaining=%.2fs)",
                                    type(transient_exc).__name__,
                                    purpose,
                                    provider_id,
                                    model_id,
                                    DECISION_TRANSIENT_RETRY_DELAY_S,
                                    remaining_after,
                                )
                                await self._sleep_cancellable(
                                    DECISION_TRANSIENT_RETRY_DELAY_S, cancel_event
                                )
                                retries_done = 1
                                continue
                            raise
                finally:
                    if sem_acquired:
                        self._concurrency_sem.release()
                        sem_acquired = False
            except asyncio.CancelledError:
                self._release_circuit_probe(provider_id, model_id, probe_token)
                probe_token = None
                latency_ms = int((time.monotonic() - start) * 1000)
                await self._record_aborted_trace_shielded(
                    trace_id=trace_id,
                    purpose=purpose,
                    character_id=character_id,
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
                    timeout_s=self._compute_trace_timeout_s(effective_trace_deadline),
                )
                raise
            except httpx.TimeoutException as exc:
                latency_ms = int((time.monotonic() - start) * 1000)
                self._record_circuit_failure(provider_id, model_id, reason=type(exc).__name__)
                self._release_circuit_probe(provider_id, model_id, probe_token)
                probe_token = None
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
                err_meta: dict[str, Any] = {
                    **extra_meta,
                    "protocol": protocol,
                    "latency_ms": latency_ms,
                    "error_code": err.code,
                    "error_type": type(exc).__name__,
                    "error": err.message,
                }
                if retries_done:
                    err_meta["retries"] = retries_done
                await _emit_error_trace(err_meta)
                raise err from exc
            except httpx.HTTPError as exc:
                latency_ms = int((time.monotonic() - start) * 1000)
                self._record_circuit_failure(provider_id, model_id, reason=type(exc).__name__)
                self._release_circuit_probe(provider_id, model_id, probe_token)
                probe_token = None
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
                err_meta = {
                    **extra_meta,
                    "protocol": protocol,
                    "latency_ms": latency_ms,
                    "error_code": err.code,
                    "error_type": type(exc).__name__,
                    "error": _redact_diagnostic_text(err.message, secrets_to_redact=req_secrets),
                }
                if retries_done:
                    err_meta["retries"] = retries_done
                await _emit_error_trace(err_meta)
                raise err from exc

            assert resp is not None
            latency_ms = int((time.monotonic() - start) * 1000)
            if resp.status_code != 200:
                if self._should_trip_circuit_for_http_status(resp.status_code):
                    self._record_circuit_failure(
                        provider_id, model_id, reason=f"HTTP {resp.status_code}"
                    )
                self._release_circuit_probe(provider_id, model_id, probe_token)
                probe_token = None
                detail_text = _extract_http_error_detail(resp, secrets_to_redact=req_secrets)
                err_msg = (
                    f"决策模型上游返回 HTTP {resp.status_code}: {detail_text}"
                    if detail_text
                    else f"决策模型上游返回 HTTP {resp.status_code}"
                )
                err_msg = _redact_diagnostic_text(err_msg, limit=300, secrets_to_redact=req_secrets)
                mapped_status = (
                    resp.status_code
                    if resp.status_code in (400, 401, 403, 404, 408, 422, 429)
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
                err_meta = {
                    **extra_meta,
                    "protocol": protocol,
                    "status_code": resp.status_code,
                    "latency_ms": latency_ms,
                    "error_code": err.code,
                    "error": err_msg,
                }
                if retries_done:
                    err_meta["retries"] = retries_done
                await _emit_error_trace(err_meta)
                raise err

            try:
                payload = _decode_decision_response_json(resp)
            except Exception as exc:
                self._release_circuit_probe(provider_id, model_id, probe_token)
                probe_token = None
                err_detail: dict[str, Any] = {
                    "purpose": purpose,
                    "provider_id": provider_id,
                    "model_id": model_id,
                    "protocol": protocol,
                    "trace_id": trace_id,
                }
                truncated_partial = _extract_truncated_raw_drop_partial(
                    getattr(resp, "text", None),
                    expected_questions,
                )
                if truncated_partial:
                    err_detail["partial_answers"] = truncated_partial
                err = AppError(
                    "ERR_DECISION_PARSE_ERROR",
                    "决策模型上游返回 200 但响应不是合法 JSON",
                    status_code=502,
                    detail=err_detail,
                )
                await _emit_error_trace(
                    {
                        **extra_meta,
                        "protocol": protocol,
                        "status_code": 200,
                        "latency_ms": latency_ms,
                        "error_code": err.code,
                        "error": err.message,
                    }
                )
                raise err from exc

            try:
                answers, usage = parse_decision_response(
                    payload,
                    expected_questions,
                    secrets_to_redact=req_secrets,
                )
            except AppError as exc:
                self._release_circuit_probe(provider_id, model_id, probe_token)
                probe_token = None
                safe_parse_err = _redact_diagnostic_text(
                    exc.message, limit=300, secrets_to_redact=req_secrets
                )
                exc.message = safe_parse_err
                detail = dict(exc.detail) if isinstance(exc.detail, dict) else {}
                detail.setdefault("purpose", purpose)
                detail.setdefault("provider_id", provider_id)
                detail.setdefault("model_id", model_id)
                detail.setdefault("protocol", protocol)
                detail.setdefault("trace_id", trace_id)
                exc.detail = detail
                await _emit_error_trace(
                    {
                        **extra_meta,
                        "protocol": protocol,
                        "status_code": 200,
                        "latency_ms": latency_ms,
                        "error_code": exc.code,
                        "error": safe_parse_err,
                    }
                )
                raise

            self._record_circuit_success(provider_id, model_id)
            probe_token = None
            ok_meta: dict[str, Any] = {
                **extra_meta,
                "protocol": protocol,
                "status_code": 200,
                "latency_ms": latency_ms,
                "usage": usage,
                "answers": _summarize_answers_for_trace(answers),
            }
            if retries_done:
                ok_meta["retries"] = retries_done
            await self._record_trace_safe(
                trace_id=trace_id,
                purpose=purpose,
                character_id=character_id,
                provider_id=provider_id,
                model_id=model_id,
                manifest=trace_manifest,
                wire_request=wire_request,
                response_meta=ok_meta,
                status="ok",
                timeout_s=self._compute_trace_timeout_s(effective_trace_deadline),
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
        finally:
            self._release_circuit_probe(provider_id, model_id, probe_token)

    @staticmethod
    def _resolve_effective_timeout(
        timeout_s: float | None,
        route_params: dict[str, Any],
    ) -> float:
        if timeout_s is not None:
            return max(0.5, float(timeout_s))
        if "timeout_s" in route_params:
            raw_param = route_params.get("timeout_s")
            if raw_param is not None and not isinstance(raw_param, bool):
                try:
                    parsed = float(raw_param)
                    if (
                        math.isfinite(parsed)
                        and DECISION_ROUTE_MIN_TIMEOUT_S <= parsed <= DECISION_ROUTE_MAX_TIMEOUT_S
                    ):
                        return parsed
                except (TypeError, ValueError, OverflowError):
                    pass
        return DEFAULT_DECISION_TIMEOUT_S

    async def decide(
        self,
        *,
        purpose: str,
        state: str,
        questions: dict[str, DecisionQuestion | dict[str, Any]],
        timeout_s: float | None = None,
        cancel_event: asyncio.Event | None = None,
        manifest: dict[str, Any] | None = None,
        allow_fallback: bool = True,
        fallback_on_partial_answers: bool = True,
        character_id: str | None = None,
        task: str | None = None,
    ) -> DecisionResult:
        """Execute a structured decision query against the configured decision model route."""
        decide_started_at = time.monotonic()
        raw_caller_timeout: float | None = None
        if timeout_s is not None and not isinstance(timeout_s, bool):
            try:
                parsed_timeout = float(timeout_s)
                if math.isfinite(parsed_timeout) and parsed_timeout > 0.0:
                    raw_caller_timeout = parsed_timeout
            except (TypeError, ValueError, OverflowError):
                pass
        initial_eff_timeout = (
            max(0.5, raw_caller_timeout)
            if raw_caller_timeout is not None
            else DEFAULT_DECISION_TIMEOUT_S
        )
        overall_deadline = decide_started_at + initial_eff_timeout
        trace_deadline = decide_started_at + (
            min(initial_eff_timeout, raw_caller_timeout)
            if raw_caller_timeout is not None
            else initial_eff_timeout
        )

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
        if timeout_s is None:
            overall_deadline = decide_started_at + eff_timeout
            trace_deadline = overall_deadline
        base_manifest = dict(manifest) if isinstance(manifest, dict) else {}
        if isinstance(task, str) and task.strip():
            base_manifest["task"] = task.strip()
        if route.get("inherited") and route.get("resolved_from_purpose"):
            base_manifest.setdefault("resolved_from_purpose", route["resolved_from_purpose"])

        clean_char_id = (
            str(character_id).strip() or None if character_id is not None else None
        )
        primary_trace_id = f"tr_{uuid.uuid4().hex[:16]}"
        fallback_target = route.get("fallback") if allow_fallback else None
        primary_error_sink: dict[str, Any] | None = {} if fallback_target is not None else None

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
                character_id=clean_char_id,
                error_trace_sink=primary_error_sink,
                trace_deadline=trace_deadline,
            )
        except AppError as primary_exc:
            primary_partial_answers: dict[str, Any] | None = None
            if (
                isinstance(primary_exc.detail, dict)
                and isinstance(primary_exc.detail.get("partial_answers"), dict)
                and primary_exc.detail["partial_answers"]
            ):
                primary_partial_answers = dict(primary_exc.detail["partial_answers"])

            can_fallback = fallback_target is not None and self._is_fallback_eligible(primary_exc)
            if (
                can_fallback
                and primary_exc.code == "ERR_DECISION_CIRCUIT_OPEN"
                and (fallback_target["provider_id"], fallback_target["model_id"])
                == (route["provider_id"], route["model_id"])
            ):
                can_fallback = False
            if (
                can_fallback
                and not fallback_on_partial_answers
                and primary_exc.code == "ERR_DECISION_PARSE_ERROR"
                and primary_partial_answers
            ):
                logger.info(
                    "Decision fallback skipped due to primary partial_answers "
                    "(purpose=%s, provider=%s, model=%s, partial_count=%d)",
                    purpose,
                    route["provider_id"],
                    route["model_id"],
                    len(primary_partial_answers),
                )
                can_fallback = False

            cancelled_before_fb = bool(cancel_event is not None and cancel_event.is_set())

            if primary_error_sink:
                primary_meta = dict(primary_error_sink["response_meta"])
                if can_fallback and not cancelled_before_fb and fallback_target is not None:
                    primary_meta["fallback_triggered"] = True
                    primary_meta["fallback_target"] = {
                        "provider_id": fallback_target["provider_id"],
                        "model_id": fallback_target["model_id"],
                    }
                sink_trace_timeout = (
                    DECISION_TRACE_PERSIST_MAX_TIMEOUT_S
                    if primary_exc.code == "ERR_DECISION_QUEUE_TIMEOUT"
                    else self._compute_trace_timeout_s(trace_deadline)
                )
                await self._record_trace_safe(
                    trace_id=primary_error_sink["trace_id"],
                    purpose=primary_error_sink["purpose"],
                    character_id=primary_error_sink["character_id"],
                    provider_id=primary_error_sink["provider_id"],
                    model_id=primary_error_sink["model_id"],
                    manifest=primary_error_sink["manifest"],
                    wire_request=primary_error_sink["wire_request"],
                    response_meta=primary_meta,
                    status=primary_error_sink["status"],
                    timeout_s=sink_trace_timeout,
                )

            if not can_fallback or fallback_target is None:
                raise
            if cancelled_before_fb:
                raise asyncio.CancelledError("Decision call cancelled before fallback")

            fallback_timeout = max(
                DECISION_FALLBACK_MIN_TIMEOUT_S,
                overall_deadline - time.monotonic(),
            )
            logger.warning(
                "Decision primary route failed for purpose='%s' (provider=%s, model=%s, code=%s); "
                "switching once to fallback (provider=%s, model=%s, timeout=%.2fs)",
                purpose,
                route["provider_id"],
                route["model_id"],
                primary_exc.code,
                fallback_target["provider_id"],
                fallback_target["model_id"],
                fallback_timeout,
            )
            fallback_trace_id = f"tr_{uuid.uuid4().hex[:16]}"
            try:
                fb_result = await self._execute_single_attempt(
                    purpose=purpose,
                    target=fallback_target,
                    state=state,
                    wire_questions=wire_questions,
                    expected_questions=questions,
                    eff_timeout=fallback_timeout,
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
                    character_id=clean_char_id,
                    trace_deadline=trace_deadline,
                )
                if primary_partial_answers:
                    fb_result.primary_partial_answers = primary_partial_answers
                return fb_result
            except AppError as fb_exc:
                detail = dict(fb_exc.detail) if isinstance(fb_exc.detail, dict) else {}
                detail.setdefault("fallback_used", True)
                detail.setdefault("fallback_from_trace_id", primary_trace_id)
                detail.setdefault("primary_error_code", primary_exc.code)
                if primary_partial_answers:
                    if not detail.get("partial_answers"):
                        detail["partial_answers"] = primary_partial_answers
                    detail.setdefault("primary_partial_answers", primary_partial_answers)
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
        explicit_override = clean_pid is not None or clean_mid is not None
        inherited = False
        resolved_from_purpose: str | None = purpose if (purpose and explicit_override) else None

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

            if not explicit_override and saved_pid is None and saved_mid is None and purpose in DECISION_PURPOSES:
                # Mirror resolve_decision_route inheritance order for empty-body route connectivity tests:
                # - air_judge_a / air_judge_b -> decision_default
                # - decision_default -> air_judge_a -> air_judge_b
                fallback_purposes: tuple[str, ...] = (
                    ("air_judge_a", "air_judge_b")
                    if purpose == "decision_default"
                    else ("decision_default",)
                )
                # First prefer an active (enabled + decision-compatible) inherited route.
                for cand_purpose in fallback_purposes:
                    active_route = await self._resolve_direct_decision_route(
                        cand_purpose, quiet=True
                    )
                    if active_route is not None:
                        saved_pid = str(active_route["provider_id"])
                        saved_kid = active_route.get("provider_key_id")
                        saved_mid = str(active_route["model_id"])
                        inherited = True
                        resolved_from_purpose = cand_purpose
                        break
                # If no candidate is active (e.g. disabled provider), still surface the configured inherited target
                # so the connectivity probe can report clear disabled/protocol diagnostics.
                if not inherited:
                    for cand_purpose in fallback_purposes:
                        cand_row = await self.db.fetchone(
                            "SELECT provider_id, provider_key_id, model_id FROM model_routes WHERE purpose = ?",
                            (cand_purpose,),
                        )
                        cand_pid = (
                            str(cand_row["provider_id"]).strip()
                            if cand_row is not None and cand_row["provider_id"]
                            else None
                        )
                        cand_mid = (
                            str(cand_row["model_id"]).strip()
                            if cand_row is not None and cand_row["model_id"]
                            else None
                        )
                        if cand_pid and cand_mid:
                            saved_pid = cand_pid
                            saved_kid = (
                                str(cand_row["provider_key_id"]).strip()
                                if cand_row["provider_key_id"]
                                else None
                            )
                            saved_mid = cand_mid
                            inherited = True
                            resolved_from_purpose = cand_purpose
                            break
            elif saved_pid is not None or saved_mid is not None:
                resolved_from_purpose = purpose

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
            "inherited": inherited,
            "resolved_from_purpose": resolved_from_purpose,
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
        provider_enabled = bool(prov_row["enabled"])
        meta["provider_enabled"] = provider_enabled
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
            "provider_enabled": provider_enabled,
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
        if validated_purpose is not None:
            result["inherited"] = bool(meta.get("inherited", False))
            result["resolved_from_purpose"] = meta.get("resolved_from_purpose")
        if target is None:
            result.update(error=err_msg, status_code=err_status)
            if meta.get("error_code"):
                result["error_code"] = meta["error_code"]
            return result

        provider_enabled = bool(target.get("provider_enabled", True))
        if not provider_enabled:
            result["provider_enabled"] = False
            result["warning"] = "该供应商当前已停用，启用后才会参与运行期决策路由"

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
            payload: Any = _decode_decision_response_json(resp)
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

        self.reset_circuit(
            provider_id=str(target["provider_id"]),
            model_id=str(target["model_id"]),
        )
        preview = _format_decision_test_preview(answers)
        ok_msg = f"已连通 · {latency_ms} ms（{preview}）"
        if not provider_enabled:
            ok_msg += " · 注意：该供应商当前已停用，启用后才会生效"
        result.update(
            ok=True,
            reply_preview=preview,
            message=ok_msg,
        )
        return result
