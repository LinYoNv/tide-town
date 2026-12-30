from __future__ import annotations

import asyncio
import inspect
import json
import logging
import math
import re
import sqlite3
import time
import uuid
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Callable, Literal
from urllib.parse import urlsplit, urlunsplit

import httpx

from app.config import AppError, Settings
from app.db.crypto import SecretManager, redact_headers
from app.db.database import Database
from app.llm.route_registry import DECISION_PURPOSES as _DECISION_ONLY_PURPOSES
from app.llm.tunnel_compat import (
    IncrementalUTF8Decoder,
    could_be_pseudo_success_prefix,
    detect_pseudo_success_error,
    is_bare_429,
    split_english_cot,
)
from app.llm.wire_inspector import (
    WireInspector,
    redact_url_secrets as _wire_redact_url_secrets,
)

logger = logging.getLogger(__name__)

_GEMINI_API_VERSION_RE = re.compile(r"/v\d+(?:alpha|beta)?$")
_URL_USERINFO_FALLBACK_RE = re.compile(r"://[^/\s@]+@")
_GEMINI_SAFETY_CATEGORIES = (
    "HARM_CATEGORY_HARASSMENT",
    "HARM_CATEGORY_HATE_SPEECH",
    "HARM_CATEGORY_SEXUALLY_EXPLICIT",
    "HARM_CATEGORY_DANGEROUS_CONTENT",
)


def redact_url_secrets(url: str) -> str:
    """Redact both embedded URL userinfo credentials and sensitive query parameters."""
    raw = str(url or "")
    if not raw:
        return raw
    redacted = _wire_redact_url_secrets(raw)
    try:
        parts = urlsplit(redacted)
    except Exception:
        return _URL_USERINFO_FALLBACK_RE.sub("://***@", redacted)
    if "@" not in parts.netloc:
        return redacted
    _userinfo, hostport = parts.netloc.rsplit("@", 1)
    safe_netloc = f"***@{hostport}"
    return urlunsplit((parts.scheme, safe_netloc, parts.path, parts.query, parts.fragment))


def normalize_gemini_base_url(base_url: str) -> str:
    """Ensure a Gemini API base URL has a version path unless it already targets models."""
    cleaned = str(base_url or "").strip().rstrip("/")
    if not cleaned:
        return cleaned
    parts = urlsplit(cleaned)
    path = parts.path.rstrip("/")
    if not _GEMINI_API_VERSION_RE.search(path) and "/models" not in path:
        path = f"{path}/v1beta"
    return urlunsplit((parts.scheme, parts.netloc, path, parts.query, parts.fragment))


def _gemini_models_base(base_url: str) -> str:
    """Return a Gemini base ending in `/models`, without duplicating that segment."""
    cleaned = normalize_gemini_base_url(base_url)
    parts = urlsplit(cleaned)
    path = parts.path.rstrip("/")
    if not path.endswith("/models"):
        path = f"{path}/models"
    return urlunsplit((parts.scheme, parts.netloc, path, parts.query, parts.fragment))


def _normalize_gemini_decision_base_for_models(base_url: str) -> str:
    """Normalize a ``decision_gemini`` base URL to a Gemini API version base suitable for ``/models``."""
    cleaned = str(base_url or "").strip().rstrip("/")
    if not cleaned:
        return cleaned
    parts = urlsplit(cleaned)
    path = parts.path.rstrip("/")
    while True:
        stripped = False
        for suffix in (
            "/decisions:create",
            "/decisions",
            "/chat/completions",
            "/responses",
            "/models",
            "/openai",
        ):
            if path.endswith(suffix):
                path = path[: -len(suffix)].rstrip("/")
                stripped = True
                break
        if not stripped:
            break
    if path == "/v1" or path.endswith("/v1"):
        path = f"{path[:-3]}/v1beta"
    rebuilt = urlunsplit((parts.scheme, parts.netloc, path, parts.query, parts.fragment))
    return normalize_gemini_base_url(rebuilt)


def _normalize_systemone_base_for_models(base_url: str) -> str:
    """Strip trailing ``/systemone`` (or chat/responses endpoint suffixes) before probing ``/models``."""
    cleaned = str(base_url or "").strip().rstrip("/")
    if not cleaned:
        return cleaned
    parts = urlsplit(cleaned)
    path = parts.path.rstrip("/")
    while True:
        stripped = False
        for suffix in ("/systemone", "/chat/completions", "/responses", "/models"):
            if path.endswith(suffix):
                path = path[: -len(suffix)].rstrip("/")
                stripped = True
                break
        if not stripped:
            break
    return urlunsplit((parts.scheme, parts.netloc, path, parts.query, parts.fragment))


def _append_models_endpoint(base_url: str) -> str:
    """Append ``/models`` to an OpenAI-style base URL while preserving query/fragment."""
    cleaned = str(base_url or "").strip().rstrip("/")
    if not cleaned:
        return "/models"
    parts = urlsplit(cleaned)
    path = parts.path.rstrip("/")
    if not path.endswith("/models"):
        path = f"{path}/models"
    return urlunsplit((parts.scheme, parts.netloc, path, parts.query, parts.fragment))

_DATA_URI_EXTRACT_RE = re.compile(
    r"^data:(?P<mime>[a-zA-Z0-9.+_-]+/[a-zA-Z0-9.+_-]+)(?:;[^,]*)?;base64,(?P<b64>.*)$",
    re.DOTALL,
)
_INTERNAL_PARAM_KEYS = frozenset(
    {
        "timeout_s",
        "connect_timeout_s",
        "first_token_timeout_s",
        "stream",
        "disable_thinking",
        "gemini_disable_safety",
    }
)
_CROSS_PROTOCOL_COMMON_PARAM_KEYS = frozenset(
    {
        "temperature",
        "top_p",
        "max_tokens",
        "stop",
        "timeout_s",
        "connect_timeout_s",
        "first_token_timeout_s",
        "disable_thinking",
        "stream",
    }
)
_FALLBACK_FORBIDDEN_PURPOSES = frozenset({"embedding", "rerank"})


def _reject_decision_only_purpose(purpose: str, *, caller: str) -> None:
    """Block decision-only Air purposes from entering the generic LLM routing/fallback pipeline."""
    clean_purpose = str(purpose or "").strip()
    if clean_purpose in _DECISION_ONLY_PURPOSES:
        logger.info(
            "LLMClient.%s rejected decision-only purpose '%s' (no utility_default or chat fallback allowed)",
            caller,
            clean_purpose,
        )
        raise AppError(
            "ERR_PROTOCOL_PURPOSE_MISMATCH",
            f"路由用途 '{clean_purpose}' 仅允许通过专用决策模型客户端 (DecisionClient) 调用，不能经通用 LLMClient 解析或降级",
            status_code=400,
            detail={"purpose": clean_purpose, "required_client": "DecisionClient"},
        )
DEFAULT_PRIMARY_RETRY_BACKOFF_S: float = 0.6
DEFAULT_CHAT_MAIN_FIRST_TOKEN_TIMEOUT_S: float = 30.0
_TIMEOUT_NETWORK_ERROR_TYPES = frozenset(
    {"ReadTimeout", "ConnectTimeout", "WriteTimeout", "PoolTimeout", "TimeoutException"}
)
_OPEN_THOUGHT_TAGS: tuple[tuple[str, str], ...] = (
    ("<thought>", "</thought>"),
    ("<think>", "</think>"),
)


@dataclass(slots=True)
class LLMResult:
    content: str
    thought_content: str
    raw_reasoning: str
    trace_id: str
    usage: dict[str, Any] = field(default_factory=dict)
    provider_id: str = ""
    model_id: str = ""
    latency_ms: int = 0
    provider_key_id: str | None = None
    provider_key_name: str | None = None
    fallback_used: bool = False
    primary_model_id: str | None = None
    fallback_from_trace_id: str | None = None


@dataclass(slots=True)
class ResolvedProviderKey:
    """Resolved credential metadata for a provider route (plaintext never logged)."""

    api_key: str | None
    provider_key_id: str | None = None
    provider_key_name: str | None = None


@dataclass(slots=True)
class ResolvedRoute:
    """Resolved LLM route with optional key-group metadata.

    Supports both attribute access (`.provider_key_id`, `.provider_key_name`)
    and 3-tuple unpacking (`provider, model_id, params = await resolve_route(...)`).
    """

    provider: dict[str, Any]
    model_id: str
    params: dict[str, Any]
    provider_key_id: str | None = None
    provider_key_name: str | None = None

    def __iter__(self) -> Any:
        yield self.provider
        yield self.model_id
        yield self.params

    def __getitem__(self, index: int) -> Any:
        return (self.provider, self.model_id, self.params)[index]

    def __len__(self) -> int:
        return 3


@dataclass(slots=True)
class LLMStreamChunk:
    kind: Literal["thought", "content", "reset", "done"]
    delta: str = ""
    result: LLMResult | None = None
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class _AttemptState:
    """Mutable per-attempt diagnostics passed between stream_chat and _stream_single_attempt."""

    wire_request: dict[str, Any] = field(default_factory=dict)
    retries_done: int = 0
    thinking_fallback_used: bool = False
    emitted_any: bool = False
    error_meta: dict[str, Any] | None = None
    aborted_recorded: bool = False


class _PseudoErrorPrefixBuffer:
    """Micro-buffers suspicious ASCII/{/</[ prefixes (<96 chars, single line) before first visible content delta.

    Normal Chinese replies bypass with 0ms latency; HTTP 200 pseudo-success error payloads are caught
    before any error text delta leaks downstream.
    """

    def __init__(self, *, max_chars: int = 96) -> None:
        self._max_chars = max_chars
        self._buf: str = ""
        self._flushed: bool = False

    @property
    def buffered_text(self) -> str:
        return self._buf

    def feed(self, delta: str) -> tuple[list[str], str | None]:
        if not delta:
            return [], None
        if self._flushed:
            return [delta], None

        self._buf += delta
        err = detect_pseudo_success_error(self._buf)
        if err is not None:
            return [], err

        if could_be_pseudo_success_prefix(self._buf, max_chars=self._max_chars):
            return [], None

        emitted = self._buf
        self._buf = ""
        self._flushed = True
        return [emitted], None

    def flush(self) -> tuple[list[str], str | None]:
        if not self._buf:
            self._flushed = True
            return [], None
        err = detect_pseudo_success_error(self._buf)
        if err is not None:
            return [], err
        emitted = self._buf
        self._buf = ""
        self._flushed = True
        return [emitted], None


def _route_extracted_events(
    extracted: list[tuple[Literal["thought", "content"], str]],
    *,
    inline_splitter: _InlineThoughtSplitter,
    thought_filter: _ThoughtStreamFilter,
    prefix_buffer: _PseudoErrorPrefixBuffer,
    raw_thought_parts: list[str],
    content_parts: list[str],
) -> tuple[list[LLMStreamChunk], str | None]:
    """Process extracted (thought/content) pairs through inline-tag, CoT, and pseudo-error prefix filters."""
    chunks: list[LLMStreamChunk] = []
    for kind, text in extracted:
        if kind == "thought":
            raw_thought_parts.append(text)
            for filtered_delta in thought_filter.feed(text):
                chunks.append(LLMStreamChunk(kind="thought", delta=filtered_delta))
            continue

        for split_kind, split_text in inline_splitter.feed(text):
            if split_kind == "thought":
                raw_thought_parts.append(split_text)
                for filtered_delta in thought_filter.feed(split_text):
                    chunks.append(LLMStreamChunk(kind="thought", delta=filtered_delta))
                continue

            emitted_list, pseudo_err = prefix_buffer.feed(split_text)
            if pseudo_err is not None:
                return chunks, pseudo_err
            if emitted_list:
                for flushed_t in thought_filter.flush():
                    chunks.append(LLMStreamChunk(kind="thought", delta=flushed_t))
                for emitted in emitted_list:
                    content_parts.append(emitted)
                    chunks.append(LLMStreamChunk(kind="content", delta=emitted))
    return chunks, None


async def _sleep_cancellable(seconds: float, cancel_event: asyncio.Event | None) -> bool:
    """Sleep up to `seconds`; return True immediately if `cancel_event` fires."""
    if seconds <= 0:
        return bool(cancel_event is not None and cancel_event.is_set())
    if cancel_event is None:
        await asyncio.sleep(seconds)
        return False
    if cancel_event.is_set():
        return True
    try:
        await asyncio.wait_for(cancel_event.wait(), timeout=seconds)
        return True
    except asyncio.TimeoutError:
        return False


def _isolate_fallback_params(
    params: dict[str, Any],
    *,
    primary_protocol: str,
    fallback_protocol: str,
) -> dict[str, Any]:
    """Strip protocol-private keys when primary and fallback providers use different protocols."""
    if primary_protocol == fallback_protocol:
        return dict(params)
    return {k: v for k, v in params.items() if k in _CROSS_PROTOCOL_COMMON_PARAM_KEYS}


def _extract_error_status(exc: AppError) -> int | None:
    """Extract canonical upstream HTTP status for fallback trace linkage."""
    if exc.code == "ERR_UPSTREAM_RATE_LIMITED":
        return 429
    if exc.code == "ERR_PSEUDO_SUCCESS_ERROR":
        return 200
    if exc.code == "ERR_UPSTREAM_NETWORK":
        return None
    if exc.code == "ERR_UPSTREAM_HTTP":
        detail = exc.detail if isinstance(exc.detail, dict) else {}
        raw_status = detail.get("upstream_status")
        try:
            return int(raw_status) if raw_status is not None else exc.status_code
        except (TypeError, ValueError):
            return exc.status_code
    return exc.status_code


class _FirstTokenTimeout(Exception):
    """Internal sentinel raised exclusively when the first-token deadline expires."""


@asynccontextmanager
async def _abort_on_cancel_event(cancel_event: asyncio.Event | None) -> AsyncIterator[None]:
    """Abort an awaited I/O operation immediately when ``cancel_event`` fires.

    Executes the wrapped block in the current asyncio Task so anyio/httpcore cancel
    scopes stay balanced, and restores task cancellation counts via ``uncancel()``
    before raising a fresh ``asyncio.CancelledError``.
    """
    if cancel_event is None:
        yield
        return
    if cancel_event.is_set():
        raise asyncio.CancelledError("LLM call cancelled by cancel_event")

    owner = asyncio.current_task()
    if owner is None:
        yield
        return

    triggered = False
    finished = False
    handled_cancel = False

    async def _watch() -> None:
        nonlocal triggered
        await cancel_event.wait()
        if not finished and not owner.done():
            triggered = True
            owner.cancel()

    watcher = asyncio.create_task(_watch())
    try:
        yield
        finished = True
    except asyncio.CancelledError:
        finished = True
        if triggered:
            handled_cancel = True
            owner.uncancel()
            raise asyncio.CancelledError("LLM call cancelled by cancel_event") from None
        raise
    except BaseException:
        finished = True
        raise
    finally:
        if not watcher.done():
            watcher.cancel()
            try:
                await watcher
            except asyncio.CancelledError:
                pass
        elif triggered and not handled_cancel:
            try:
                await asyncio.sleep(0)
            except asyncio.CancelledError:
                owner.uncancel()
                raise asyncio.CancelledError("LLM call cancelled by cancel_event") from None


def _resolve_first_token_timeout_s(
    purpose: str,
    effective_params: dict[str, Any],
) -> float | None:
    """Resolve effective first-token timeout in seconds (``None`` means disabled).

    - When ``"first_token_timeout_s"`` is present:
      - ``None``, empty string, ``bool``, non-numeric, or non-finite values fall back to default.
      - Values ``<= 0`` explicitly disable the first-token timeout (returns ``None``).
      - Positive finite numbers return that float value.
    - When absent: defaults to ``DEFAULT_CHAT_MAIN_FIRST_TOKEN_TIMEOUT_S`` (30s) for
      ``purpose == "chat_main"``, and ``None`` for all other routes.
    """
    default_val: float | None = (
        DEFAULT_CHAT_MAIN_FIRST_TOKEN_TIMEOUT_S if purpose == "chat_main" else None
    )
    if "first_token_timeout_s" not in effective_params:
        return default_val

    val = effective_params.get("first_token_timeout_s")
    if val is None or isinstance(val, bool):
        return default_val
    if isinstance(val, str) and not val.strip():
        return default_val

    try:
        parsed = float(val)
    except (TypeError, ValueError):
        return default_val
    if not math.isfinite(parsed):
        return default_val
    if parsed <= 0:
        return None
    return parsed


def _is_timeout_app_error(exc: AppError) -> bool:
    """Return True if ``exc`` represents a first-token timeout or httpx transport timeout."""
    if exc.code == "ERR_UPSTREAM_FIRST_TOKEN_TIMEOUT":
        return True
    if exc.code == "ERR_UPSTREAM_NETWORK":
        detail = exc.detail if isinstance(exc.detail, dict) else {}
        return str(detail.get("error_type") or "") in _TIMEOUT_NETWORK_ERROR_TYPES
    return False


def _is_primary_transient_retryable(exc: AppError) -> bool:
    """Return True iff primary error qualifies for 1 short-backoff same-route retry before fallback.

    HTTP 429, 401/403/404, and all timeouts (first-token or httpx transport timeouts) strictly
    return False (0 same-route retries -> immediate fallback to avoid double-waiting).
    Fast transient errors (non-timeout network disconnects, HTTP 408/5xx, and HTTP 200
    pseudo-success errors) return True.
    """
    if _is_timeout_app_error(exc):
        return False
    if exc.code == "ERR_UPSTREAM_RATE_LIMITED" or exc.status_code == 429:
        return False
    if exc.code in ("ERR_UPSTREAM_NETWORK", "ERR_PSEUDO_SUCCESS_ERROR"):
        return True
    if exc.code == "ERR_UPSTREAM_HTTP":
        status = _extract_error_status(exc)
        if status is None:
            return False
        return status == 408 or status >= 500
    return False


class _InlineThoughtSplitter:
    """Streaming splitter extracting <thought>...</thought> or <think>...</think> blocks."""

    def __init__(self) -> None:
        self._buf: str = ""
        self._closing_tag: str | None = None

    def _max_partial_suffix(self, text: str, tags: tuple[str, ...]) -> int:
        max_keep = 0
        for tag in tags:
            limit = min(len(text), len(tag) - 1)
            for length in range(limit, 0, -1):
                if text.endswith(tag[:length]):
                    if length > max_keep:
                        max_keep = length
                    break
        return max_keep

    def feed(self, text: str) -> list[tuple[Literal["thought", "content"], str]]:
        if not text:
            return []
        self._buf += text
        out: list[tuple[Literal["thought", "content"], str]] = []

        while self._buf:
            if self._closing_tag is None:
                earliest_pos = -1
                matched_open = ""
                matched_close = ""
                for open_tag, close_tag in _OPEN_THOUGHT_TAGS:
                    pos = self._buf.find(open_tag)
                    if pos != -1 and (earliest_pos == -1 or pos < earliest_pos):
                        earliest_pos = pos
                        matched_open = open_tag
                        matched_close = close_tag

                if earliest_pos != -1:
                    if earliest_pos > 0:
                        out.append(("content", self._buf[:earliest_pos]))
                    self._buf = self._buf[earliest_pos + len(matched_open) :]
                    self._closing_tag = matched_close
                    continue

                keep = self._max_partial_suffix(self._buf, tuple(t[0] for t in _OPEN_THOUGHT_TAGS))
                emit_len = len(self._buf) - keep
                if emit_len > 0:
                    out.append(("content", self._buf[:emit_len]))
                    self._buf = self._buf[emit_len:]
                break
            else:
                pos = self._buf.find(self._closing_tag)
                if pos != -1:
                    if pos > 0:
                        out.append(("thought", self._buf[:pos]))
                    self._buf = self._buf[pos + len(self._closing_tag) :]
                    self._closing_tag = None
                    continue

                keep = self._max_partial_suffix(self._buf, (self._closing_tag,))
                emit_len = len(self._buf) - keep
                if emit_len > 0:
                    out.append(("thought", self._buf[:emit_len]))
                    self._buf = self._buf[emit_len:]
                break

        return out

    def flush(self) -> list[tuple[Literal["thought", "content"], str]]:
        if not self._buf:
            return []
        kind: Literal["thought", "content"] = "thought" if self._closing_tag is not None else "content"
        rem = self._buf
        self._buf = ""
        self._closing_tag = None
        return [(kind, rem)]


class _ThoughtStreamFilter:
    """Paragraph-buffered filter preventing English native CoT from leaking into live UI chunks."""

    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled
        self._pending: str = ""
        self._emitted_any: bool = False

    def feed(self, delta: str) -> list[str]:
        if not delta:
            return []
        if not self.enabled:
            self._emitted_any = True
            return [delta]

        self._pending += delta
        out: list[str] = []
        while "\n\n" in self._pending:
            para, rest = self._pending.split("\n\n", 1)
            self._pending = rest
            display_part, _ = split_english_cot(para, enabled=True)
            if display_part:
                prefix = "\n\n" if self._emitted_any else ""
                out.append(prefix + display_part)
                self._emitted_any = True
        return out

    def flush(self) -> list[str]:
        if not self._pending:
            return []
        rem = self._pending
        self._pending = ""
        if not self.enabled:
            self._emitted_any = True
            return [rem]
        display_part, _ = split_english_cot(rem, enabled=True)
        if not display_part:
            return []
        prefix = "\n\n" if self._emitted_any else ""
        self._emitted_any = True
        return [prefix + display_part]


_WIRE_TURN_SEPARATOR = "\n---\n"
_MERGEABLE_WIRE_ROLES = frozenset({"user", "assistant"})


def _merge_wire_content(
    prev_content: str | list[dict[str, Any]],
    curr_content: str | list[dict[str, Any]],
    *,
    text_type: str,
) -> str | list[dict[str, Any]]:
    """Safely join two adjacent same-role wire payloads with an explicit `\\n---\\n` divider."""
    if isinstance(prev_content, str) and isinstance(curr_content, str):
        if not prev_content:
            return curr_content
        if not curr_content:
            return prev_content
        return f"{prev_content}{_WIRE_TURN_SEPARATOR}{curr_content}"

    prev_parts = (
        ([{"type": text_type, "text": prev_content}] if prev_content else [])
        if isinstance(prev_content, str)
        else list(prev_content)
    )
    curr_parts = (
        ([{"type": text_type, "text": curr_content}] if curr_content else [])
        if isinstance(curr_content, str)
        else list(curr_content)
    )
    if not prev_parts:
        return curr_parts
    if not curr_parts:
        return prev_parts
    return prev_parts + [{"type": text_type, "text": _WIRE_TURN_SEPARATOR}] + curr_parts


def _normalize_openai_chat_messages(
    system_prompt: str,
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if system_prompt:
        out.append({"role": "system", "content": system_prompt})

    for msg in messages:
        role = str(msg.get("role", "user"))
        content = msg.get("content", "")
        if isinstance(content, list):
            parts: list[dict[str, Any]] = []
            for item in content:
                if not isinstance(item, dict):
                    parts.append({"type": "text", "text": str(item)})
                    continue
                itype = item.get("type")
                if itype in ("text", "input_text", "output_text"):
                    parts.append({"type": "text", "text": str(item.get("text", ""))})
                elif itype == "image_url":
                    img = item.get("image_url")
                    if isinstance(img, dict):
                        parts.append({"type": "image_url", "image_url": dict(img)})
                    elif isinstance(img, str):
                        parts.append({"type": "image_url", "image_url": {"url": img}})
                elif itype == "input_image":
                    img_url = item.get("image_url")
                    if isinstance(img_url, str):
                        parts.append({"type": "image_url", "image_url": {"url": img_url}})
                    elif isinstance(img_url, dict) and img_url.get("url"):
                        parts.append({"type": "image_url", "image_url": dict(img_url)})
                else:
                    parts.append(dict(item))
            norm_content: str | list[dict[str, Any]] = parts
        else:
            norm_content = str(content)

        if out and out[-1]["role"] == role and role in _MERGEABLE_WIRE_ROLES:
            out[-1]["content"] = _merge_wire_content(
                out[-1]["content"],
                norm_content,
                text_type="text",
            )
        else:
            out.append({"role": role, "content": norm_content})
    return out


def _normalize_openai_responses_input(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for msg in messages:
        role = str(msg.get("role", "user"))
        content = msg.get("content", "")
        text_type = "output_text" if role == "assistant" else "input_text"
        if isinstance(content, list):
            parts: list[dict[str, Any]] = []
            for item in content:
                if not isinstance(item, dict):
                    parts.append({"type": text_type, "text": str(item)})
                    continue
                itype = item.get("type")
                if itype in ("text", "input_text", "output_text"):
                    parts.append({"type": text_type, "text": str(item.get("text", ""))})
                elif itype == "image_url":
                    img = item.get("image_url")
                    url_val = img.get("url") if isinstance(img, dict) else img
                    if url_val:
                        parts.append({"type": "input_image", "image_url": str(url_val)})
                elif itype == "input_image":
                    img = item.get("image_url")
                    url_val = img.get("url") if isinstance(img, dict) else img
                    if url_val:
                        parts.append({"type": "input_image", "image_url": str(url_val)})
                else:
                    parts.append(dict(item))
            norm_content: str | list[dict[str, Any]] = parts
        else:
            norm_content = str(content)

        if items and items[-1]["role"] == role and role in _MERGEABLE_WIRE_ROLES:
            items[-1]["content"] = _merge_wire_content(
                items[-1]["content"],
                norm_content,
                text_type=text_type,
            )
        else:
            items.append({"role": role, "content": norm_content})
    return items


def _normalize_gemini_contents(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    contents: list[dict[str, Any]] = []
    for msg in messages:
        raw_role = str(msg.get("role", "user"))
        role = "model" if raw_role in ("assistant", "model") else "user"
        content = msg.get("content", "")
        parts: list[dict[str, Any]] = []
        if isinstance(content, list):
            for item in content:
                if not isinstance(item, dict):
                    parts.append({"text": str(item)})
                    continue
                if "inline_data" in item or "inlineData" in item:
                    parts.append(dict(item))
                    continue
                itype = item.get("type")
                if itype in ("text", "input_text", "output_text"):
                    parts.append({"text": str(item.get("text", ""))})
                elif itype in ("image_url", "input_image"):
                    img = item.get("image_url")
                    url_val = img.get("url") if isinstance(img, dict) else img
                    if isinstance(url_val, str):
                        m = _DATA_URI_EXTRACT_RE.match(url_val)
                        if m:
                            parts.append(
                                {
                                    "inline_data": {
                                        "mime_type": m.group("mime"),
                                        "data": m.group("b64"),
                                    }
                                }
                            )
                        else:
                            parts.append({"file_data": {"file_uri": url_val}})
                elif "text" in item:
                    parts.append({"text": str(item["text"])})
        else:
            parts.append({"text": str(content)})

        if parts:
            if contents and contents[-1]["role"] == role:
                contents[-1]["parts"].append({"text": _WIRE_TURN_SEPARATOR})
                contents[-1]["parts"].extend(parts)
            else:
                contents.append({"role": role, "parts": parts})
    return contents


def _parse_json_dict(raw: str | None) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def _parse_json_str_list(raw: str | None) -> list[str]:
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
        if not isinstance(parsed, list):
            return []
        return [str(item).strip() for item in parsed if str(item).strip()]
    except Exception:
        return []


async def resolve_provider_key(
    db: Database,
    secrets: SecretManager | None,
    prov_row: Any,
    *,
    purpose: str,
    model_id: str | None = None,
    requested_key_id: str | None = None,
    strict: bool = True,
) -> ResolvedProviderKey | None:
    """Resolve and decrypt the effective API key for a provider route.

    Resolution priority:
    1. Non-empty `requested_key_id`: exact enabled row in `provider_keys` owned by `prov_row["id"]`.
       If missing or disabled, logs a warning and falls back to the first enabled key group
       or legacy `providers.api_key_enc`.
    2. Empty `requested_key_id` with `model_id`: first enabled `provider_keys` row whose
       `models_json` includes `model_id` (seamless zero-config match for legacy routes).
    3. Otherwise first enabled `provider_keys` row (ordered by `sort_order, created_at, id`).
    4. Otherwise legacy `prov_row["api_key_enc"]`.

    Returns `None` only when `strict=False` and decryption fails or `secrets` is unavailable.
    Never logs plaintext API keys.
    """
    provider_id = str(prov_row["id"])
    key_rows = await db.fetchall(
        """
        SELECT id, provider_id, name, api_key_enc, models_json, sort_order, enabled
        FROM provider_keys
        WHERE provider_id = ?
        ORDER BY sort_order ASC, created_at ASC, id ASC
        """,
        (provider_id,),
    )
    enabled_rows = [r for r in key_rows if r["enabled"]]
    req_kid = (
        requested_key_id.strip()
        if isinstance(requested_key_id, str) and requested_key_id.strip()
        else None
    )

    selected_row: Any | None = None
    if req_kid is not None:
        matched = next((r for r in key_rows if str(r["id"]) == req_kid), None)
        if matched is not None and matched["enabled"]:
            selected_row = matched
        else:
            reason = "不存在或不属于该供应商" if matched is None else "已禁用"
            logger.warning(
                "Route '%s' requested provider_key_id='%s' for provider='%s', but key group %s; "
                "falling back to provider default key",
                purpose,
                req_kid,
                provider_id,
                reason,
            )
            if enabled_rows:
                selected_row = enabled_rows[0]
    else:
        if model_id:
            for r in enabled_rows:
                if model_id in _parse_json_str_list(r["models_json"]):
                    selected_row = r
                    break
        if selected_row is None and enabled_rows:
            selected_row = enabled_rows[0]

    if selected_row is not None:
        enc_val = selected_row["api_key_enc"]
        resolved_key_id: str | None = str(selected_row["id"])
        resolved_key_name: str | None = str(selected_row["name"])
    else:
        enc_val = prov_row["api_key_enc"]
        resolved_key_id = None
        resolved_key_name = None

    api_key: str | None = None
    if enc_val:
        if secrets is None:
            logger.warning(
                "Route '%s' (provider='%s', key_id=%s) has encrypted API key but SecretManager is unavailable",
                purpose,
                provider_id,
                resolved_key_id,
            )
            if strict:
                raise AppError(
                    "ERR_PROVIDER_SECRET_CORRUPTED",
                    f"供应商 '{prov_row['name']}' 无法解密 API Key（SecretManager 不可用）",
                    status_code=500,
                    detail={"provider_id": provider_id, "provider_key_id": resolved_key_id},
                )
            return None
        try:
            api_key = secrets.decrypt(enc_val)
        except Exception as exc:
            if strict:
                raise AppError(
                    "ERR_PROVIDER_SECRET_CORRUPTED",
                    f"供应商 '{prov_row['name']}' 的 API Key 解密失败",
                    status_code=500,
                    detail={
                        "provider_id": provider_id,
                        "provider_key_id": resolved_key_id,
                        "reason": str(exc),
                    },
                ) from exc
            logger.warning(
                "Failed to decrypt API key for route '%s' provider=%s key_id=%s: %s",
                purpose,
                provider_id,
                resolved_key_id,
                exc,
            )
            return None

    return ResolvedProviderKey(
        api_key=api_key,
        provider_key_id=resolved_key_id,
        provider_key_name=resolved_key_name,
    )


# ---------------------------------------------------------------------------
# Single-model connectivity test helpers (non-streaming, trace-free)
# ---------------------------------------------------------------------------

CHAT_TEST_PROTOCOLS = frozenset({"openai_chat", "openai_responses", "gemini_native"})
_MODEL_TEST_MESSAGES: tuple[dict[str, str], ...] = ({"role": "user", "content": "Reply with OK"},)
_MODEL_TEST_PARAMS: dict[str, Any] = {"max_tokens": 16, "temperature": 0}
_MODEL_TEST_PREVIEW_MAX_CHARS = 60
_URL_IN_TEXT_RE = re.compile(r"https?://[^\s'\"<>]+")
_URL_USERINFO_RE = re.compile(r"://[^/\s@]+@")


class _ModelTestError(Exception):
    """Pre-flight failure of `LLMClient.test_model`, converted into a structured `ok=False` result."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def _redact_diagnostic_text(raw: Any, limit: int = 240) -> str:
    """Redact URL query secrets and embedded URL credentials from free-form diagnostic text."""
    text = _URL_IN_TEXT_RE.sub(lambda m: redact_url_secrets(m.group(0)), str(raw or ""))
    text = _URL_USERINFO_RE.sub("://***@", text)
    return text.strip()[:limit]


def _extract_http_error_detail(resp: httpx.Response) -> str:
    """Extract a concise, redacted error snippet from an upstream HTTP response."""
    try:
        data: Any = resp.json()
    except Exception:
        data = None
    if isinstance(data, dict):
        err = data.get("error")
        if isinstance(err, dict):
            msg = err.get("message") or err.get("detail") or err.get("status") or err.get("type")
            if msg:
                return _redact_diagnostic_text(msg)
        elif isinstance(err, str) and err.strip():
            return _redact_diagnostic_text(err)
        for key in ("message", "detail"):
            val = data.get(key)
            if isinstance(val, str) and val.strip():
                return _redact_diagnostic_text(val)
    return _redact_diagnostic_text(resp.text)


def _join_text_parts(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            str(part.get("text"))
            for part in content
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        )
    return ""


def _extract_nonstream_reply(protocol: str, payload: Any) -> str | None:
    """Return reply text of a non-streaming chat response, or None when the shape is unrecognized.

    A recognized shape with no text (e.g. output truncated by `max_tokens`) yields "".
    """
    if not isinstance(payload, dict):
        return None
    if protocol == "openai_chat":
        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            return None
        message = choices[0].get("message")
        return _join_text_parts(message.get("content")) if isinstance(message, dict) else None
    if protocol == "openai_responses":
        if isinstance(payload.get("output_text"), str):
            return str(payload["output_text"])
        output = payload.get("output")
        if not isinstance(output, list):
            return None
        return "".join(
            _join_text_parts(item.get("content"))
            for item in output
            if isinstance(item, dict) and item.get("type", "message") == "message"
        )
    if protocol == "gemini_native":
        candidates = payload.get("candidates")
        if not isinstance(candidates, list) or not candidates or not isinstance(candidates[0], dict):
            return None
        content = candidates[0].get("content")
        parts = content.get("parts") if isinstance(content, dict) else None
        if not isinstance(parts, list):
            return ""
        return "".join(
            str(part["text"])
            for part in parts
            if isinstance(part, dict) and not part.get("thought") and isinstance(part.get("text"), str)
        )
    return None


async def _run_pre_request_guard(
    pre_request_guard: Callable[[], Any] | None,
) -> None:
    """Invoke an optional sync/async guard immediately before upstream HTTP dispatch."""
    if pre_request_guard is None:
        return
    res = pre_request_guard()
    if inspect.isawaitable(res):
        await res


class LLMClient:
    """Unified explicit HTTP LLM client (OpenAI Chat / OpenAI Responses / Gemini Native)."""

    def __init__(
        self,
        db: Database,
        secrets: SecretManager,
        wire_inspector: WireInspector,
        settings: Settings,
        http_client: httpx.AsyncClient | None = None,
        *,
        owns_http_client: bool = False,
        primary_retry_backoff_s: float = DEFAULT_PRIMARY_RETRY_BACKOFF_S,
    ) -> None:
        self.db = db
        self.secrets = secrets
        self.wire_inspector = wire_inspector
        self.settings = settings
        self._http_client = http_client
        self._owns_http_client = bool(owns_http_client)
        self.primary_retry_backoff_s = max(0.0, float(primary_retry_backoff_s))
        self._thinking_param_unsupported: set[tuple[str, str, str, str]] = set()

    async def aclose(self) -> None:
        """Close an owned HTTP client if present; externally shared clients stay managed by caller."""
        client = self._http_client
        if client is not None and self._owns_http_client:
            self._http_client = None
            if not client.is_closed:
                await client.aclose()

    async def resolve_route(self, purpose: str) -> ResolvedRoute:
        _reject_decision_only_purpose(purpose, caller="resolve_route")
        route_row = await self.db.fetchone(
            "SELECT purpose, provider_id, provider_key_id, model_id, params_json FROM model_routes WHERE purpose = ?",
            (purpose,),
        )
        provider_id = route_row["provider_id"] if route_row is not None else None
        provider_key_id = route_row["provider_key_id"] if route_row is not None else None
        model_id = route_row["model_id"] if route_row is not None else None
        route_params = _parse_json_dict(route_row["params_json"]) if route_row is not None else {}

        # chat_main strictly reads ONLY chat_main;
        # utility purposes fall back to utility_default;
        # chat_image_prompt and chat_assist fall back utility_default -> chat_main when unconfigured.
        if purpose != "chat_main" and purpose != "utility_default" and (not provider_id or not model_id):
            fallback_purposes = (
                ("utility_default", "chat_main")
                if purpose in ("chat_image_prompt", "chat_assist")
                else ("utility_default",)
            )
            for fb_purpose in fallback_purposes:
                fallback_row = await self.db.fetchone(
                    """
                    SELECT mr.provider_id, mr.provider_key_id, mr.model_id, mr.params_json
                    FROM model_routes mr
                    JOIN providers p ON p.id = mr.provider_id
                    WHERE mr.purpose = ?
                      AND mr.provider_id IS NOT NULL
                      AND mr.model_id IS NOT NULL
                      AND TRIM(mr.model_id) != ''
                      AND p.enabled = 1
                    """,
                    (fb_purpose,),
                )
                if fallback_row is not None and fallback_row["provider_id"] and fallback_row["model_id"]:
                    provider_id = fallback_row["provider_id"]
                    provider_key_id = fallback_row["provider_key_id"]
                    model_id = fallback_row["model_id"]
                    merged = _parse_json_dict(fallback_row["params_json"])
                    merged.update(route_params)
                    route_params = merged
                    break

        if not provider_id or not model_id:
            raise AppError(
                "ERR_MODEL_ROUTE_UNCONFIGURED",
                f"模型路由 '{purpose}' 尚未配置供应商或模型",
                status_code=400,
                detail={"purpose": purpose},
            )

        prov_row = await self.db.fetchone("SELECT * FROM providers WHERE id = ?", (provider_id,))
        if prov_row is None or not prov_row["enabled"]:
            raise AppError(
                "ERR_MODEL_ROUTE_UNCONFIGURED",
                f"模型路由 '{purpose}' 指向的供应商不可用或已禁用",
                status_code=400,
                detail={"purpose": purpose, "provider_id": provider_id},
            )

        resolved_key = await resolve_provider_key(
            self.db,
            self.secrets,
            prov_row,
            purpose=purpose,
            model_id=str(model_id),
            requested_key_id=provider_key_id,
            strict=True,
        )
        assert resolved_key is not None  # strict=True raises on decryption failure

        provider_dict: dict[str, Any] = {
            "id": prov_row["id"],
            "name": prov_row["name"],
            "protocol": prov_row["protocol"],
            "base_url": prov_row["base_url"],
            "api_key": resolved_key.api_key,
            "provider_key_id": resolved_key.provider_key_id,
            "provider_key_name": resolved_key.provider_key_name,
            "is_aether_tunnel": bool(prov_row["is_aether_tunnel"]),
            "extra_headers": _parse_json_dict(prov_row["extra_headers_json"]),
            "enabled": bool(prov_row["enabled"]),
        }
        return ResolvedRoute(
            provider=provider_dict,
            model_id=str(model_id),
            params=route_params,
            provider_key_id=resolved_key.provider_key_id,
            provider_key_name=resolved_key.provider_key_name,
        )

    async def resolve_explicit_route(
        self,
        provider_id: str,
        provider_key_id: str | None,
        model_id: str,
        *,
        purpose: str = "utility_default",
    ) -> ResolvedRoute:
        """Resolve an explicit (provider_id, provider_key_id, model_id) chat route with strict validation."""
        _reject_decision_only_purpose(purpose, caller="resolve_explicit_route")
        clean_provider_id = str(provider_id or "").strip()
        clean_model_id = str(model_id or "").strip()
        clean_key_id = (
            provider_key_id.strip()
            if isinstance(provider_key_id, str) and provider_key_id.strip()
            else None
        )
        if not clean_provider_id or not clean_model_id:
            raise AppError(
                "ERR_MODEL_ROUTE_UNCONFIGURED",
                f"显式模型路由 '{purpose}' 缺少供应商或模型 ID",
                status_code=400,
                detail={"purpose": purpose, "provider_id": clean_provider_id, "model_id": clean_model_id},
            )

        prov_row = await self.db.fetchone("SELECT * FROM providers WHERE id = ?", (clean_provider_id,))
        if prov_row is None or not prov_row["enabled"]:
            raise AppError(
                "ERR_MODEL_ROUTE_UNCONFIGURED",
                f"显式路由指向的供应商 '{clean_provider_id}' 不存在或已禁用",
                status_code=400,
                detail={"purpose": purpose, "provider_id": clean_provider_id},
            )

        protocol = str(prov_row["protocol"] or "").strip()
        if protocol not in ("openai_chat", "openai_responses", "gemini_native"):
            raise AppError(
                "ERR_UNSUPPORTED_PROTOCOL",
                f"显式路由不支持供应商协议: {protocol}",
                status_code=400,
                detail={"purpose": purpose, "provider_id": clean_provider_id, "protocol": protocol},
            )

        resolved_key = await resolve_provider_key(
            self.db,
            self.secrets,
            prov_row,
            purpose=purpose,
            model_id=clean_model_id,
            requested_key_id=clean_key_id,
            strict=True,
        )
        assert resolved_key is not None  # strict=True raises on decryption failure

        provider_dict: dict[str, Any] = {
            "id": prov_row["id"],
            "name": prov_row["name"],
            "protocol": protocol,
            "base_url": prov_row["base_url"],
            "api_key": resolved_key.api_key,
            "provider_key_id": resolved_key.provider_key_id,
            "provider_key_name": resolved_key.provider_key_name,
            "is_aether_tunnel": bool(prov_row["is_aether_tunnel"]),
            "extra_headers": _parse_json_dict(prov_row["extra_headers_json"]),
            "enabled": bool(prov_row["enabled"]),
        }
        return ResolvedRoute(
            provider=provider_dict,
            model_id=clean_model_id,
            params={},
            provider_key_id=resolved_key.provider_key_id,
            provider_key_name=resolved_key.provider_key_name,
        )

    async def resolve_fallback_route(
        self,
        purpose: str,
        primary_route: ResolvedRoute | None = None,
    ) -> ResolvedRoute | None:
        """Resolve an optional validated fallback route for `purpose`, with inheritance & loop guard.

        Rules:
        - `embedding` and `rerank` NEVER fall back to text models (always returns None).
        - Checks current route's `fallback_provider_id / fallback_provider_key_id / fallback_model_id`;
          for purposes other than `chat_main` and `utility_default`, inherits `utility_default`'s
          `fallback_*` when the route itself has no fallback configured.
        - Validates fallback provider `enabled = 1` and non-empty `fallback_model_id`.
        - Deduplicates resolved `(provider_id, resolved_key_id, model_id)` against `primary_route`
          to strictly prevent self-looping requests to the identical endpoint.
        """
        _reject_decision_only_purpose(purpose, caller="resolve_fallback_route")
        if purpose in _FALLBACK_FORBIDDEN_PURPOSES:
            return None

        if primary_route is None:
            primary_route = await self.resolve_route(purpose)

        async def _fetch_fallback_columns(target_purpose: str) -> tuple[str | None, str | None, str | None] | None:
            try:
                row = await self.db.fetchone(
                    """
                    SELECT fallback_provider_id, fallback_provider_key_id, fallback_model_id
                    FROM model_routes
                    WHERE purpose = ?
                    """,
                    (target_purpose,),
                )
            except sqlite3.OperationalError as exc:
                if "no such column" in str(exc).lower():
                    logger.warning(
                        "model_routes lacks fallback columns (pre-v8 schema); skipping fallback for purpose='%s'",
                        purpose,
                    )
                    return None
                raise
            if row is None:
                return (None, None, None)
            pid = str(row["fallback_provider_id"] or "").strip() or None
            kid = str(row["fallback_provider_key_id"] or "").strip() or None
            mid = str(row["fallback_model_id"] or "").strip() or None
            return (pid, kid, mid)

        own_cols = await _fetch_fallback_columns(purpose)
        if own_cols is None:
            return None
        fb_provider_id, fb_provider_key_id, fb_model_id = own_cols

        if bool(fb_provider_id) != bool(fb_model_id):
            logger.info(
                "Ignoring incomplete fallback config on purpose='%s' (provider_id=%r, model_id=%r)",
                purpose,
                fb_provider_id,
                fb_model_id,
            )
            fb_provider_id, fb_provider_key_id, fb_model_id = None, None, None

        if (not fb_provider_id or not fb_model_id) and purpose not in ("chat_main", "utility_default"):
            util_cols = await _fetch_fallback_columns("utility_default")
            if util_cols is None:
                return None
            u_pid, u_kid, u_mid = util_cols
            if bool(u_pid) != bool(u_mid):
                logger.info(
                    "Ignoring incomplete inherited utility_default fallback for purpose='%s' "
                    "(provider_id=%r, model_id=%r)",
                    purpose,
                    u_pid,
                    u_mid,
                )
                return None
            fb_provider_id, fb_provider_key_id, fb_model_id = u_pid, u_kid, u_mid

        if not fb_provider_id or not fb_model_id:
            return None

        prov_row = await self.db.fetchone("SELECT * FROM providers WHERE id = ?", (fb_provider_id,))
        if prov_row is None or not prov_row["enabled"]:
            logger.info(
                "Skipping fallback route for purpose='%s': fallback provider '%s' missing or disabled",
                purpose,
                fb_provider_id,
            )
            return None

        resolved_key = await resolve_provider_key(
            self.db,
            self.secrets,
            prov_row,
            purpose=f"{purpose}:fallback",
            model_id=fb_model_id,
            requested_key_id=fb_provider_key_id,
            strict=False,
        )
        if resolved_key is None:
            logger.info(
                "Skipping fallback route for purpose='%s': failed to resolve API key for provider '%s'",
                purpose,
                fb_provider_id,
            )
            return None

        primary_triple = (
            str(primary_route.provider.get("id") or ""),
            primary_route.provider_key_id,
            str(primary_route.model_id),
        )
        fallback_triple = (
            str(prov_row["id"]),
            resolved_key.provider_key_id,
            fb_model_id,
        )
        if primary_triple == fallback_triple:
            logger.info(
                "Skipping fallback route for purpose='%s': resolved target %s matches primary route",
                purpose,
                fallback_triple,
            )
            return None

        provider_dict: dict[str, Any] = {
            "id": prov_row["id"],
            "name": prov_row["name"],
            "protocol": prov_row["protocol"],
            "base_url": prov_row["base_url"],
            "api_key": resolved_key.api_key,
            "provider_key_id": resolved_key.provider_key_id,
            "provider_key_name": resolved_key.provider_key_name,
            "is_aether_tunnel": bool(prov_row["is_aether_tunnel"]),
            "extra_headers": _parse_json_dict(prov_row["extra_headers_json"]),
            "enabled": bool(prov_row["enabled"]),
        }
        return ResolvedRoute(
            provider=provider_dict,
            model_id=fb_model_id,
            params=dict(primary_route.params),
            provider_key_id=resolved_key.provider_key_id,
            provider_key_name=resolved_key.provider_key_name,
        )

    @staticmethod
    def _thinking_cache_key(provider: dict[str, Any], model_id: str) -> tuple[str, str, str, str]:
        return (
            str(provider.get("id") or ""),
            str(provider.get("protocol") or ""),
            str(provider.get("base_url") or "").strip().rstrip("/"),
            str(model_id),
        )

    @staticmethod
    def _apply_disable_thinking(protocol: str, body: dict[str, Any]) -> bool:
        """Inject protocol-native disable-thinking param if not already explicitly set.

        Returns True iff this call auto-injected a parameter into ``body``.
        """
        if protocol == "openai_responses":
            if "reasoning" not in body:
                body["reasoning"] = {"effort": "none"}
                return True
            return False

        if protocol == "openai_chat":
            if "reasoning_effort" not in body and "thinking" not in body:
                body["reasoning_effort"] = "none"
                return True
            return False

        if protocol == "gemini_native":
            camel_cfg = body.get("generationConfig")
            snake_cfg = body.get("generation_config")
            for cfg in (camel_cfg, snake_cfg):
                if isinstance(cfg, dict) and ("thinkingConfig" in cfg or "thinking_config" in cfg):
                    return False
            if isinstance(camel_cfg, dict):
                body["generationConfig"] = {**camel_cfg, "thinkingConfig": {"thinkingBudget": 0}}
                return True
            if camel_cfg is None and isinstance(snake_cfg, dict):
                body["generation_config"] = {**snake_cfg, "thinking_config": {"thinking_budget": 0}}
                return True
            if camel_cfg is None and snake_cfg is None:
                body["generationConfig"] = {"thinkingConfig": {"thinkingBudget": 0}}
                return True
            return False

        return False

    @staticmethod
    def _strip_auto_disable_thinking(protocol: str, body: dict[str, Any]) -> dict[str, Any]:
        """Return a shallow-copied request body with the auto-injected disable-thinking field stripped."""
        cleaned = dict(body)
        if protocol == "openai_responses":
            cleaned.pop("reasoning", None)
        elif protocol == "openai_chat":
            cleaned.pop("reasoning_effort", None)
        elif protocol == "gemini_native":
            for cfg_key, thinking_key in (
                ("generationConfig", "thinkingConfig"),
                ("generation_config", "thinking_config"),
            ):
                gen_cfg = cleaned.get(cfg_key)
                if isinstance(gen_cfg, dict) and thinking_key in gen_cfg:
                    new_gen_cfg = dict(gen_cfg)
                    new_gen_cfg.pop(thinking_key, None)
                    if new_gen_cfg:
                        cleaned[cfg_key] = new_gen_cfg
                    else:
                        cleaned.pop(cfg_key, None)
        return cleaned

    def _build_request_with_meta(
        self,
        *,
        provider: dict[str, Any],
        model_id: str,
        system_prompt: str,
        messages: list[dict[str, Any]],
        params: dict[str, Any],
        stream: bool = True,
        disable_thinking: bool | None = None,
    ) -> tuple[str, dict[str, str], dict[str, Any], bool]:
        protocol = provider["protocol"]
        base_url = str(provider["base_url"]).rstrip("/")
        if protocol == "gemini_native":
            base_url = normalize_gemini_base_url(base_url)
        api_key = provider.get("api_key")

        headers: dict[str, str] = {"Content-Type": "application/json"}
        if stream:
            headers["Accept"] = "text/event-stream"

        for hk, hv in (provider.get("extra_headers") or {}).items():
            headers[str(hk)] = str(hv)

        if protocol == "openai_chat":
            url = f"{base_url}/chat/completions"
            if api_key and not any(k.lower() == "authorization" for k in headers):
                headers["Authorization"] = f"Bearer {api_key}"
            body: dict[str, Any] = {
                "model": model_id,
                "messages": _normalize_openai_chat_messages(system_prompt, messages),
                "stream": stream,
            }
            for k, v in params.items():
                if k in _INTERNAL_PARAM_KEYS or v is None:
                    continue
                body[k] = v
        elif protocol == "openai_responses":
            url = f"{base_url}/responses"
            if api_key and not any(k.lower() == "authorization" for k in headers):
                headers["Authorization"] = f"Bearer {api_key}"
            body = {
                "model": model_id,
                "input": _normalize_openai_responses_input(messages),
                "stream": stream,
            }
            if system_prompt:
                body["instructions"] = system_prompt
            for k, v in params.items():
                if k in _INTERNAL_PARAM_KEYS or v is None:
                    continue
                if k == "max_tokens" and "max_output_tokens" not in params:
                    body["max_output_tokens"] = v
                else:
                    body[k] = v
        elif protocol == "gemini_native":
            clean_model = model_id[len("models/") :] if model_id.startswith("models/") else model_id
            action = "streamGenerateContent?alt=sse" if stream else "generateContent"
            url = f"{_gemini_models_base(base_url)}/{clean_model}:{action}"
            if api_key and not any(k.lower() == "x-goog-api-key" for k in headers):
                headers["x-goog-api-key"] = api_key
            body = {
                "contents": _normalize_gemini_contents(messages),
            }
            if system_prompt:
                body["systemInstruction"] = {"parts": [{"text": system_prompt}]}
            gen_cfg: dict[str, Any] = {}
            if (
                params.get("gemini_disable_safety") is True
                and not isinstance(params.get("safetySettings"), list)
            ):
                body["safetySettings"] = [
                    {"category": category, "threshold": "BLOCK_NONE"}
                    for category in _GEMINI_SAFETY_CATEGORIES
                ]
            for k, v in params.items():
                if k in _INTERNAL_PARAM_KEYS or v is None:
                    continue
                if k == "temperature":
                    gen_cfg["temperature"] = v
                elif k == "top_p":
                    gen_cfg["topP"] = v
                elif k == "max_tokens":
                    gen_cfg["maxOutputTokens"] = v
                elif k == "stop":
                    gen_cfg["stopSequences"] = v if isinstance(v, list) else [v]
                elif k in ("generationConfig", "generation_config") and isinstance(v, dict):
                    gen_cfg.update(v)
                else:
                    body[k] = v
            if gen_cfg:
                body["generationConfig"] = gen_cfg
        else:
            raise AppError(
                "ERR_UNSUPPORTED_PROTOCOL",
                f"不支持的供应商协议: {protocol}",
                status_code=400,
                detail={"protocol": protocol},
            )

        injected_disable_thinking = False
        effective_disable_thinking = (
            bool(params.get("disable_thinking", False))
            if disable_thinking is None
            else bool(disable_thinking)
        )
        if effective_disable_thinking:
            cache_key = self._thinking_cache_key(provider, model_id)
            if cache_key not in self._thinking_param_unsupported:
                injected_disable_thinking = self._apply_disable_thinking(protocol, body)

        return url, headers, body, injected_disable_thinking

    def _build_request(
        self,
        *,
        provider: dict[str, Any],
        model_id: str,
        system_prompt: str,
        messages: list[dict[str, Any]],
        params: dict[str, Any],
        stream: bool = True,
        disable_thinking: bool | None = None,
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        url, headers, body, _ = self._build_request_with_meta(
            provider=provider,
            model_id=model_id,
            system_prompt=system_prompt,
            messages=messages,
            params=params,
            stream=stream,
            disable_thinking=disable_thinking,
        )
        return url, headers, body

    def _extract_sse_events(
        self,
        protocol: str,
        event_name: str | None,
        payload: dict[str, Any],
        usage_out: dict[str, Any],
    ) -> tuple[list[tuple[Literal["thought", "content"], str]], str | None]:
        """Return ([(kind, text), ...], inline_error_message_or_none)."""
        if "error" in payload and payload["error"] and not any(
            k in payload for k in ("choices", "candidates", "delta", "output")
        ):
            err_val = payload["error"]
            if isinstance(err_val, dict):
                msg = err_val.get("message") or str(err_val)
            else:
                msg = str(err_val)
            return [], f"检测到上游流式错误负载: {msg[:240]}"

        events: list[tuple[Literal["thought", "content"], str]] = []

        if protocol == "openai_chat":
            if isinstance(payload.get("usage"), dict):
                usage_out.update(payload["usage"])
            choices = payload.get("choices")
            if isinstance(choices, list) and choices:
                first = choices[0] if isinstance(choices[0], dict) else {}
                delta = first.get("delta") if isinstance(first.get("delta"), dict) else None
                if delta is None and isinstance(first.get("message"), dict):
                    delta = first["message"]
                if isinstance(delta, dict):
                    for rkey in ("reasoning_content", "reasoning", "thought"):
                        rval = delta.get(rkey)
                        if isinstance(rval, str) and rval:
                            events.append(("thought", rval))
                    cval = delta.get("content")
                    if isinstance(cval, str) and cval:
                        events.append(("content", cval))
            return events, None

        if protocol == "openai_responses":
            etype = str(payload.get("type") or event_name or "")
            if etype in ("response.failed", "error"):
                err_obj = payload.get("error") or payload.get("response", {}).get("error") or payload
                return [], f"检测到 Responses 上游错误事件 ({etype}): {str(err_obj)[:240]}"
            if etype in ("response.reasoning_summary_text.delta", "response.reasoning_text.delta", "response.reasoning.delta"):
                delta_str = payload.get("delta")
                if isinstance(delta_str, str) and delta_str:
                    events.append(("thought", delta_str))
            elif etype == "response.output_text.delta":
                delta_str = payload.get("delta")
                if isinstance(delta_str, str) and delta_str:
                    events.append(("content", delta_str))
            elif etype == "response.completed":
                resp_obj = payload.get("response")
                if isinstance(resp_obj, dict) and isinstance(resp_obj.get("usage"), dict):
                    usage_out.update(resp_obj["usage"])
            elif "output" in payload and isinstance(payload["output"], list):
                # Non-streaming Responses JSON fallback
                if isinstance(payload.get("usage"), dict):
                    usage_out.update(payload["usage"])
                for item in payload["output"]:
                    if not isinstance(item, dict):
                        continue
                    itype = item.get("type")
                    if itype == "reasoning":
                        for s in item.get("summary") or []:
                            if isinstance(s, dict) and s.get("text"):
                                events.append(("thought", str(s["text"])))
                    elif itype == "message":
                        for c in item.get("content") or []:
                            if isinstance(c, dict) and c.get("text"):
                                events.append(("content", str(c["text"])))
            return events, None

        if protocol == "gemini_native":
            um = payload.get("usageMetadata")
            if isinstance(um, dict):
                usage_out.update(
                    {
                        "prompt_tokens": um.get("promptTokenCount", 0),
                        "completion_tokens": um.get("candidatesTokenCount", 0),
                        "total_tokens": um.get("totalTokenCount", 0),
                        "raw": um,
                    }
                )
            candidates = payload.get("candidates")
            if isinstance(candidates, list) and candidates:
                cand = candidates[0] if isinstance(candidates[0], dict) else {}
                content_obj = cand.get("content") if isinstance(cand.get("content"), dict) else {}
                for part in content_obj.get("parts") or []:
                    if not isinstance(part, dict):
                        continue
                    text_val = part.get("text")
                    if not isinstance(text_val, str) or not text_val:
                        continue
                    if part.get("thought") is True:
                        events.append(("thought", text_val))
                    else:
                        events.append(("content", text_val))
            return events, None

        return events, None

    async def _stream_single_attempt(
        self,
        *,
        purpose: str,
        resolved_route: ResolvedRoute,
        system_prompt: str,
        messages: list[dict[str, Any]],
        manifest: dict[str, Any] | Any,
        character_id: str | None,
        effective_params: dict[str, Any],
        cancel_event: asyncio.Event | None,
        disable_thinking: bool | None,
        trace_id: str,
        state: _AttemptState,
        prior_retries: int = 0,
        extra_trace_meta: dict[str, Any] | None = None,
        record_trace_on_error: bool = True,
        fallback_used: bool = False,
        primary_model_id: str | None = None,
        fallback_from_trace_id: str | None = None,
        start_mono: float | None = None,
        pre_request_guard: Callable[[], Any] | None = None,
    ) -> AsyncIterator[LLMStreamChunk]:
        provider, model_id, _route_params = resolved_route
        stream_flag = bool(effective_params.get("stream", True))
        timeout_s = float(effective_params.get("timeout_s", 120.0))
        connect_timeout_s = float(effective_params.get("connect_timeout_s", 15.0))
        first_token_timeout_s = _resolve_first_token_timeout_s(purpose, effective_params)
        eff_connect_timeout_s = (
            min(connect_timeout_s, first_token_timeout_s)
            if first_token_timeout_s is not None
            else connect_timeout_s
        )

        url, headers, body, injected_disable_thinking = self._build_request_with_meta(
            provider=provider,
            model_id=model_id,
            system_prompt=system_prompt,
            messages=messages,
            params=effective_params,
            stream=stream_flag,
            disable_thinking=disable_thinking,
        )

        # Last-moment immutable wire snapshot before HTTP dispatch
        wire_request: dict[str, Any] = {
            "url": redact_url_secrets(url),
            "method": "POST",
            "headers": redact_headers(headers),
            "body": body,
        }
        state.wire_request = wire_request

        filter_english_cot = False
        if provider.get("is_aether_tunnel"):
            cfg_flag = await self.db.get_config("aether_filter_english_cot", True)
            filter_english_cot = bool(cfg_flag)

        attempt_start = start_mono if start_mono is not None else time.monotonic()
        protocol = provider["protocol"]
        provider_id = provider["id"]

        trace_recorded = False
        retries_done = 0
        thinking_fallback_used = False

        async def _record(status: str, meta: dict[str, Any]) -> None:
            nonlocal trace_recorded
            if trace_recorded:
                return
            trace_recorded = True
            merged_meta = dict(meta)
            if thinking_fallback_used and "thinking_param_fallback" not in merged_meta:
                merged_meta["thinking_param_fallback"] = True
            if extra_trace_meta:
                for mk, mv in extra_trace_meta.items():
                    merged_meta.setdefault(mk, mv)
            await self.wire_inspector.record_trace(
                trace_id=trace_id,
                purpose=purpose,
                character_id=character_id,
                provider_id=provider_id,
                model_id=model_id,
                manifest=manifest,
                wire_request=wire_request,
                response_meta=merged_meta,
                status=status,
            )

        if cancel_event is not None and cancel_event.is_set():
            await _record("aborted", {"aborted": True, "latency_ms": 0})
            state.aborted_recorded = True
            raise asyncio.CancelledError("LLM call cancelled before dispatch")

        content_parts: list[str] = []
        raw_thought_parts: list[str] = []
        usage: dict[str, Any] = {}
        inline_splitter = _InlineThoughtSplitter()
        thought_filter = _ThoughtStreamFilter(enabled=filter_english_cot)
        prefix_buffer = _PseudoErrorPrefixBuffer()

        req_timeout = httpx.Timeout(timeout_s, connect=eff_connect_timeout_s)
        owned_client: httpx.AsyncClient | None = None
        client = self._http_client
        if client is None or client.is_closed:
            owned_client = httpx.AsyncClient(timeout=req_timeout)
            client = owned_client

        attempt_body = body
        attempt_injected = injected_disable_thinking
        pending_thinking_cache_key: tuple[str, str, str, str] | None = None

        got_first_token = False
        first_token_ms: int | None = None
        ft_deadline: float | None = (
            (time.monotonic() + first_token_timeout_s)
            if first_token_timeout_s is not None
            else None
        )

        def _mark_first_token() -> None:
            nonlocal got_first_token, first_token_ms
            if not got_first_token:
                got_first_token = True
                first_token_ms = int((time.monotonic() - attempt_start) * 1000)

        try:
            async with AsyncExitStack() as stack:
                response: httpx.Response | None = None
                while True:
                    wire_request = {
                        "url": redact_url_secrets(url),
                        "method": "POST",
                        "headers": redact_headers(headers),
                        "body": attempt_body,
                    }
                    state.wire_request = wire_request
                    attempt_stack = AsyncExitStack()
                    try:
                        await _run_pre_request_guard(pre_request_guard)
                        stream_cm = client.stream(
                            "POST", url, headers=headers, json=attempt_body, timeout=req_timeout
                        )
                        if ft_deadline is not None:
                            remaining = ft_deadline - time.monotonic()
                            if remaining <= 0:
                                raise _FirstTokenTimeout()
                            try:
                                async with _abort_on_cancel_event(cancel_event):
                                    resp = await asyncio.wait_for(
                                        attempt_stack.enter_async_context(stream_cm),
                                        timeout=remaining,
                                    )
                            except asyncio.TimeoutError as exc:
                                raise _FirstTokenTimeout() from exc
                        else:
                            async with _abort_on_cancel_event(cancel_event):
                                resp = await attempt_stack.enter_async_context(stream_cm)
                    except BaseException:
                        await attempt_stack.aclose()
                        raise
                    if resp.status_code in (400, 422) and attempt_injected:
                        try:
                            raw_err = await resp.aread()
                        finally:
                            await attempt_stack.aclose()
                        err_body = IncrementalUTF8Decoder().decode(raw_err, final=True)
                        pending_thinking_cache_key = self._thinking_cache_key(provider, model_id)
                        logger.info(
                            "Upstream returned HTTP %d with auto-injected disable_thinking param "
                            "(provider=%s, protocol=%s, model=%s, purpose=%s); "
                            "retrying once without it before caching unsupported. body=%s",
                            resp.status_code,
                            provider_id,
                            protocol,
                            model_id,
                            purpose,
                            err_body[:200],
                        )
                        attempt_body = self._strip_auto_disable_thinking(protocol, attempt_body)
                        attempt_injected = False
                        retries_done = 1
                        state.retries_done = retries_done
                        thinking_fallback_used = True
                        state.thinking_fallback_used = True
                        if cancel_event is not None and cancel_event.is_set():
                            latency_ms = int((time.monotonic() - attempt_start) * 1000)
                            await _record(
                                "aborted",
                                {
                                    "status_code": resp.status_code,
                                    "latency_ms": latency_ms,
                                    "aborted": True,
                                    "retries": prior_retries + retries_done,
                                },
                            )
                            state.aborted_recorded = True
                            raise asyncio.CancelledError(
                                "LLM call cancelled before disable_thinking fallback retry"
                            )
                        ft_deadline = (
                            (time.monotonic() + first_token_timeout_s)
                            if first_token_timeout_s is not None
                            else None
                        )
                        continue

                    stack.push_async_callback(attempt_stack.aclose)
                    response = resp
                    break

                assert response is not None
                elapsed_s = time.monotonic() - attempt_start
                status_code = response.status_code
                total_retries = prior_retries + retries_done

                if pending_thinking_cache_key is not None:
                    if status_code == 200:
                        self._thinking_param_unsupported.add(pending_thinking_cache_key)
                        logger.info(
                            "Cached unsupported disable_thinking route after retry succeeded "
                            "(provider=%s, protocol=%s, model=%s, purpose=%s)",
                            provider_id,
                            protocol,
                            model_id,
                            purpose,
                        )
                    else:
                        logger.info(
                            "Skipped caching unsupported disable_thinking route because retry returned HTTP %d "
                            "(provider=%s, protocol=%s, model=%s, purpose=%s)",
                            status_code,
                            provider_id,
                            protocol,
                            model_id,
                            purpose,
                        )

                if status_code != 200:
                    raw_err = await response.aread()
                    err_decoder = IncrementalUTF8Decoder()
                    err_body = err_decoder.decode(raw_err, final=True)
                    latency_ms = int((time.monotonic() - attempt_start) * 1000)

                    if status_code == 429:
                        bare = is_bare_429(status_code, response.headers, elapsed_s, err_body)
                        err_meta: dict[str, Any] = {
                            "status_code": 429,
                            "latency_ms": latency_ms,
                            "retries": total_retries,
                            "is_bare_429": bare,
                            "error": err_body[:1000],
                        }
                        state.error_meta = err_meta
                        if record_trace_on_error:
                            await _record("error", err_meta)
                        raise AppError(
                            "ERR_UPSTREAM_RATE_LIMITED",
                            "上游返回 429 限流/内容指纹保护，已严格 0 重试中止",
                            status_code=429,
                            detail={
                                "trace_id": trace_id,
                                "is_bare_429": bare,
                                "upstream_body": err_body[:500],
                            },
                        )

                    err_meta = {
                        "status_code": status_code,
                        "latency_ms": latency_ms,
                        "retries": total_retries,
                        "error": err_body[:1000],
                    }
                    state.error_meta = err_meta
                    if record_trace_on_error:
                        await _record("error", err_meta)
                    raise AppError(
                        "ERR_UPSTREAM_HTTP",
                        f"上游模型返回 HTTP {status_code}",
                        status_code=502,
                        detail={
                            "trace_id": trace_id,
                            "upstream_status": status_code,
                            "upstream_body": err_body[:500],
                        },
                    )

                content_type = (response.headers.get("content-type") or "").lower()
                is_sse = "text/event-stream" in content_type or stream_flag

                decoder = IncrementalUTF8Decoder()
                line_buf = ""
                current_event_name: str | None = None
                raw_non_sse_parts: list[str] = []
                saw_sse_data = False
                stream_error: str | None = None
                pseudo_preview: str = ""

                byte_iter = response.aiter_bytes().__aiter__()
                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        latency_ms = int((time.monotonic() - attempt_start) * 1000)
                        await _record(
                            "aborted",
                            {
                                "status_code": 200,
                                "latency_ms": latency_ms,
                                "aborted": True,
                                "partial_content_chars": sum(len(p) for p in content_parts),
                            },
                        )
                        state.aborted_recorded = True
                        raise asyncio.CancelledError("LLM stream cancelled by cancel_event")

                    try:
                        if not got_first_token and ft_deadline is not None:
                            remaining = ft_deadline - time.monotonic()
                            if remaining <= 0:
                                raise _FirstTokenTimeout()
                            try:
                                async with _abort_on_cancel_event(cancel_event):
                                    raw_chunk = await asyncio.wait_for(
                                        byte_iter.__anext__(),
                                        timeout=remaining,
                                    )
                            except asyncio.TimeoutError as exc:
                                raise _FirstTokenTimeout() from exc
                        else:
                            async with _abort_on_cancel_event(cancel_event):
                                raw_chunk = await byte_iter.__anext__()
                    except StopAsyncIteration:
                        break

                    decoded = decoder.decode(raw_chunk, final=False)
                    if not decoded:
                        continue

                    if not is_sse:
                        raw_non_sse_parts.append(decoded)
                        continue

                    line_buf += decoded
                    while "\n" in line_buf:
                        line, line_buf = line_buf.split("\n", 1)
                        line = line.rstrip("\r")
                        if not line:
                            current_event_name = None
                            continue
                        if line.startswith(":"):
                            continue
                        if line.startswith("event:"):
                            current_event_name = line[len("event:") :].strip()
                            continue
                        if line.startswith("data:"):
                            saw_sse_data = True
                            data_str = line[len("data:") :].strip()
                            if not data_str or data_str == "[DONE]":
                                continue
                            try:
                                payload = json.loads(data_str)
                            except json.JSONDecodeError:
                                logger.warning("Ignoring malformed SSE JSON chunk: %s", data_str[:160])
                                continue
                            if not isinstance(payload, dict):
                                continue

                            extracted, err_msg = self._extract_sse_events(
                                protocol, current_event_name, payload, usage
                            )
                            if err_msg is not None:
                                stream_error = err_msg
                                break

                            out_chunks, pseudo_err = _route_extracted_events(
                                extracted,
                                inline_splitter=inline_splitter,
                                thought_filter=thought_filter,
                                prefix_buffer=prefix_buffer,
                                raw_thought_parts=raw_thought_parts,
                                content_parts=content_parts,
                            )
                            if not got_first_token and pseudo_err is None:
                                if any(
                                    ch.kind in ("thought", "content") and bool(ch.delta.strip())
                                    for ch in out_chunks
                                ) or any(bool(text.strip()) for _k, text in extracted):
                                    _mark_first_token()
                            for ch in out_chunks:
                                state.emitted_any = True
                                yield ch
                            if pseudo_err is not None:
                                stream_error = pseudo_err
                                pseudo_preview = prefix_buffer.buffered_text[:500]
                                break
                        else:
                            raw_non_sse_parts.append(line)

                    if stream_error is not None:
                        break

                # Flush trailing UTF-8 bytes
                tail = decoder.decode(b"", final=True)
                if tail:
                    if is_sse:
                        line_buf += tail
                    else:
                        raw_non_sse_parts.append(tail)

                # Handle any remaining line without trailing newline
                if is_sse and line_buf.strip() and stream_error is None:
                    final_line = line_buf.strip()
                    if final_line.startswith("data:"):
                        saw_sse_data = True
                        data_str = final_line[len("data:") :].strip()
                        if data_str and data_str != "[DONE]":
                            try:
                                payload = json.loads(data_str)
                                if isinstance(payload, dict):
                                    extracted, err_msg = self._extract_sse_events(
                                        protocol, current_event_name, payload, usage
                                    )
                                    if err_msg is not None:
                                        stream_error = err_msg
                                    else:
                                        out_chunks, pseudo_err = _route_extracted_events(
                                            extracted,
                                            inline_splitter=inline_splitter,
                                            thought_filter=thought_filter,
                                            prefix_buffer=prefix_buffer,
                                            raw_thought_parts=raw_thought_parts,
                                            content_parts=content_parts,
                                        )
                                        for ch in out_chunks:
                                            state.emitted_any = True
                                            yield ch
                                        if pseudo_err is not None:
                                            stream_error = pseudo_err
                                            pseudo_preview = prefix_buffer.buffered_text[:500]
                            except json.JSONDecodeError:
                                raw_non_sse_parts.append(final_line)
                    else:
                        raw_non_sse_parts.append(final_line)

                # Non-SSE JSON or raw text fallback (e.g. proxy returned plain JSON/error on HTTP 200)
                if not saw_sse_data and raw_non_sse_parts and stream_error is None:
                    raw_body_text = "\n".join(raw_non_sse_parts).strip()
                    parsed_fallback: Any = None
                    try:
                        parsed_fallback = json.loads(raw_body_text)
                    except json.JSONDecodeError:
                        parsed_fallback = None

                    if isinstance(parsed_fallback, dict):
                        extracted, err_msg = self._extract_sse_events(protocol, None, parsed_fallback, usage)
                        if err_msg is not None:
                            stream_error = err_msg
                        elif extracted:
                            out_chunks, pseudo_err = _route_extracted_events(
                                extracted,
                                inline_splitter=inline_splitter,
                                thought_filter=thought_filter,
                                prefix_buffer=prefix_buffer,
                                raw_thought_parts=raw_thought_parts,
                                content_parts=content_parts,
                            )
                            for ch in out_chunks:
                                state.emitted_any = True
                                yield ch
                            if pseudo_err is not None:
                                stream_error = pseudo_err
                                pseudo_preview = prefix_buffer.buffered_text[:500]
                        else:
                            content_parts.append(raw_body_text)
                    elif isinstance(parsed_fallback, list):
                        for elem in parsed_fallback:
                            if not isinstance(elem, dict):
                                continue
                            extracted, err_msg = self._extract_sse_events(protocol, None, elem, usage)
                            if err_msg is not None:
                                stream_error = err_msg
                                break
                            out_chunks, pseudo_err = _route_extracted_events(
                                extracted,
                                inline_splitter=inline_splitter,
                                thought_filter=thought_filter,
                                prefix_buffer=prefix_buffer,
                                raw_thought_parts=raw_thought_parts,
                                content_parts=content_parts,
                            )
                            for ch in out_chunks:
                                state.emitted_any = True
                                yield ch
                            if pseudo_err is not None:
                                stream_error = pseudo_err
                                pseudo_preview = prefix_buffer.buffered_text[:500]
                                break
                    else:
                        content_parts.append(raw_body_text)

                # Flush inline splitter, pseudo-error prefix micro-buffer, and thought filter
                if stream_error is None:
                    for split_kind, split_text in inline_splitter.flush():
                        if split_kind == "thought":
                            raw_thought_parts.append(split_text)
                            for filtered_delta in thought_filter.feed(split_text):
                                state.emitted_any = True
                                yield LLMStreamChunk(kind="thought", delta=filtered_delta)
                        else:
                            emitted_list, pseudo_err = prefix_buffer.feed(split_text)
                            if pseudo_err is not None:
                                stream_error = pseudo_err
                                pseudo_preview = prefix_buffer.buffered_text[:500]
                                break
                            if emitted_list:
                                for flushed_t in thought_filter.flush():
                                    state.emitted_any = True
                                    yield LLMStreamChunk(kind="thought", delta=flushed_t)
                                for emitted in emitted_list:
                                    content_parts.append(emitted)
                                    state.emitted_any = True
                                    yield LLMStreamChunk(kind="content", delta=emitted)

                if stream_error is None:
                    emitted_list, pseudo_err = prefix_buffer.flush()
                    if pseudo_err is not None:
                        stream_error = pseudo_err
                        pseudo_preview = prefix_buffer.buffered_text[:500]
                    elif emitted_list:
                        for flushed_t in thought_filter.flush():
                            state.emitted_any = True
                            yield LLMStreamChunk(kind="thought", delta=flushed_t)
                        for emitted in emitted_list:
                            content_parts.append(emitted)
                            state.emitted_any = True
                            yield LLMStreamChunk(kind="content", delta=emitted)

                if stream_error is None:
                    for flushed_t in thought_filter.flush():
                        state.emitted_any = True
                        yield LLMStreamChunk(kind="thought", delta=flushed_t)

                latency_ms = int((time.monotonic() - attempt_start) * 1000)

                if stream_error is not None:
                    err_meta = {
                        "status_code": 200,
                        "latency_ms": latency_ms,
                        "retries": total_retries,
                        "pseudo_success_error": stream_error,
                    }
                    if pseudo_preview:
                        err_meta["raw_content_preview"] = pseudo_preview
                    state.error_meta = err_meta
                    if record_trace_on_error:
                        await _record("error", err_meta)
                    raise AppError(
                        "ERR_PSEUDO_SUCCESS_ERROR",
                        stream_error,
                        status_code=502,
                        detail={"trace_id": trace_id, "reason": stream_error},
                    )

                full_content = "".join(content_parts)
                pseudo_reason = detect_pseudo_success_error(full_content)
                if pseudo_reason is not None:
                    err_meta = {
                        "status_code": 200,
                        "latency_ms": latency_ms,
                        "retries": total_retries,
                        "pseudo_success_error": pseudo_reason,
                        "raw_content_preview": full_content[:500],
                    }
                    state.error_meta = err_meta
                    if record_trace_on_error:
                        await _record("error", err_meta)
                    raise AppError(
                        "ERR_PSEUDO_SUCCESS_ERROR",
                        pseudo_reason,
                        status_code=502,
                        detail={"trace_id": trace_id, "reason": pseudo_reason},
                    )

                full_raw_thought = "".join(raw_thought_parts)
                if not got_first_token and (full_content.strip() or full_raw_thought.strip()):
                    _mark_first_token()
                display_thought, raw_reasoning = split_english_cot(
                    full_raw_thought, enabled=filter_english_cot
                )

                result = LLMResult(
                    content=full_content,
                    thought_content=display_thought,
                    raw_reasoning=raw_reasoning,
                    trace_id=trace_id,
                    usage=usage,
                    provider_id=provider_id,
                    model_id=model_id,
                    latency_ms=latency_ms,
                    provider_key_id=resolved_route.provider_key_id,
                    provider_key_name=resolved_route.provider_key_name,
                    fallback_used=fallback_used,
                    primary_model_id=primary_model_id,
                    fallback_from_trace_id=fallback_from_trace_id,
                )

                ok_meta: dict[str, Any] = {
                    "status_code": 200,
                    "latency_ms": latency_ms,
                    "retries": total_retries,
                    "usage": usage,
                    "content_chars": len(full_content),
                    "thought_chars": len(display_thought),
                    "raw_reasoning": raw_reasoning,
                }
                if first_token_ms is not None:
                    ok_meta["first_token_ms"] = first_token_ms
                await _record("ok", ok_meta)
                yield LLMStreamChunk(kind="done", result=result)

        except asyncio.CancelledError:
            if not trace_recorded:
                latency_ms = int((time.monotonic() - attempt_start) * 1000)
                try:
                    await asyncio.shield(
                        _record(
                            "aborted",
                            {
                                "latency_ms": latency_ms,
                                "aborted": True,
                                "partial_content_chars": sum(len(p) for p in content_parts),
                            },
                        )
                    )
                    state.aborted_recorded = True
                except Exception:
                    pass
            raise
        except _FirstTokenTimeout as exc:
            latency_ms = int((time.monotonic() - attempt_start) * 1000)
            total_retries = prior_retries + retries_done
            limit_s = first_token_timeout_s if first_token_timeout_s is not None else 0.0
            err_meta = {
                "latency_ms": latency_ms,
                "retries": total_retries,
                "error": f"FirstTokenTimeout: >{limit_s:g}s without first token",
                "timeout_stage": "first_token",
                "first_token_timeout_s": limit_s,
            }
            state.error_meta = err_meta
            if record_trace_on_error:
                await _record("error", err_meta)
            raise AppError(
                "ERR_UPSTREAM_FIRST_TOKEN_TIMEOUT",
                f"上游模型首字生成超时（>{limit_s:g}s 未开始输出）",
                status_code=504,
                detail={
                    "trace_id": trace_id,
                    "first_token_timeout_s": limit_s,
                    "timeout_stage": "first_token",
                    "error_type": "FirstTokenTimeout",
                },
            ) from exc
        except AppError:
            raise
        except httpx.HTTPError as exc:
            latency_ms = int((time.monotonic() - attempt_start) * 1000)
            total_retries = prior_retries + retries_done
            err_meta = {
                "latency_ms": latency_ms,
                "retries": total_retries,
                "error": f"{type(exc).__name__}: {exc}",
            }
            if content_parts:
                err_meta["partial_content_chars"] = sum(len(p) for p in content_parts)
            state.error_meta = err_meta
            if record_trace_on_error:
                await _record("error", err_meta)
            raise AppError(
                "ERR_UPSTREAM_NETWORK",
                f"上游模型网络请求失败: {exc}",
                status_code=502,
                detail={"trace_id": trace_id, "error_type": type(exc).__name__},
            ) from exc
        finally:
            if owned_client is not None:
                await owned_client.aclose()

    async def stream_chat(
        self,
        *,
        purpose: str,
        system_prompt: str,
        messages: list[dict[str, Any]],
        manifest: dict[str, Any] | Any,
        character_id: str | None = None,
        params: dict[str, Any] | None = None,
        cancel_event: asyncio.Event | None = None,
        disable_thinking: bool | None = None,
        allow_fallback: bool = True,
        route_override: ResolvedRoute | None = None,
        pre_request_guard: Callable[[], Any] | None = None,
    ) -> AsyncIterator[LLMStreamChunk]:
        _reject_decision_only_purpose(purpose, caller="stream_chat")
        await _run_pre_request_guard(pre_request_guard)
        if route_override is not None:
            primary_route = route_override
            fallback_route = None
        else:
            primary_route = await self.resolve_route(purpose)
            fallback_route = (
                await self.resolve_fallback_route(purpose, primary_route)
                if allow_fallback
                else None
            )

        merged_params = dict(primary_route.params)
        if params:
            merged_params.update(params)

        primary_trace_id = f"tr_{uuid.uuid4().hex[:16]}"
        primary_start_mono = time.monotonic()
        primary_provider = primary_route.provider

        async def _record_primary_aborted(
            wire_request: dict[str, Any],
            retries_used: int,
            *,
            shield: bool = False,
        ) -> None:
            coro = self.wire_inspector.record_trace(
                trace_id=primary_trace_id,
                purpose=purpose,
                character_id=character_id,
                provider_id=primary_provider["id"],
                model_id=primary_route.model_id,
                manifest=manifest,
                wire_request=wire_request,
                response_meta={
                    "aborted": True,
                    "latency_ms": int((time.monotonic() - primary_start_mono) * 1000),
                    "retries": retries_used,
                },
                status="aborted",
            )
            if shield:
                try:
                    await asyncio.shield(coro)
                except Exception:
                    pass
            else:
                await coro

        # When no valid fallback target is configured:
        # - Preserve exact 0-retry behavior for HTTP 5xx, 429, httpx network/timeout errors, etc.
        # - Policy 2A: on ERR_UPSTREAM_FIRST_TOKEN_TIMEOUT (when not cancelled), run cancellable
        #   backoff and retry primary ONCE (total 2 attempts).
        if fallback_route is None:
            for attempt_idx in range(2):
                single_state = _AttemptState()
                try:
                    async for chunk in self._stream_single_attempt(
                        purpose=purpose,
                        resolved_route=primary_route,
                        system_prompt=system_prompt,
                        messages=messages,
                        manifest=manifest,
                        character_id=character_id,
                        effective_params=merged_params,
                        cancel_event=cancel_event,
                        disable_thinking=disable_thinking,
                        trace_id=primary_trace_id,
                        state=single_state,
                        prior_retries=attempt_idx,
                        record_trace_on_error=False,
                        start_mono=primary_start_mono,
                        pre_request_guard=pre_request_guard,
                    ):
                        yield chunk
                    return
                except asyncio.CancelledError:
                    raise
                except AppError as exc:
                    if exc.code == "ERR_STALE_WORLD_INCARNATION":
                        raise
                    retries_used = attempt_idx + single_state.retries_done
                    if cancel_event is not None and cancel_event.is_set():
                        await _record_primary_aborted(single_state.wire_request, retries_used)
                        raise asyncio.CancelledError("LLM call cancelled after primary failure")

                    if attempt_idx == 0 and exc.code == "ERR_UPSTREAM_FIRST_TOKEN_TIMEOUT":
                        await _run_pre_request_guard(pre_request_guard)
                        ft_limit_raw = (exc.detail or {}).get("first_token_timeout_s")
                        ft_limit = float(ft_limit_raw) if isinstance(ft_limit_raw, (int, float)) else 0.0
                        logger.warning(
                            "Primary LLM route hit first-token timeout without fallback "
                            "(purpose=%s, provider=%s, model=%s, limit=%.1fs); "
                            "retrying primary once after %.2fs backoff",
                            purpose,
                            primary_provider["id"],
                            primary_route.model_id,
                            ft_limit,
                            self.primary_retry_backoff_s,
                        )
                        try:
                            cancelled_sleep = await _sleep_cancellable(
                                self.primary_retry_backoff_s, cancel_event
                            )
                        except asyncio.CancelledError:
                            await _record_primary_aborted(
                                single_state.wire_request, retries_used, shield=True
                            )
                            raise
                        if cancelled_sleep:
                            await _record_primary_aborted(single_state.wire_request, retries_used)
                            raise asyncio.CancelledError(
                                "LLM call cancelled during first-token timeout retry backoff"
                            )
                        continue

                    err_meta: dict[str, Any] = {
                        **(single_state.error_meta or {}),
                        "latency_ms": int((time.monotonic() - primary_start_mono) * 1000),
                        "retries": retries_used,
                    }
                    if single_state.thinking_fallback_used:
                        err_meta.setdefault("thinking_param_fallback", True)
                    await self.wire_inspector.record_trace(
                        trace_id=primary_trace_id,
                        purpose=purpose,
                        character_id=character_id,
                        provider_id=primary_provider["id"],
                        model_id=primary_route.model_id,
                        manifest=manifest,
                        wire_request=single_state.wire_request,
                        response_meta=err_meta,
                        status="error",
                    )
                    raise
            return

        # Fallback target is active:
        # - Primary fast transient error (non-timeout network/5xx/408/HTTP 200 pseudo-error):
        #   short backoff + 1 same-route retry before fallback
        # - Primary timeouts (first-token or httpx ReadTimeout/ConnectTimeout/...), HTTP 429,
        #   and 401/403/404: strictly 0 same-route retry -> immediate fallback
        # - CancelledError / cancel_event: strictly never retry or fallback
        fallback_provider = fallback_route.provider
        last_primary_err: AppError | None = None
        last_primary_state = _AttemptState()
        primary_retries_used = 0
        primary_emitted_any = False

        for attempt_idx in range(2):
            state = _AttemptState()
            try:
                async for chunk in self._stream_single_attempt(
                    purpose=purpose,
                    resolved_route=primary_route,
                    system_prompt=system_prompt,
                    messages=messages,
                    manifest=manifest,
                    character_id=character_id,
                    effective_params=merged_params,
                    cancel_event=cancel_event,
                    disable_thinking=disable_thinking,
                    trace_id=primary_trace_id,
                    state=state,
                    prior_retries=attempt_idx,
                    record_trace_on_error=False,
                    start_mono=primary_start_mono,
                    pre_request_guard=pre_request_guard,
                ):
                    if chunk.kind in ("thought", "content"):
                        primary_emitted_any = True
                    yield chunk
                return
            except asyncio.CancelledError:
                raise
            except AppError as exc:
                if exc.code == "ERR_STALE_WORLD_INCARNATION":
                    raise
                last_primary_err = exc
                last_primary_state = state
                primary_retries_used = attempt_idx + state.retries_done

                if cancel_event is not None and cancel_event.is_set():
                    await _record_primary_aborted(last_primary_state.wire_request, primary_retries_used)
                    raise asyncio.CancelledError("LLM call cancelled after primary failure")

                if attempt_idx == 0 and _is_primary_transient_retryable(exc):
                    await _run_pre_request_guard(pre_request_guard)
                    logger.warning(
                        "Primary LLM route failed transiently (purpose=%s, provider=%s, model=%s, code=%s, msg=%s); "
                        "retrying primary once after %.2fs backoff before fallback",
                        purpose,
                        primary_provider["id"],
                        primary_route.model_id,
                        exc.code,
                        exc.message,
                        self.primary_retry_backoff_s,
                    )
                    try:
                        cancelled_sleep = await _sleep_cancellable(
                            self.primary_retry_backoff_s, cancel_event
                        )
                    except asyncio.CancelledError:
                        await _record_primary_aborted(
                            last_primary_state.wire_request, primary_retries_used, shield=True
                        )
                        raise
                    if cancelled_sleep:
                        await _record_primary_aborted(last_primary_state.wire_request, primary_retries_used)
                        raise asyncio.CancelledError("LLM call cancelled during primary retry backoff")

                    await _run_pre_request_guard(pre_request_guard)

                    if primary_emitted_any:
                        yield LLMStreamChunk(
                            kind="reset",
                            meta={
                                "reason": exc.message,
                                "fallback_used": False,
                                "from_model": primary_route.model_id,
                                "to_model": primary_route.model_id,
                                "from_provider_name": primary_provider["name"],
                                "to_provider_name": primary_provider["name"],
                                "primary_error_code": exc.code,
                            },
                        )
                        primary_emitted_any = False
                    continue
                break

        assert last_primary_err is not None
        if cancel_event is not None and cancel_event.is_set():
            await _record_primary_aborted(last_primary_state.wire_request, primary_retries_used)
            raise asyncio.CancelledError("LLM call cancelled before fallback dispatch")

        await _run_pre_request_guard(pre_request_guard)

        primary_error_code = last_primary_err.code
        primary_error_status = _extract_error_status(last_primary_err)
        primary_trace_meta: dict[str, Any] = {
            **(last_primary_state.error_meta or {}),
            "latency_ms": int((time.monotonic() - primary_start_mono) * 1000),
            "retries": primary_retries_used,
            "attempt_role": "primary",
            "fallback_triggered": True,
            "fallback_target": {
                "provider_id": fallback_provider["id"],
                "provider_name": fallback_provider["name"],
                "provider_key_id": fallback_route.provider_key_id,
                "model_id": fallback_route.model_id,
            },
        }
        if last_primary_state.thinking_fallback_used:
            primary_trace_meta.setdefault("thinking_param_fallback", True)

        await self.wire_inspector.record_trace(
            trace_id=primary_trace_id,
            purpose=purpose,
            character_id=character_id,
            provider_id=primary_provider["id"],
            model_id=primary_route.model_id,
            manifest=manifest,
            wire_request=last_primary_state.wire_request,
            response_meta=primary_trace_meta,
            status="error",
        )

        logger.warning(
            "Switching purpose='%s' to fallback model: primary=(%s, %s, code=%s, status=%s, retries=%d) -> "
            "fallback=(%s, %s)",
            purpose,
            primary_provider["id"],
            primary_route.model_id,
            primary_error_code,
            primary_error_status,
            primary_retries_used,
            fallback_provider["id"],
            fallback_route.model_id,
        )

        yield LLMStreamChunk(
            kind="reset",
            meta={
                "reason": last_primary_err.message,
                "fallback_used": True,
                "from_model": primary_route.model_id,
                "to_model": fallback_route.model_id,
                "from_provider_name": primary_provider["name"],
                "to_provider_name": fallback_provider["name"],
                "primary_error_code": primary_error_code,
                "primary_error_status": primary_error_status,
                "primary_trace_id": primary_trace_id,
            },
        )

        fallback_params = _isolate_fallback_params(
            merged_params,
            primary_protocol=str(primary_provider["protocol"]),
            fallback_protocol=str(fallback_provider["protocol"]),
        )
        fallback_trace_id = f"tr_{uuid.uuid4().hex[:16]}"
        fallback_extra_meta: dict[str, Any] = {
            "attempt_role": "fallback",
            "fallback_used": True,
            "fallback_from_trace_id": primary_trace_id,
            "primary_provider_id": primary_provider["id"],
            "primary_provider_name": primary_provider["name"],
            "primary_model_id": primary_route.model_id,
            "primary_error_code": primary_error_code,
            "primary_error_status": primary_error_status,
        }
        fallback_state = _AttemptState()

        try:
            async for chunk in self._stream_single_attempt(
                purpose=purpose,
                resolved_route=fallback_route,
                system_prompt=system_prompt,
                messages=messages,
                manifest=manifest,
                character_id=character_id,
                effective_params=fallback_params,
                cancel_event=cancel_event,
                disable_thinking=disable_thinking,
                trace_id=fallback_trace_id,
                state=fallback_state,
                extra_trace_meta=fallback_extra_meta,
                record_trace_on_error=True,
                fallback_used=True,
                primary_model_id=primary_route.model_id,
                fallback_from_trace_id=primary_trace_id,
                pre_request_guard=pre_request_guard,
            ):
                yield chunk
        except AppError as fb_exc:
            if fb_exc.code == "ERR_STALE_WORLD_INCARNATION":
                raise
            detail = dict(fb_exc.detail) if isinstance(fb_exc.detail, dict) else {}
            detail.setdefault("fallback_used", True)
            detail.setdefault("fallback_from_trace_id", primary_trace_id)
            detail.setdefault("primary_error_code", primary_error_code)
            detail.setdefault("primary_error_status", primary_error_status)
            fb_exc.detail = detail
            raise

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
        disable_thinking: bool | None = None,
        allow_fallback: bool = True,
        route_override: ResolvedRoute | None = None,
        pre_request_guard: Callable[[], Any] | None = None,
    ) -> LLMResult:
        final_result: LLMResult | None = None
        async for chunk in self.stream_chat(
            purpose=purpose,
            system_prompt=system_prompt,
            messages=messages,
            manifest=manifest,
            character_id=character_id,
            params=params,
            cancel_event=cancel_event,
            disable_thinking=disable_thinking,
            allow_fallback=allow_fallback,
            route_override=route_override,
            pre_request_guard=pre_request_guard,
        ):
            if chunk.kind == "done" and chunk.result is not None:
                final_result = chunk.result

        if final_result is None:
            raise AppError(
                "ERR_UPSTREAM_EMPTY",
                "上游模型流未返回完整结果",
                status_code=502,
            )
        return final_result

    async def probe_provider(
        self,
        provider_id: str,
        *,
        key_id: str | None = None,
    ) -> dict[str, Any]:
        """Probe remote provider /models (and /health when relay tunnel mode is enabled) WITHOUT modifying DB."""
        prov_row = await self.db.fetchone("SELECT * FROM providers WHERE id = ?", (provider_id,))
        if prov_row is None:
            raise AppError(
                "ERR_PROVIDER_NOT_FOUND",
                f"供应商 '{provider_id}' 不存在",
                status_code=404,
                detail={"provider_id": provider_id},
            )

        protocol = prov_row["protocol"]
        is_gemini_protocol = protocol in ("gemini_native", "decision_gemini")
        base_url = str(prov_row["base_url"]).rstrip("/")
        if protocol == "gemini_native":
            base_url = normalize_gemini_base_url(base_url)
        elif protocol == "decision_gemini":
            base_url = _normalize_gemini_decision_base_for_models(base_url)
        elif protocol == "decision_systemone":
            base_url = _normalize_systemone_base_for_models(base_url)
        is_aether = bool(prov_row["is_aether_tunnel"])
        extra_headers = _parse_json_dict(prov_row["extra_headers_json"])

        resolved_key_id: str | None = None
        resolved_key_name: str | None = None
        api_key: str | None = None

        if key_id is not None:
            clean_key_id = key_id.strip()
            key_row = await self.db.fetchone(
                "SELECT * FROM provider_keys WHERE id = ? AND provider_id = ?",
                (clean_key_id, provider_id),
            )
            if key_row is None:
                raise AppError(
                    "ERR_PROVIDER_KEY_NOT_FOUND",
                    f"供应商 '{provider_id}' 下不存在 Key 分组 '{clean_key_id}'",
                    status_code=404,
                    detail={"provider_id": provider_id, "key_id": clean_key_id},
                )
            resolved_key_id = str(key_row["id"])
            resolved_key_name = str(key_row["name"])
            if key_row["api_key_enc"]:
                try:
                    api_key = self.secrets.decrypt(key_row["api_key_enc"])
                except Exception as exc:
                    raise AppError(
                        "ERR_PROVIDER_SECRET_CORRUPTED",
                        f"Key 分组 '{resolved_key_name}' 的 API Key 解密失败",
                        status_code=500,
                        detail={
                            "provider_id": provider_id,
                            "provider_key_id": resolved_key_id,
                            "reason": str(exc),
                        },
                    ) from exc
        else:
            resolved = await resolve_provider_key(
                self.db,
                self.secrets,
                prov_row,
                purpose="probe",
                strict=True,
            )
            if resolved is not None:
                api_key = resolved.api_key
                resolved_key_id = resolved.provider_key_id
                resolved_key_name = resolved.provider_key_name

        headers: dict[str, str] = {str(k): str(v) for k, v in extra_headers.items()}
        if is_gemini_protocol:
            if api_key and not any(k.lower() == "x-goog-api-key" for k in headers):
                headers["x-goog-api-key"] = api_key
        else:
            if api_key and not any(k.lower() == "authorization" for k in headers):
                headers["Authorization"] = f"Bearer {api_key}"

        models_url = (
            _gemini_models_base(base_url)
            if is_gemini_protocol
            else _append_models_endpoint(base_url)
        )
        models: list[str] = []
        health_info: dict[str, Any] | None = None
        error_msg: str | None = None
        ok = False

        probe_timeout = httpx.Timeout(15.0, connect=8.0)
        owned_client: httpx.AsyncClient | None = None
        client = self._http_client
        if client is None or client.is_closed:
            owned_client = httpx.AsyncClient(timeout=probe_timeout)
            client = owned_client

        try:
            try:
                resp = await client.get(models_url, headers=headers, timeout=probe_timeout)
                if resp.status_code == 200:
                    data = resp.json()
                    if is_gemini_protocol and isinstance(data, dict) and isinstance(data.get("models"), list):
                        for item in data["models"]:
                            if isinstance(item, dict) and item.get("name"):
                                name = str(item["name"])
                                models.append(name[len("models/") :] if name.startswith("models/") else name)
                    elif isinstance(data, dict) and isinstance(data.get("data"), list):
                        for item in data["data"]:
                            if isinstance(item, dict) and item.get("id"):
                                models.append(str(item["id"]))
                            elif isinstance(item, str):
                                models.append(item)
                    elif isinstance(data, list):
                        for item in data:
                            if isinstance(item, dict) and item.get("id"):
                                models.append(str(item["id"]))
                            elif isinstance(item, str):
                                models.append(item)
                    ok = True
                else:
                    raw_err_text = str(resp.text or "")
                    if api_key:
                        raw_err_text = raw_err_text.replace(api_key, "[REDACTED]")
                    detail = _redact_diagnostic_text(raw_err_text, limit=300)
                    error_msg = f"GET /models 返回 HTTP {resp.status_code}: {detail}"
            except Exception as exc:
                raw_exc_text = str(exc)
                if api_key:
                    raw_exc_text = raw_exc_text.replace(api_key, "[REDACTED]")
                err_txt = _redact_diagnostic_text(raw_exc_text, limit=300)
                error_msg = f"探测 /models 失败: {err_txt}"

            if is_aether:
                parsed = urlsplit(base_url)
                if parsed.scheme and parsed.netloc:
                    health_url = f"{parsed.scheme}://{parsed.netloc}/health"
                    try:
                        hresp = await client.get(health_url, headers=headers, timeout=probe_timeout)
                        try:
                            hdata: Any = hresp.json()
                        except Exception:
                            hdata = hresp.text[:300]
                        health_info = {
                            "ok": hresp.status_code == 200,
                            "status_code": hresp.status_code,
                            "data": hdata,
                        }
                        if not ok and hresp.status_code == 200:
                            ok = True
                    except Exception as exc:
                        health_info = {"ok": False, "error": str(exc)}
        finally:
            if owned_client is not None:
                await owned_client.aclose()

        probe_result: dict[str, Any] = {
            "ok": ok,
            "models": models,
            "health": health_info,
            "error": error_msg,
        }
        if resolved_key_id is not None:
            probe_result["key_id"] = resolved_key_id
            probe_result["key_name"] = resolved_key_name
        return probe_result

    async def _resolve_test_model_provider(
        self,
        provider_id: str,
        model_id: str,
        key_id: str | None,
    ) -> tuple[dict[str, Any], str | None]:
        """Resolve `(provider_dict, effective_key_id)` for `test_model`; raises `_ModelTestError`.

        An explicit `key_id` is used strictly (must exist, belong to the provider and be enabled);
        it never silently falls back to another key group.
        """
        prov_row = await self.db.fetchone("SELECT * FROM providers WHERE id = ?", (provider_id,))
        if prov_row is None:
            raise _ModelTestError("供应商不存在", status_code=404)
        protocol = str(prov_row["protocol"])
        if protocol not in CHAT_TEST_PROTOCOLS:
            raise _ModelTestError(f"协议 '{protocol}' 不支持对话连通测试")
        if not model_id:
            raise _ModelTestError("模型 ID 不能为空")

        if key_id is not None:
            key_row = await self.db.fetchone(
                "SELECT id, name, api_key_enc, enabled FROM provider_keys WHERE id = ? AND provider_id = ?",
                (key_id, provider_id),
            )
            if key_row is None:
                raise _ModelTestError(f"供应商下不存在 Key 分组 '{key_id}'", status_code=404)
            if not key_row["enabled"]:
                raise _ModelTestError(f"Key 分组 '{key_row['name']}' 已禁用，请先启用后再测试")
            api_key: str | None = None
            if key_row["api_key_enc"]:
                try:
                    api_key = self.secrets.decrypt(key_row["api_key_enc"])
                except Exception as exc:
                    raise _ModelTestError(f"Key 分组 '{key_row['name']}' 的 API Key 解密失败") from exc
            effective_key_id: str | None = key_id
        else:
            resolved = await resolve_provider_key(
                self.db,
                self.secrets,
                prov_row,
                purpose="model_test",
                model_id=model_id,
                strict=False,
            )
            if resolved is None:
                raise _ModelTestError("供应商 API Key 解密失败或密钥不可用")
            api_key = resolved.api_key
            effective_key_id = resolved.provider_key_id

        provider = {
            "id": str(prov_row["id"]),
            "name": str(prov_row["name"]),
            "protocol": protocol,
            "base_url": str(prov_row["base_url"]),
            "api_key": api_key,
            "extra_headers": _parse_json_dict(prov_row["extra_headers_json"]),
        }
        return provider, effective_key_id

    async def test_model(
        self,
        provider_id: str,
        model_id: str,
        *,
        key_id: str | None = None,
        timeout_s: float = 15.0,
    ) -> dict[str, Any]:
        """Pure non-streaming single-model connectivity check for chat protocols.

        Sends a minimal "Reply with OK" request through the real protocol URL/headers/body builder.
        Never raises, never records wire traces, never touches conversation state; every failure
        (pre-flight, timeout, non-200, HTTP 200 error body, malformed body) returns `ok=False`.
        """
        clean_model_id = str(model_id or "").strip()
        clean_key_id = key_id.strip() if isinstance(key_id, str) and key_id.strip() else None
        result: dict[str, Any] = {
            "ok": False,
            "mode": "chat",
            "provider_id": provider_id,
            "key_id": clean_key_id,
            "model_id": clean_model_id,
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

        try:
            provider, effective_key_id = await self._resolve_test_model_provider(
                provider_id, clean_model_id, clean_key_id
            )
        except _ModelTestError as exc:
            result.update(error=str(exc), status_code=exc.status_code)
            return result
        result["key_id"] = effective_key_id
        protocol = provider["protocol"]

        eff_timeout = max(1.0, float(timeout_s))
        req_timeout = httpx.Timeout(eff_timeout, connect=min(5.0, eff_timeout))
        owned_client: httpx.AsyncClient | None = None
        client = self._http_client
        if client is None or client.is_closed:
            owned_client = httpx.AsyncClient(timeout=req_timeout)
            client = owned_client

        start = time.monotonic()
        retried_without_params = False
        try:
            # Some models reject `max_tokens` / `temperature=0` (e.g. reasoning models): retry once bare.
            for attempt_params in (_MODEL_TEST_PARAMS, {}):
                url, headers, body, _ = self._build_request_with_meta(
                    provider=provider,
                    model_id=clean_model_id,
                    system_prompt="",
                    messages=[dict(m) for m in _MODEL_TEST_MESSAGES],
                    params=dict(attempt_params),
                    stream=False,
                    disable_thinking=False,
                )
                result["endpoint_url"] = redact_url_secrets(url)
                resp = await client.post(url, headers=headers, json=body, timeout=req_timeout)
                if resp.status_code in (400, 422) and attempt_params:
                    logger.info(
                        "test_model: provider=%s model=%s rejected minimal params with HTTP %d; retrying bare",
                        provider["id"],
                        clean_model_id,
                        resp.status_code,
                    )
                    retried_without_params = True
                    continue
                break
        except httpx.TimeoutException as exc:
            result.update(
                latency_ms=int((time.monotonic() - start) * 1000),
                error=f"请求超时（{eff_timeout:g}s，{type(exc).__name__}）",
            )
            return result
        except Exception as exc:
            result.update(
                latency_ms=int((time.monotonic() - start) * 1000),
                error=f"请求失败（{type(exc).__name__}）: {_redact_diagnostic_text(exc)}",
            )
            return result
        finally:
            if owned_client is not None:
                await owned_client.aclose()

        latency_ms = int((time.monotonic() - start) * 1000)
        result.update(latency_ms=latency_ms, status_code=resp.status_code)
        if resp.status_code != 200:
            detail = _extract_http_error_detail(resp)
            result["error"] = (
                f"上游返回 HTTP {resp.status_code}: {detail}" if detail else f"上游返回 HTTP {resp.status_code}"
            )
            return result

        try:
            payload: Any = resp.json()
        except Exception:
            result["error"] = "上游返回 200 但响应不是合法 JSON"
            return result
        if isinstance(payload, dict) and payload.get("error"):
            result["error"] = f"上游返回 200 但响应体为错误: {_extract_http_error_detail(resp)}"
            return result

        reply = _extract_nonstream_reply(protocol, payload)
        if reply is None:
            result["error"] = "上游返回 200 但响应结构无法识别（请检查协议类型与 Base URL）"
            return result
        pseudo_error = detect_pseudo_success_error(reply)
        if pseudo_error is not None:
            result["error"] = pseudo_error
            return result

        preview = reply.strip()[:_MODEL_TEST_PREVIEW_MAX_CHARS]
        notes: list[str] = []
        if not preview:
            notes.append("模型未返回文本，可能被 max_tokens 截断")
        if retried_without_params:
            notes.append("上游不接受 max_tokens/temperature，已按默认参数重试")
        result.update(
            ok=True,
            reply_preview=preview or None,
            message=f"已连通 · {latency_ms} ms" + (f"（{'；'.join(notes)}）" if notes else ""),
        )
        return result
