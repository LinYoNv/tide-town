"""Cross-client PushDispatcher (Web WS -> Native APK WS ACK -> ntfy fallback) and config storage."""

from __future__ import annotations

import asyncio
import base64
import inspect
import json
import logging
import math
import re
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any
from urllib.parse import quote
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx

from app.config import AppError, Settings
from app.db.crypto import ENC_PREFIX, SecretManager, mask_secret_tail
from app.db.database import Database, utc_now_iso
from app.db.migrations import BUILTIN_TIDE_TOWN_META, BUILTIN_TIDE_TOWN_WORLD_ID
from app.world.map_service import get_active_world_id

logger = logging.getLogger(__name__)

PROACTIVE_CONFIG_KEY = "proactive_config"
USER_REST_SILENCE_KEY = "user_rest_silence_until"
PROACTIVE_RUNTIME_STATE_KEY = "proactive_runtime_state"

VALID_INTENSITIES = frozenset({"restrained", "balanced", "clingy"})
_HHMM_RE = re.compile(r"^([01]\d|2[0-3]):([0-5]\d)$")
_TOPIC_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")

DEFAULT_PROACTIVE_CONFIG: dict[str, Any] = {
    "enabled": True,
    "quiet_start": "23:30",
    "quiet_end": "08:00",
    "intensity": "balanced",
    "daily_limit_per_char": 4,
    "unanswered_pause_after": 2,
    "cooldown_minutes": 10,
    "persona_judge_min_score": 70,
    "ntfy_enabled": True,
    "ntfy_url": "http://127.0.0.1:8415",
    "ntfy_topic": "",
    "public_base_url": "",
    "ntfy_token_enc": None,
    "character_enabled": {},
    "native_apk_push_enabled": True,
    "town_event_push_enabled": True,
    "ack_timeout_seconds": 20.0,
    "base_interval_minutes": 120,
}


def _encode_http_header_value(value: str) -> str:
    """Safely encode HTTP header value (strip CRLF; RFC 2047 UTF-8 Base64 for non-ASCII)."""
    cleaned = value.replace("\r", " ").replace("\n", " ").strip()
    if not cleaned:
        return ""
    try:
        cleaned.encode("ascii")
        return cleaned
    except UnicodeEncodeError:
        b64 = base64.b64encode(cleaned.encode("utf-8")).decode("ascii")
        return f"=?UTF-8?B?{b64}?="


def _validate_hhmm(value: str, field_name: str) -> str:
    s = str(value).strip()
    if not _HHMM_RE.fullmatch(s):
        raise AppError(
            "ERR_INVALID_PROACTIVE_CONFIG",
            f"{field_name} 必须为 HH:MM（24 小时制）格式，当前值：{value!r}",
            status_code=400,
            detail={"field": field_name, "value": value},
        )
    return s


def _validate_optional_http_url(value: str, field_name: str) -> str:
    s = str(value).strip().rstrip("/")
    if not s:
        return ""
    if not (s.startswith("http://") or s.startswith("https://")):
        raise AppError(
            "ERR_INVALID_PROACTIVE_CONFIG",
            f"{field_name} 必须以 http:// 或 https:// 开头",
            status_code=400,
            detail={"field": field_name},
        )
    return s


def _validate_optional_topic(value: str) -> str:
    s = str(value).strip().strip("/")
    if not s:
        return ""
    if not _TOPIC_RE.fullmatch(s):
        raise AppError(
            "ERR_INVALID_PROACTIVE_CONFIG",
            "ntfy_topic 仅支持字母、数字、点、下划线和连字符（1~128 字符）",
            status_code=400,
            detail={"field": "ntfy_topic"},
        )
    return s


def _merge_proactive_defaults(raw: Any) -> dict[str, Any]:
    merged: dict[str, Any] = dict(DEFAULT_PROACTIVE_CONFIG)
    merged["character_enabled"] = {}
    if isinstance(raw, dict):
        for k, v in raw.items():
            if k == "character_enabled" and isinstance(v, dict):
                merged["character_enabled"] = {str(ck): bool(cv) for ck, cv in v.items()}
            elif k in merged:
                merged[k] = v
            elif k == "ntfy_token" and v and not raw.get("ntfy_token_enc"):
                # Defensive compatibility if legacy/manual fixture wrote plaintext under ntfy_token
                merged["_legacy_plaintext_token"] = str(v)
    return merged


def _decrypt_ntfy_token(
    raw_cfg: dict[str, Any],
    secrets: SecretManager,
) -> tuple[str | None, bool, str | None]:
    """Return (plaintext_or_none, has_token, tail_hint) without ever logging plaintext."""
    enc = raw_cfg.get("ntfy_token_enc")
    if isinstance(enc, str) and enc.strip():
        enc_val = enc.strip()
        try:
            if enc_val.startswith(ENC_PREFIX):
                pt = secrets.decrypt(enc_val)
                return pt, True, mask_secret_tail(pt)
            # Defensive fallback for raw non-prefixed value in tests
            return enc_val, True, mask_secret_tail(enc_val)
        except Exception:  # noqa: BLE001
            logger.warning("Failed to decrypt ntfy_token_enc from system_config.proactive_config")
            return None, True, "****"

    legacy_pt = raw_cfg.get("_legacy_plaintext_token")
    if isinstance(legacy_pt, str) and legacy_pt.strip():
        return legacy_pt.strip(), True, mask_secret_tail(legacy_pt.strip())
    return None, False, None


async def load_proactive_config(
    db: Database,
    secrets: SecretManager,
    *,
    include_decrypted_token: bool = False,
) -> dict[str, Any]:
    """Load proactive config from system_config with defaults and sanitized/masked token."""
    raw = await db.get_config(PROACTIVE_CONFIG_KEY, {})
    merged = _merge_proactive_defaults(raw)
    plaintext, has_token, hint = _decrypt_ntfy_token(merged, secrets)

    rest_silence_raw = await db.get_config(USER_REST_SILENCE_KEY, None)
    rest_silence_until: str | None = None
    if isinstance(rest_silence_raw, dict):
        until_val = rest_silence_raw.get("until")
        if isinstance(until_val, str) and until_val.strip():
            rest_silence_until = until_val.strip()
    elif isinstance(rest_silence_raw, str) and rest_silence_raw.strip():
        rest_silence_until = rest_silence_raw.strip()

    try:
        raw_ack_val = float(merged["ack_timeout_seconds"])
        safe_ack_timeout = max(0.05, raw_ack_val) if math.isfinite(raw_ack_val) else 20.0
    except (TypeError, ValueError):
        safe_ack_timeout = 20.0

    result: dict[str, Any] = {
        "enabled": bool(merged["enabled"]),
        "quiet_start": str(merged["quiet_start"]),
        "quiet_end": str(merged["quiet_end"]),
        "intensity": str(merged["intensity"]) if str(merged["intensity"]) in VALID_INTENSITIES else "balanced",
        "daily_limit_per_char": max(0, int(merged["daily_limit_per_char"])),
        "unanswered_pause_after": max(1, int(merged["unanswered_pause_after"])),
        "cooldown_minutes": max(0, int(merged["cooldown_minutes"])),
        "persona_judge_min_score": max(0, min(100, int(merged["persona_judge_min_score"]))),
        "ntfy_enabled": bool(merged["ntfy_enabled"]),
        "ntfy_url": str(merged["ntfy_url"] or "").rstrip("/"),
        "ntfy_topic": str(merged["ntfy_topic"] or "").strip().strip("/"),
        "public_base_url": str(merged["public_base_url"] or "").rstrip("/"),
        "has_ntfy_token": has_token,
        "ntfy_token_hint": hint,
        "character_enabled": dict(merged["character_enabled"]),
        "native_apk_push_enabled": bool(merged["native_apk_push_enabled"]),
        "town_event_push_enabled": bool(merged["town_event_push_enabled"]),
        "ack_timeout_seconds": safe_ack_timeout,
        "base_interval_minutes": max(5, int(merged["base_interval_minutes"])),
        "user_rest_silence_until": rest_silence_until,
    }
    if include_decrypted_token:
        result["_ntfy_token_plaintext"] = plaintext
    return result


async def save_proactive_config(
    db: Database,
    secrets: SecretManager,
    updates: dict[str, Any],
) -> dict[str, Any]:
    """Validate, encrypt ntfy_token (AES-256-GCM enc:v1:), persist, and return sanitized config."""
    raw = await db.get_config(PROACTIVE_CONFIG_KEY, {})
    current = _merge_proactive_defaults(raw)
    # Remove any accidental legacy plaintext before saving
    legacy_pt = current.pop("_legacy_plaintext_token", None)
    if legacy_pt and not current.get("ntfy_token_enc"):
        current["ntfy_token_enc"] = secrets.encrypt(str(legacy_pt))

    if "enabled" in updates and updates["enabled"] is not None:
        current["enabled"] = bool(updates["enabled"])
    if "quiet_start" in updates and updates["quiet_start"] is not None:
        current["quiet_start"] = _validate_hhmm(updates["quiet_start"], "quiet_start")
    if "quiet_end" in updates and updates["quiet_end"] is not None:
        current["quiet_end"] = _validate_hhmm(updates["quiet_end"], "quiet_end")
    if "intensity" in updates and updates["intensity"] is not None:
        intensity = str(updates["intensity"]).strip().lower()
        if intensity not in VALID_INTENSITIES:
            raise AppError(
                "ERR_INVALID_PROACTIVE_CONFIG",
                f"intensity 必须为 restrained / balanced / clingy，当前值：{updates['intensity']!r}",
                status_code=400,
                detail={"field": "intensity", "allowed": sorted(VALID_INTENSITIES)},
            )
        current["intensity"] = intensity
    if "daily_limit_per_char" in updates and updates["daily_limit_per_char"] is not None:
        val = int(updates["daily_limit_per_char"])
        if val < 0 or val > 50:
            raise AppError(
                "ERR_INVALID_PROACTIVE_CONFIG",
                "daily_limit_per_char 必须在 0~50 之间",
                status_code=400,
                detail={"field": "daily_limit_per_char", "value": val},
            )
        current["daily_limit_per_char"] = val
    if "unanswered_pause_after" in updates and updates["unanswered_pause_after"] is not None:
        val = int(updates["unanswered_pause_after"])
        if val < 1 or val > 20:
            raise AppError(
                "ERR_INVALID_PROACTIVE_CONFIG",
                "unanswered_pause_after 必须在 1~20 之间",
                status_code=400,
                detail={"field": "unanswered_pause_after", "value": val},
            )
        current["unanswered_pause_after"] = val
    if "cooldown_minutes" in updates and updates["cooldown_minutes"] is not None:
        val = int(updates["cooldown_minutes"])
        if val < 0 or val > 240:
            raise AppError(
                "ERR_INVALID_PROACTIVE_CONFIG",
                "cooldown_minutes 必须在 0~240 之间",
                status_code=400,
                detail={"field": "cooldown_minutes", "value": val},
            )
        current["cooldown_minutes"] = val
    if "persona_judge_min_score" in updates and updates["persona_judge_min_score"] is not None:
        val = int(updates["persona_judge_min_score"])
        if val < 0 or val > 100:
            raise AppError(
                "ERR_INVALID_PROACTIVE_CONFIG",
                "persona_judge_min_score 必须在 0~100 之间",
                status_code=400,
                detail={"field": "persona_judge_min_score", "value": val},
            )
        current["persona_judge_min_score"] = val
    if "ntfy_enabled" in updates and updates["ntfy_enabled"] is not None:
        current["ntfy_enabled"] = bool(updates["ntfy_enabled"])
    if "town_event_push_enabled" in updates and updates["town_event_push_enabled"] is not None:
        current["town_event_push_enabled"] = bool(updates["town_event_push_enabled"])
    if "ntfy_url" in updates and updates["ntfy_url"] is not None:
        current["ntfy_url"] = _validate_optional_http_url(updates["ntfy_url"], "ntfy_url")
    if "ntfy_topic" in updates and updates["ntfy_topic"] is not None:
        current["ntfy_topic"] = _validate_optional_topic(updates["ntfy_topic"])
    if "public_base_url" in updates and updates["public_base_url"] is not None:
        current["public_base_url"] = _validate_optional_http_url(
            updates["public_base_url"], "public_base_url"
        )
    if "character_enabled" in updates and updates["character_enabled"] is not None:
        if not isinstance(updates["character_enabled"], dict):
            raise AppError(
                "ERR_INVALID_PROACTIVE_CONFIG",
                "character_enabled 必须为对象映射",
                status_code=400,
            )
        current["character_enabled"] = {
            str(k): bool(v) for k, v in updates["character_enabled"].items()
        }
    if "native_apk_push_enabled" in updates and updates["native_apk_push_enabled"] is not None:
        current["native_apk_push_enabled"] = bool(updates["native_apk_push_enabled"])
    if "ack_timeout_seconds" in updates and updates["ack_timeout_seconds"] is not None:
        raw_ack = updates["ack_timeout_seconds"]
        try:
            if isinstance(raw_ack, bool):
                raise ValueError("bool is not a valid timeout")
            val_f = float(raw_ack)
        except (TypeError, ValueError) as exc:
            raise AppError(
                "ERR_INVALID_PROACTIVE_CONFIG",
                "ack_timeout_seconds 必须为有效数字（范围 0.05~300）",
                status_code=400,
                detail={"field": "ack_timeout_seconds", "value": raw_ack},
            ) from exc
        if not math.isfinite(val_f) or val_f < 0.05 or val_f > 300.0:
            raise AppError(
                "ERR_INVALID_PROACTIVE_CONFIG",
                "ack_timeout_seconds 必须在 0.05~300 之间",
                status_code=400,
                detail={"field": "ack_timeout_seconds", "value": raw_ack},
            )
        current["ack_timeout_seconds"] = val_f
    if "base_interval_minutes" in updates and updates["base_interval_minutes"] is not None:
        val = int(updates["base_interval_minutes"])
        if val < 5 or val > 1440:
            raise AppError(
                "ERR_INVALID_PROACTIVE_CONFIG",
                "base_interval_minutes 必须在 5~1440 之间",
                status_code=400,
            )
        current["base_interval_minutes"] = val

    # Handle ntfy_token update:
    # - clear_ntfy_token=True -> clear
    # - ntfy_token="" -> clear
    # - ntfy_token="<non-empty>" -> encrypt with enc:v1:
    # - omitted/None -> keep existing
    if updates.get("clear_ntfy_token") is True:
        current["ntfy_token_enc"] = None
    elif "ntfy_token" in updates and updates["ntfy_token"] is not None:
        raw_token = str(updates["ntfy_token"]).strip()
        if raw_token == "":
            current["ntfy_token_enc"] = None
        else:
            current["ntfy_token_enc"] = secrets.encrypt(raw_token)

    # Guarantee plaintext ntfy_token is never persisted to system_config
    current.pop("ntfy_token", None)
    await db.set_config(PROACTIVE_CONFIG_KEY, current)
    return await load_proactive_config(db, secrets, include_decrypted_token=False)


@dataclass(slots=True)
class NtfySendResult:
    ok: bool
    status_code: int | None = None
    error: str | None = None


@dataclass(slots=True)
class PushDispatchResult:
    ok: bool
    delivery_channel: str
    status: str
    fallback_used: bool = False
    record_id: int | None = None
    web_clients_notified: int = 0
    error: str | None = None
    note: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "ok": self.ok,
            "delivery_channel": self.delivery_channel,
            "status": self.status,
            "fallback_used": self.fallback_used,
            "record_id": self.record_id,
            "error": self.error,
        }
        if self.note:
            data["note"] = self.note
        return data


def _diagnose_ntfy_config(ntfy_url: str, ntfy_topic: str) -> str | None:
    """Return a machine-readable reason tag when ntfy URL/topic is missing or invalid, else None."""
    base = (ntfy_url or "").strip().rstrip("/")
    topic = (ntfy_topic or "").strip().strip("/")
    if not base:
        return "ntfy_url_empty"
    if not (base.startswith("http://") or base.startswith("https://")):
        return "ntfy_url_invalid"
    if not topic:
        return "ntfy_topic_empty"
    if not _TOPIC_RE.fullmatch(topic):
        return "ntfy_topic_invalid"
    return None


def schedule_town_event_nonblocking(dispatcher: Any, **event: Any) -> bool:
    """Queue a town event without making a world/background workflow await push delivery."""
    if dispatcher is None:
        logger.info("Town event push skipped: push dispatcher is not configured")
        return False

    schedule_fn = getattr(dispatcher, "schedule_town_event", None)
    if callable(schedule_fn):
        try:
            task = schedule_fn(**event)
        except Exception:
            logger.exception("Town event push scheduling failed (event_type=%s)", event.get("event_type"))
            return False
        if task is None:
            logger.info("Town event push was not scheduled (event_type=%s)", event.get("event_type"))
            return False
        return True

    dispatch_fn = getattr(dispatcher, "dispatch_town_event", None)
    if not callable(dispatch_fn):
        logger.info("Town event push skipped: dispatcher has no town-event API")
        return False
    try:
        pending = dispatch_fn(**event)
        if not inspect.isawaitable(pending):
            logger.info("Town event push skipped: dispatch_town_event returned a non-awaitable")
            return False
        task = asyncio.get_running_loop().create_task(pending)
    except Exception:
        close_fn = getattr(locals().get("pending"), "close", None)
        if callable(close_fn):
            close_fn()
        logger.exception("Town event push task creation failed (event_type=%s)", event.get("event_type"))
        return False

    event_type = event.get("event_type")

    def _observe_task(done: asyncio.Task[Any]) -> None:
        try:
            exc = done.exception()
        except asyncio.CancelledError:
            logger.info("Town event push task cancelled (event_type=%s)", event_type)
            return
        if exc is not None:
            logger.error(
                "Town event push task failed (event_type=%s): %s",
                event_type,
                exc,
                exc_info=(type(exc), exc, exc.__traceback__),
            )

    task.add_done_callback(_observe_task)
    return True


class NtfyWebhookChannel:
    """Self-hosted ntfy HTTP webhook publisher (Phase 1 primary / Phase 2 fallback)."""

    def __init__(
        self,
        *,
        http_client: httpx.AsyncClient | None = None,
        timeout_seconds: float = 10.0,
    ) -> None:
        self._http_client = http_client
        self._timeout_seconds = max(1.0, float(timeout_seconds))

    async def send(
        self,
        *,
        ntfy_url: str,
        topic: str,
        title: str,
        body: str,
        token: str | None = None,
        click_url: str | None = None,
        icon_url: str | None = None,
        timeout_seconds: float | None = None,
        default_title: str = "潮汐小镇",
    ) -> NtfySendResult:
        base = (ntfy_url or "").strip().rstrip("/")
        clean_topic = (topic or "").strip().strip("/")
        if not base or not (base.startswith("http://") or base.startswith("https://")):
            return NtfySendResult(ok=False, error="ntfy_url 未配置或格式非法")
        if not clean_topic or not _TOPIC_RE.fullmatch(clean_topic):
            return NtfySendResult(ok=False, error="ntfy_topic 未配置或格式非法")

        url = f"{base}/{clean_topic}"
        headers: dict[str, str] = {
            "Content-Type": "text/plain; charset=utf-8",
            "Title": _encode_http_header_value(title or default_title or "潮汐小镇"),
        }
        if token and token.strip():
            headers["Authorization"] = f"Bearer {token.strip()}"
        if click_url and click_url.strip():
            headers["Click"] = _encode_http_header_value(click_url.strip())
        if icon_url and icon_url.strip():
            headers["Icon"] = _encode_http_header_value(icon_url.strip())

        summary_body = (body or "").strip()[:500]
        effective_timeout = (
            max(1.0, float(timeout_seconds))
            if timeout_seconds is not None
            else self._timeout_seconds
        )
        req_timeout = httpx.Timeout(
            effective_timeout,
            connect=min(5.0, effective_timeout),
            pool=min(3.0, effective_timeout),
        )

        owned_client: httpx.AsyncClient | None = None
        client = self._http_client
        if client is None or getattr(client, "is_closed", False):
            if client is not None:
                logger.warning(
                    "NtfyWebhookChannel shared http_client is closed; falling back to temporary client"
                )
            owned_client = httpx.AsyncClient(timeout=req_timeout)
            client = owned_client

        try:
            resp = await client.post(
                url,
                headers=headers,
                content=summary_body.encode("utf-8"),
                timeout=req_timeout,
            )
            if 200 <= resp.status_code < 300:
                return NtfySendResult(ok=True, status_code=resp.status_code)
            err = f"ntfy HTTP {resp.status_code}: {resp.text[:200].strip()}"
            logger.warning("NtfyWebhookChannel publish failed (url=%s status=%d)", url, resp.status_code)
            return NtfySendResult(ok=False, status_code=resp.status_code, error=err)
        except Exception as exc:  # noqa: BLE001
            # Never log headers or token
            err = f"ntfy request error ({type(exc).__name__}): {exc}"
            logger.warning("NtfyWebhookChannel publish exception (url=%s err_type=%s)", url, type(exc).__name__)
            return NtfySendResult(ok=False, error=err)
        finally:
            if owned_client is not None:
                await owned_client.aclose()


class PushDispatcher:
    """Multi-stage push dispatcher: Web WS -> Native APK WS (ACK timeout) -> ntfy fallback."""

    def __init__(
        self,
        db: Database,
        settings: Settings,
        secrets: SecretManager,
        ws_hub: Any = None,
        http_client: httpx.AsyncClient | None = None,
        *,
        ntfy_channel: NtfyWebhookChannel | None = None,
        qq_bridge_service: Any = None,
    ) -> None:
        self.db = db
        self.settings = settings
        self.secrets = secrets
        self.ws_hub = ws_hub
        self.ntfy_channel = ntfy_channel or NtfyWebhookChannel(http_client=http_client)
        self.qq_bridge_service = qq_bridge_service
        self._seen_apk_client = False
        self._town_event_tasks: set[asyncio.Task[Any]] = set()

    async def _load_active_world_name(self) -> str:
        default_name = str(BUILTIN_TIDE_TOWN_META.get("name") or "潮汐小镇")
        try:
            active_wid = await get_active_world_id(self.db)
            row = await self.db.fetchone("SELECT name FROM worlds WHERE id = ?", (active_wid,))
            if row is None and active_wid != BUILTIN_TIDE_TOWN_WORLD_ID:
                row = await self.db.fetchone(
                    "SELECT name FROM worlds WHERE id = ?",
                    (BUILTIN_TIDE_TOWN_WORLD_ID,),
                )
            if row is not None and row["name"] and str(row["name"]).strip():
                return str(row["name"]).strip()
        except Exception:  # noqa: BLE001
            return default_name
        return default_name

    def _apk_client_count(self) -> int:
        if self.ws_hub is None:
            return 0
        for method_name in ("active_count", "client_count"):
            count_fn = getattr(self.ws_hub, method_name, None)
            if callable(count_fn):
                try:
                    return int(count_fn(client_type="android_apk"))
                except TypeError:
                    return int(count_fn("android_apk"))
        list_fn = getattr(self.ws_hub, "list_clients", None)
        if callable(list_fn):
            try:
                return len(list_fn(client_type="android_apk"))
            except TypeError:
                return len(list_fn("android_apk"))
        return 0

    async def _has_apk_footprint(self) -> bool:
        """Return True if this deployment has observed an Android APK client/session/ACK."""
        if self._seen_apk_client:
            return True
        now = utc_now_iso()
        try:
            session_row = await self.db.fetchone(
                """
                SELECT 1
                FROM auth_sessions
                WHERE device_type = 'android_apk'
                  AND expires_at > ?
                LIMIT 1
                """,
                (now,),
            )
            if session_row is not None:
                return True
        except Exception as exc:  # noqa: BLE001
            logger.debug("APK auth_sessions footprint lookup skipped: %s", exc)

        try:
            rec_row = await self.db.fetchone(
                """
                SELECT 1
                FROM proactive_records
                WHERE delivery_channel = 'native_ws'
                  AND status = 'acked'
                LIMIT 1
                """,
            )
            if rec_row is not None:
                return True
        except Exception as exc:  # noqa: BLE001
            logger.debug("APK proactive_records footprint lookup skipped: %s", exc)

        return False

    async def _broadcast_ws(
        self,
        event_type: str,
        payload: dict[str, Any],
        *,
        client_types: tuple[str, ...] | None = None,
    ) -> int:
        if self.ws_hub is None:
            return 0
        broadcast_fn = getattr(self.ws_hub, "broadcast", None)
        if not callable(broadcast_fn):
            return 0
        try:
            if client_types is not None:
                try:
                    res = broadcast_fn(event_type, payload, client_types=client_types)
                except TypeError:
                    res = broadcast_fn(event_type, payload)
            else:
                res = broadcast_fn(event_type, payload)
            if inspect.isawaitable(res):
                res = await res
            return int(res or 0)
        except Exception as exc:  # noqa: BLE001
            logger.warning("PushDispatcher WS broadcast(%s) failed: %s", event_type, exc)
            return 0

    async def _broadcast_town_event_ws(self, payload: dict[str, Any]) -> int:
        """Broadcast only to Android APK clients; never widen this to all WS clients."""
        broadcast_fn = getattr(self.ws_hub, "broadcast", None)
        if not callable(broadcast_fn):
            logger.info("Town event native WS skipped: WS hub broadcast is unavailable")
            return 0
        try:
            result = broadcast_fn(
                "town.event_push",
                payload,
                client_types=("android_apk",),
            )
            if inspect.isawaitable(result):
                result = await result
            return int(result or 0)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Town event Android APK WS broadcast failed: %s", exc)
            return 0

    async def _resolve_character_icon_url(self, character_id: str | None, public_base: str) -> str | None:
        """Return only a real, configured character avatar URL for push notifications."""
        clean_character_id = str(character_id or "").strip()
        if not clean_character_id:
            return None
        try:
            row = await self.db.fetchone(
                "SELECT avatar_url FROM characters WHERE id = ?",
                (clean_character_id,),
            )
        except Exception:
            logger.warning("Could not resolve push avatar for character=%s", clean_character_id, exc_info=True)
            return None
        if row is None:
            return None
        avatar_url = str(row["avatar_url"] or "").strip()
        if not avatar_url:
            return None
        if avatar_url.startswith(("http://", "https://")):
            return avatar_url
        base = str(public_base or "").strip().rstrip("/")
        if avatar_url.startswith("/") and base:
            return f"{base}{avatar_url}"
        return None

    async def dispatch_town_event(
        self,
        *,
        event_type: str,
        title: str,
        body: str,
        deep_link_path: str,
        character_id: str | None = None,
        event_id: str | None = None,
        ack_timeout_seconds: float | None = None,
    ) -> dict[str, Any]:
        """Send a low-priority system town event to Android APK WS, then ntfy if needed.

        This path intentionally does not touch proactive records, timeline messages, quotas,
        or PersonaJudge; it is an independent system-notification delivery path.
        """
        msg_id = f"town_evt:{event_type}:{event_id or uuid.uuid4().hex[:12]}"
        try:
            # Import lazily because engine also imports dispatcher configuration constants.
            from app.proactive.engine import is_in_quiet_hours

            cfg = await load_proactive_config(self.db, self.secrets, include_decrypted_token=True)
            ntfy_token = cfg.pop("_ntfy_token_plaintext", None)

            if not cfg.get("town_event_push_enabled", True):
                logger.info("Town event push skipped: disabled (event_type=%s)", event_type)
                return {"ok": False, "skipped": "town_event_push_disabled"}

            now_utc = datetime.now(timezone.utc)
            rest_until = cfg.get("user_rest_silence_until")
            if isinstance(rest_until, str) and rest_until.strip():
                try:
                    rest_text = rest_until.strip()
                    if rest_text.endswith("Z"):
                        rest_text = rest_text[:-1] + "+00:00"
                    rest_dt = datetime.fromisoformat(rest_text)
                    if rest_dt.tzinfo is None:
                        rest_dt = rest_dt.replace(tzinfo=timezone.utc)
                    if rest_dt.astimezone(timezone.utc) > now_utc:
                        logger.info(
                            "Town event push skipped: user rest silence active until %s (event_type=%s)",
                            rest_until,
                            event_type,
                        )
                        return {"ok": False, "skipped": "user_rest_silence"}
                except (TypeError, ValueError):
                    logger.warning("Ignoring invalid user_rest_silence_until=%r", rest_until)

            default_tz_name = str(
                getattr(self.settings, "timezone", None)
                or getattr(self.settings, "system_timezone", None)
                or "Asia/Shanghai"
            )
            db_tz = await self.db.get_config("system_timezone", default_tz_name)
            timezone_name = str(db_tz or default_tz_name).strip() or "Asia/Shanghai"
            try:
                local_tz = ZoneInfo(timezone_name)
            except (ZoneInfoNotFoundError, ValueError):
                logger.warning("Unknown timezone=%r for town event quiet-hours check; using UTC", timezone_name)
                local_tz = timezone.utc
            local_now = now_utc.astimezone(local_tz)
            if is_in_quiet_hours(
                local_now,
                str(cfg.get("quiet_start") or "23:30"),
                str(cfg.get("quiet_end") or "08:00"),
            ):
                logger.info(
                    "Town event push skipped: quiet hours (event_type=%s local_time=%s timezone=%s)",
                    event_type,
                    local_now.isoformat(),
                    timezone_name,
                )
                return {"ok": False, "skipped": "quiet_hours"}

            clean_title = " ".join(str(title or "").split())[:160]
            clean_body = " ".join(str(body or "").split())[:500]
            clean_deep_link = "/" + str(deep_link_path or "/phone").strip().lstrip("/")
            public_base = str(cfg.get("public_base_url") or "").strip().rstrip("/")
            click_url = f"{public_base}{clean_deep_link}" if public_base else None
            icon_url = await self._resolve_character_icon_url(character_id, public_base)
            ws_payload: dict[str, Any] = {
                "msg_id": msg_id,
                "event_type": event_type,
                "title": clean_title,
                "body": clean_body,
                "character_id": character_id,
                "deep_link_path": clean_deep_link,
                "click_url": click_url,
                "icon_url": icon_url,
            }

            native_enabled = bool(cfg.get("native_apk_push_enabled", True))
            effective_ack_timeout = min(
                300.0,
                max(
                    0.05,
                    float(
                        ack_timeout_seconds
                        if ack_timeout_seconds is not None
                        else cfg.get("ack_timeout_seconds", 20.0)
                    ),
                ),
            )
            fallback_used = False
            native_miss_reason: str | None = None

            if native_enabled:
                try:
                    apk_count = self._apk_client_count()
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Town event APK client count failed: %s", exc)
                    apk_count = 0
                if apk_count > 0 and self.ws_hub is not None:
                    self._seen_apk_client = True
                    ack_event = asyncio.Event()

                    def _on_ack(acked_msg_id: Any, _client: Any = None) -> None:
                        if str(acked_msg_id) == msg_id:
                            ack_event.set()

                    add_listener = getattr(self.ws_hub, "add_ack_listener", None)
                    remove_listener = getattr(self.ws_hub, "remove_ack_listener", None)
                    if callable(add_listener):
                        try:
                            add_listener(_on_ack)
                        except Exception as exc:  # noqa: BLE001
                            logger.warning("Town event ACK listener registration failed: %s", exc)
                            native_miss_reason = "native_ws_ack_listener_failed"
                        else:
                            try:
                                sent_count = await self._broadcast_town_event_ws(ws_payload)
                                if sent_count > 0:
                                    try:
                                        await asyncio.wait_for(ack_event.wait(), timeout=effective_ack_timeout)
                                        logger.info(
                                            "Town event ACKed by android_apk (event_type=%s msg_id=%s)",
                                            event_type,
                                            msg_id,
                                        )
                                        return {
                                            "ok": True,
                                            "delivery_channel": "native_ws",
                                            "msg_id": msg_id,
                                            "fallback_used": False,
                                        }
                                    except asyncio.TimeoutError:
                                        native_miss_reason = "native_ws_ack_timeout"
                                        logger.info(
                                            "Town event APK ACK timed out after %.2fs (event_type=%s msg_id=%s)",
                                            effective_ack_timeout,
                                            event_type,
                                            msg_id,
                                        )
                                else:
                                    native_miss_reason = "native_ws_send_failed"
                                    logger.info(
                                        "Town event APK WS sent to 0 clients (event_type=%s msg_id=%s)",
                                        event_type,
                                        msg_id,
                                    )
                            finally:
                                if callable(remove_listener):
                                    try:
                                        remove_listener(_on_ack)
                                    except Exception as exc:  # noqa: BLE001
                                        logger.warning("Town event ACK listener cleanup failed: %s", exc)
                    else:
                        native_miss_reason = "native_ws_ack_listener_unavailable"
                        logger.info("Town event APK WS skipped: ACK listener is unavailable")
                else:
                    native_miss_reason = "native_ws_offline"
                    logger.info("Town event APK WS offline (event_type=%s); trying ntfy if configured", event_type)
                fallback_used = native_miss_reason is not None
            else:
                native_miss_reason = "native_ws_disabled"
                logger.info("Town event native APK push disabled (event_type=%s)", event_type)

            if bool(cfg.get("ntfy_enabled", True)):
                ntfy_url = str(cfg.get("ntfy_url") or "")
                ntfy_topic = str(cfg.get("ntfy_topic") or "")
                ntfy_config_reason = _diagnose_ntfy_config(ntfy_url, ntfy_topic)
                if ntfy_config_reason is None:
                    try:
                        ntfy_result = await self.ntfy_channel.send(
                            ntfy_url=ntfy_url,
                            topic=ntfy_topic,
                            title=clean_title,
                            body=clean_body,
                            token=ntfy_token,
                            click_url=click_url,
                            icon_url=icon_url,
                        )
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("Town event ntfy delivery raised (%s)", type(exc).__name__)
                        return {
                            "ok": False,
                            "delivery_channel": "none",
                            "msg_id": msg_id,
                            "reason": f"ntfy_send_error:{type(exc).__name__}",
                        }
                    if bool(getattr(ntfy_result, "ok", False)):
                        logger.info(
                            "Town event sent via ntfy (event_type=%s msg_id=%s fallback_used=%s)",
                            event_type,
                            msg_id,
                            fallback_used,
                        )
                        return {
                            "ok": True,
                            "delivery_channel": "ntfy",
                            "msg_id": msg_id,
                            "fallback_used": fallback_used,
                        }
                    reason = str(getattr(ntfy_result, "error", None) or "ntfy_send_failed")
                    logger.info("Town event ntfy delivery failed (event_type=%s reason=%s)", event_type, reason)
                    return {
                        "ok": False,
                        "delivery_channel": "none",
                        "msg_id": msg_id,
                        "reason": f"ntfy_send_failed:{reason}",
                    }
                logger.info(
                    "Town event ntfy skipped: invalid configuration (reason=%s event_type=%s)",
                    ntfy_config_reason,
                    event_type,
                )
                final_reason = ntfy_config_reason
            else:
                logger.info("Town event ntfy skipped: disabled (event_type=%s)", event_type)
                final_reason = "ntfy_disabled"

            if native_miss_reason:
                final_reason = f"{native_miss_reason};{final_reason}"
            logger.info("Town event push unavailable (event_type=%s reason=%s)", event_type, final_reason)
            return {"ok": False, "delivery_channel": "none", "msg_id": msg_id, "reason": final_reason}
        except Exception as exc:  # noqa: BLE001
            logger.exception("Town event dispatch failed safely (event_type=%s)", event_type)
            return {
                "ok": False,
                "delivery_channel": "none",
                "msg_id": msg_id,
                "reason": f"dispatch_error:{type(exc).__name__}",
            }

    def schedule_town_event(
        self,
        *,
        event_type: str,
        title: str,
        body: str,
        deep_link_path: str,
        character_id: str | None = None,
        event_id: str | None = None,
        ack_timeout_seconds: float | None = None,
    ) -> asyncio.Task[Any] | None:
        """Create a tracked background task so ACK waits never block world minute-sync."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            logger.info("Town event not scheduled: no running event loop (event_type=%s)", event_type)
            return None

        pending: Any = None
        try:
            pending = self.dispatch_town_event(
                event_type=event_type,
                title=title,
                body=body,
                deep_link_path=deep_link_path,
                character_id=character_id,
                event_id=event_id,
                ack_timeout_seconds=ack_timeout_seconds,
            )
            task = loop.create_task(pending, name=f"town-event-push-{event_type}")
        except Exception:
            close_fn = getattr(pending, "close", None)
            if callable(close_fn):
                close_fn()
            logger.exception("Town event task creation failed (event_type=%s)", event_type)
            return None
        self._town_event_tasks.add(task)

        def _on_done(done: asyncio.Task[Any]) -> None:
            self._town_event_tasks.discard(done)
            try:
                exc = done.exception()
            except asyncio.CancelledError:
                logger.info("Town event push task cancelled (event_type=%s)", event_type)
                return
            if exc is not None:
                logger.error(
                    "Town event push task raised (event_type=%s): %s",
                    event_type,
                    exc,
                    exc_info=(type(exc), exc, exc.__traceback__),
                )

        task.add_done_callback(_on_done)
        return task

    async def _update_record_delivery(
        self,
        record_id: int,
        *,
        status: str,
        delivery_channel: str,
        fallback_used: bool,
        error_text: str | None = None,
    ) -> None:
        now = utc_now_iso()
        await self.db.execute_write(
            """
            UPDATE proactive_records
            SET status = ?,
                delivery_channel = ?,
                fallback_used = ?,
                error_text = ?,
                updated_at = ?
            WHERE id = ?
              AND status != 'judged_drop'
            """,
            (
                status,
                delivery_channel,
                1 if fallback_used else 0,
                error_text,
                now,
                record_id,
            ),
        )

    async def dispatch(
        self,
        *,
        record_id: int,
        character_id: str,
        character_name: str,
        message_id: int | None,
        content: str,
        intent: str = "life",
        ack_timeout_seconds: float | None = None,
        room_key: str | None = None,
    ) -> PushDispatchResult:
        """Deliver a proactive message across Web WS, optional Android APK WS (with ACK), and ntfy."""
        cfg = await load_proactive_config(self.db, self.secrets, include_decrypted_token=True)
        ntfy_token: str | None = cfg.pop("_ntfy_token_plaintext", None)

        target_room_key = (room_key or "").strip() or f"phone:dm:{character_id}"
        public_base = str(cfg.get("public_base_url") or "").rstrip("/")
        encoded_char_id = quote(character_id, safe="")
        if public_base:
            click_url = (
                f"{public_base}/phone/group"
                if target_room_key == "phone:group"
                else f"{public_base}/phone/{encoded_char_id}"
            )
        else:
            click_url = None
        icon_url = await self._resolve_character_icon_url(character_id, public_base)

        push_msg_id = str(message_id) if message_id is not None else f"proactive:{record_id}"
        summary = (content or "").strip()[:500]

        ws_payload: dict[str, Any] = {
            "record_id": record_id,
            "msg_id": push_msg_id,
            "message_id": message_id,
            "character_id": character_id,
            "character_name": character_name,
            "room_key": target_room_key,
            "intent": intent,
            "content": content,
            "body": summary,
            "click_url": click_url,
            "icon_url": icon_url,
        }

        # Stage 1: Broadcast to online Web clients
        web_notified = await self._broadcast_ws(
            "proactive.push",
            ws_payload,
            client_types=("web",),
        )

        # Stage 1.5: Optional QQ bridge delivery for persisted proactive messages
        qq_bridge = self.qq_bridge_service
        deliver_qq_fn = getattr(qq_bridge, "deliver_proactive", None) if qq_bridge is not None else None
        if message_id is not None and callable(deliver_qq_fn):
            try:
                qq_res_raw = deliver_qq_fn(
                    record_id=record_id,
                    character_id=character_id,
                    character_name=character_name,
                    message_id=message_id,
                    content=content,
                    intent=intent,
                    room_key=target_room_key,
                )
                if inspect.isawaitable(qq_res_raw):
                    qq_res_raw = await qq_res_raw
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "QQ bridge proactive delivery raised an exception; continuing to APK/ntfy: "
                    "record_id=%d message_id=%d char=%s err=%r",
                    record_id,
                    message_id,
                    character_id,
                    exc,
                )
            else:
                if isinstance(qq_res_raw, dict):
                    qq_delivered = qq_res_raw.get("delivered") is True
                    qq_suppress_ntfy = qq_res_raw.get("suppress_ntfy") is True
                    qq_error = qq_res_raw.get("error")
                    if qq_delivered and qq_suppress_ntfy:
                        await self._update_record_delivery(
                            record_id,
                            status="dispatched",
                            delivery_channel="qq_bridge",
                            fallback_used=False,
                            error_text=None,
                        )
                        logger.info(
                            "Proactive push delivered via qq_bridge (suppress_ntfy=True): "
                            "record_id=%d message_id=%d char=%s room_key=%s web_clients=%d",
                            record_id,
                            message_id,
                            character_id,
                            target_room_key,
                            web_notified,
                        )
                        return PushDispatchResult(
                            ok=True,
                            delivery_channel="qq_bridge",
                            status="dispatched",
                            fallback_used=False,
                            record_id=record_id,
                            web_clients_notified=web_notified,
                            error=None,
                        )
                    if qq_delivered:
                        logger.info(
                            "Proactive push delivered via qq_bridge (suppress_ntfy=False); "
                            "continuing to APK/ntfy channels: record_id=%d message_id=%d char=%s",
                            record_id,
                            message_id,
                            character_id,
                        )
                    else:
                        logger.warning(
                            "QQ bridge proactive delivery returned delivered=False; continuing to APK/ntfy: "
                            "record_id=%d message_id=%d char=%s error=%s",
                            record_id,
                            message_id,
                            character_id,
                            qq_error or "-",
                        )
                else:
                    logger.warning(
                        "QQ bridge proactive delivery returned unexpected result type (%s); continuing to APK/ntfy: "
                        "record_id=%d message_id=%d char=%s",
                        type(qq_res_raw).__name__,
                        record_id,
                        message_id,
                        character_id,
                    )

        # Stage 2: Android APK native WS delivery with ACK timeout monitoring
        native_apk_enabled = bool(cfg.get("native_apk_push_enabled", True))
        effective_ack_timeout = (
            max(0.05, float(ack_timeout_seconds))
            if ack_timeout_seconds is not None
            else max(0.05, float(cfg.get("ack_timeout_seconds", 20.0)))
        )
        is_fallback = False
        fallback_reason: str | None = None
        native_miss_reason: str | None = None

        if native_apk_enabled:
            apk_count = self._apk_client_count()
            if apk_count > 0 and self.ws_hub is not None:
                self._seen_apk_client = True
                ack_event = asyncio.Event()

                def _on_ack(acked_msg_id: Any, _client: Any = None) -> None:
                    if str(acked_msg_id) == push_msg_id:
                        ack_event.set()

                add_listener = getattr(self.ws_hub, "add_ack_listener", None)
                remove_listener = getattr(self.ws_hub, "remove_ack_listener", None)
                if callable(add_listener):
                    add_listener(_on_ack)

                try:
                    apk_sent = await self._broadcast_ws(
                        "proactive.push",
                        ws_payload,
                        client_types=("android_apk",),
                    )
                    if apk_sent > 0:
                        try:
                            await asyncio.wait_for(ack_event.wait(), timeout=effective_ack_timeout)
                            await self._update_record_delivery(
                                record_id,
                                status="acked",
                                delivery_channel="native_ws",
                                fallback_used=False,
                                error_text=None,
                            )
                            logger.info(
                                "Proactive push ACKed by android_apk: record_id=%d msg_id=%s char=%s",
                                record_id,
                                push_msg_id,
                                character_id,
                            )
                            return PushDispatchResult(
                                ok=True,
                                delivery_channel="native_ws",
                                status="acked",
                                fallback_used=False,
                                record_id=record_id,
                                web_clients_notified=web_notified,
                                error=None,
                            )
                        except asyncio.TimeoutError:
                            is_fallback = True
                            native_miss_reason = f"native_ws_ack_timeout({effective_ack_timeout:.2f}s)"
                            fallback_reason = native_miss_reason
                            logger.warning(
                                "Android APK ACK timeout after %.2fs; falling back to next channel: "
                                "record_id=%d msg_id=%s char=%s",
                                effective_ack_timeout,
                                record_id,
                                push_msg_id,
                                character_id,
                            )
                    else:
                        is_fallback = True
                        native_miss_reason = "native_ws_send_failed"
                        fallback_reason = native_miss_reason
                        logger.warning(
                            "Android APK WS broadcast delivered to 0 clients; falling back to next channel: "
                            "record_id=%d char=%s",
                            record_id,
                            character_id,
                        )
                finally:
                    if callable(remove_listener):
                        remove_listener(_on_ack)
            else:
                native_miss_reason = "native_ws_offline"
                if await self._has_apk_footprint():
                    is_fallback = True
                    fallback_reason = native_miss_reason
                    logger.info(
                        "Android APK native push enabled with known APK footprint but 0 apk clients online; "
                        "falling back to next channel: record_id=%d char=%s",
                        record_id,
                        character_id,
                    )
                else:
                    logger.debug(
                        "Android APK native push enabled but 0 apk clients online (no APK footprint); "
                        "continuing to next channel: record_id=%d char=%s",
                        record_id,
                        character_id,
                    )

        # Stage 3: ntfy webhook channel (optional fallback / web-only primary)
        if bool(cfg.get("ntfy_enabled", True)):
            ntfy_url = str(cfg.get("ntfy_url") or "")
            ntfy_topic = str(cfg.get("ntfy_topic") or "")
            unconfigured_reason = _diagnose_ntfy_config(ntfy_url, ntfy_topic)

            # When the proactive message is already persisted in-app (message_id is not None),
            # an unconfigured ntfy endpoint/topic MUST NOT flip status to 'failed' (which would
            # confuse delivery state and previously allowed bypassing anti-spam gates).
            # Keep status='dispatched' and mark delivery metadata/logs clearly as in_app_only.
            if unconfigured_reason is not None and message_id is not None:
                delivery_note = f"in_app_only / {unconfigured_reason}"
                if fallback_reason:
                    delivery_note = f"{fallback_reason}; {delivery_note}"
                await self._update_record_delivery(
                    record_id,
                    status="dispatched",
                    delivery_channel="in_app_only",
                    fallback_used=is_fallback,
                    error_text=delivery_note,
                )
                logger.info(
                    "Proactive message delivered in-app only (%s): record_id=%d message_id=%d char=%s "
                    "web_clients=%d fallback_used=%s",
                    delivery_note,
                    record_id,
                    message_id,
                    character_id,
                    web_notified,
                    is_fallback,
                )
                return PushDispatchResult(
                    ok=True,
                    delivery_channel="in_app_only",
                    status="dispatched",
                    fallback_used=is_fallback,
                    record_id=record_id,
                    web_clients_notified=web_notified,
                    error=None,
                    note=delivery_note,
                )

            ntfy_title = (character_name or "").strip() or await self._load_active_world_name()
            ntfy_res = await self.ntfy_channel.send(
                ntfy_url=ntfy_url,
                topic=ntfy_topic,
                title=ntfy_title,
                body=summary,
                token=ntfy_token,
                click_url=click_url,
                icon_url=icon_url,
            )
            if ntfy_res.ok:
                final_status = "fallback_sent" if is_fallback else "dispatched"
                await self._update_record_delivery(
                    record_id,
                    status=final_status,
                    delivery_channel="ntfy",
                    fallback_used=is_fallback,
                    error_text=None,
                )
                logger.info(
                    "Proactive push sent via ntfy: record_id=%d char=%s status=%s fallback_used=%s reason=%s",
                    record_id,
                    character_id,
                    final_status,
                    is_fallback,
                    fallback_reason or "primary",
                )
                return PushDispatchResult(
                    ok=True,
                    delivery_channel="ntfy",
                    status=final_status,
                    fallback_used=is_fallback,
                    record_id=record_id,
                    web_clients_notified=web_notified,
                    error=None,
                )

            err_msg = ntfy_res.error or "ntfy 推送失败"
            if (
                native_apk_enabled
                and native_miss_reason == "native_ws_offline"
                and unconfigured_reason is not None
            ):
                err_msg = (
                    "Android App 保活推送服务未在线，且备用 ntfy 通道未配置"
                    f"（{err_msg}）；请先前往「保活诊断」启动服务，或配置 ntfy 主题"
                )
            elif fallback_reason:
                err_msg = f"{fallback_reason}; {err_msg}"
            await self._update_record_delivery(
                record_id,
                status="failed",
                delivery_channel="ntfy",
                fallback_used=is_fallback,
                error_text=err_msg,
            )
            logger.warning(
                "Proactive push failed via ntfy: record_id=%d message_id=%s char=%s fallback_used=%s error=%s",
                record_id,
                message_id,
                character_id,
                is_fallback,
                err_msg,
            )
            return PushDispatchResult(
                ok=False,
                delivery_channel="ntfy",
                status="failed",
                fallback_used=is_fallback,
                record_id=record_id,
                web_clients_notified=web_notified,
                error=err_msg,
            )

        # ntfy disabled
        if native_apk_enabled:
            miss_tag = native_miss_reason or "native_ws_offline"
            if message_id is not None:
                channel = "web_only" if web_notified > 0 else "in_app_only"
                delivery_note = f"{miss_tag}; {channel} / ntfy_disabled"
                await self._update_record_delivery(
                    record_id,
                    status="dispatched",
                    delivery_channel=channel,
                    fallback_used=is_fallback,
                    error_text=delivery_note,
                )
                logger.info(
                    "Proactive message delivered via %s with APK unavailable and ntfy disabled (%s): "
                    "record_id=%d message_id=%d char=%s web_clients=%d",
                    channel,
                    delivery_note,
                    record_id,
                    message_id,
                    character_id,
                    web_notified,
                )
                return PushDispatchResult(
                    ok=True,
                    delivery_channel=channel,
                    status="dispatched",
                    fallback_used=is_fallback,
                    record_id=record_id,
                    web_clients_notified=web_notified,
                    error=None,
                    note=delivery_note,
                )

            if miss_tag == "native_ws_offline":
                err_msg = "Android App 保活推送服务未在线，请先前往「保活诊断」启动服务后再试"
            elif miss_tag.startswith("native_ws_ack_timeout"):
                err_msg = (
                    f"Android App 保活推送超时未确认（{effective_ack_timeout:.1f}s），"
                    f"请检查手机通知权限与后台保活状态（{miss_tag}）"
                )
            else:
                err_msg = "Android App 保活推送连接发送失败，请前往「保活诊断」重新连接后再试"

            web_note = (
                "已同步推送至在线网页端，但 Android App 原生保活服务未送达"
                if web_notified > 0
                else None
            )
            await self._update_record_delivery(
                record_id,
                status="failed",
                delivery_channel="native_ws",
                fallback_used=is_fallback,
                error_text=err_msg,
            )
            logger.warning(
                "Proactive test push failed on native_ws with ntfy disabled: "
                "record_id=%d char=%s reason=%s web_clients=%d",
                record_id,
                character_id,
                miss_tag,
                web_notified,
            )
            return PushDispatchResult(
                ok=False,
                delivery_channel="native_ws",
                status="failed",
                fallback_used=is_fallback,
                record_id=record_id,
                web_clients_notified=web_notified,
                error=err_msg,
                note=web_note,
            )

        if web_notified > 0:
            web_only_note = "已送达在线网页端（Android App 原生推送与 ntfy 外部推送通道均未开启）"
            await self._update_record_delivery(
                record_id,
                status="dispatched",
                delivery_channel="web_only",
                fallback_used=False,
                error_text=None,
            )
            logger.info(
                "Proactive message delivered to online web clients only (%s): "
                "record_id=%d message_id=%s char=%s web_clients=%d",
                web_only_note,
                record_id,
                message_id,
                character_id,
                web_notified,
            )
            return PushDispatchResult(
                ok=True,
                delivery_channel="web_only",
                status="dispatched",
                fallback_used=False,
                record_id=record_id,
                web_clients_notified=web_notified,
                error=None,
                note=web_only_note,
            )

        if message_id is not None:
            delivery_note = "in_app_only / ntfy_disabled"
            await self._update_record_delivery(
                record_id,
                status="dispatched",
                delivery_channel="in_app_only",
                fallback_used=False,
                error_text=delivery_note,
            )
            logger.info(
                "Proactive message delivered in-app only (%s): record_id=%d message_id=%d char=%s web_clients=0",
                delivery_note,
                record_id,
                message_id,
                character_id,
            )
            return PushDispatchResult(
                ok=True,
                delivery_channel="in_app_only",
                status="dispatched",
                fallback_used=False,
                record_id=record_id,
                web_clients_notified=0,
                error=None,
                note=delivery_note,
            )

        err_msg = "Android 原生推送与 ntfy 均已关闭，且当前无在线网页端可接收推送"
        await self._update_record_delivery(
            record_id,
            status="failed",
            delivery_channel="web_only",
            fallback_used=False,
            error_text=err_msg,
        )
        return PushDispatchResult(
            ok=False,
            delivery_channel="web_only",
            status="failed",
            fallback_used=False,
            record_id=record_id,
            web_clients_notified=0,
            error=err_msg,
        )

    async def send_test_push(
        self,
        character_id: str | None = None,
        text: str | None = None,
        *,
        ack_timeout_seconds: float | None = None,
    ) -> PushDispatchResult:
        """Send a one-click test push notification without polluting timeline_messages or daily quota."""
        if character_id:
            char_row = await self.db.fetchone(
                "SELECT id, name FROM characters WHERE id = ?",
                (character_id,),
            )
            if char_row is None:
                raise AppError(
                    "ERR_CHARACTER_NOT_FOUND",
                    f"角色不存在：{character_id}",
                    status_code=404,
                    detail={"character_id": character_id},
                )
        else:
            char_row = await self.db.fetchone(
                "SELECT id, name FROM characters WHERE enabled = 1 ORDER BY sort_order ASC, id ASC LIMIT 1"
            )
            if char_row is None:
                char_row = await self.db.fetchone(
                    "SELECT id, name FROM characters ORDER BY sort_order ASC, id ASC LIMIT 1"
                )
            if char_row is None:
                raise AppError(
                    "ERR_NO_CHARACTER_AVAILABLE",
                    "尚未创建任何角色，请先创建至少一位角色后再发送测试推送",
                    status_code=400,
                )

        target_char_id = str(char_row["id"])
        target_char_name = str(char_row["name"])
        push_text = (text or "").strip() or f"【测试推送】{target_char_name} 发来一条测试通知，手机推送链路正常！"

        now = utc_now_iso()
        dedupe_key = f"test_push:{target_char_id}:{uuid.uuid4().hex[:12]}"
        judge_json = json.dumps(
            {
                "allow": True,
                "decision": "send",
                "score": 100,
                "reason": "manual_test_push",
                "source": "test_push",
            },
            ensure_ascii=False,
        )
        record_id = await self.db.execute_write(
            """
            INSERT INTO proactive_records (
              character_id, intent, dedupe_key, status,
              judge_result_json, message_id, delivery_channel,
              fallback_used, error_text, created_at, updated_at
            )
            VALUES (?, 'test_push', ?, 'pending', ?, NULL, NULL, 0, NULL, ?, ?)
            """,
            (target_char_id, dedupe_key, judge_json, now, now),
        )

        return await self.dispatch(
            record_id=record_id,
            character_id=target_char_id,
            character_name=target_char_name,
            message_id=None,
            content=push_text,
            intent="test_push",
            ack_timeout_seconds=ack_timeout_seconds,
        )
