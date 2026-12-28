"""QQ mobile bridge orchestration service: inbound OneBot v11 -> Tide Town -> outbound QQ."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import inspect
import json
import logging
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Coroutine, Iterator, Literal
from urllib.parse import urlsplit

import httpx

from app.config import AppError, Settings
from app.db.crypto import SecretManager
from app.db.database import Database, utc_now_iso
from app.qq_bridge.config import (
    QQ_BRIDGE_RUNTIME_STATE_KEY,
    InboundRoute,
    OutboundTarget,
    load_qq_bridge_config,
    resolve_inbound_route,
    resolve_outbound_target,
    rotate_qq_bridge_token,
    save_qq_bridge_config,
    select_primary_group_receiver,
)
from app.qq_bridge.connection import MessageIdBridge, OneBotConnectionHub
from app.qq_bridge.media import (
    decode_base64_image_to_upload,
    download_qq_image_to_upload,
    load_generated_image_base64,
    load_tts_audio_base64,
)
from app.qq_bridge.protocol import (
    ParsedInboundMessage,
    build_image_segments,
    build_record_segments,
    build_text_segments,
    format_character_text,
    parse_onebot_message,
    parse_single_bot_command,
)

logger = logging.getLogger(__name__)

QQ_WS_ENDPOINT_PATH = "/api/qq-bridge/onebot/ws"
ERR_QQ_BRIDGE_BOT_OFFLINE = "ERR_QQ_BRIDGE_BOT_OFFLINE"
ERR_QQ_BRIDGE_DISABLED = "ERR_QQ_BRIDGE_DISABLED"

DEFAULT_VOICE_ONLY_FALLBACK_TIMEOUT_S = 45.0
OUTBOUND_INFLIGHT_WAIT_TIMEOUT_S = 20.0
OUTBOUND_TARGET_REBIND_MAX_ATTEMPTS = 3
OUTBOUND_TARGET_REBIND_MAX_HOPS = 2
OUTBOUND_TARGET_RESOLVE_MAX_ROUNDS = 5
INBOUND_DEDUPE_TTL_S = 60.0
INBOUND_CROSS_BOT_FP_TTL_S = 5.0
INBOUND_DEDUPE_MAX = 2000
OUTBOUND_DEDUPE_MAX = 2000
MEDIA_DEDUPE_MAX = 2000
VOICE_FALLBACK_DEDUPE_MAX = 2000

_MIME_TO_EXT: dict[str, str] = {
    "image/png": "png",
    "image/jpeg": "jpg",
    "image/jpg": "jpg",
    "image/webp": "webp",
    "image/gif": "gif",
}


@dataclass(slots=True)
class _PendingVoiceOnly:
    message_id: int
    room_key: str
    character_id: str
    character_name: str
    voice_text: str
    created_at: float
    timeout_task: asyncio.Task[None] | None = None


@dataclass(slots=True)
class _QueuedOutboundMessage:
    payload: dict[str, Any]
    message_id: int
    delivery_future: asyncio.Future[bool]
    initial_target: OutboundTarget
    rebind_hops: int = 0


def _is_allowed_phone_room(room_key: Any) -> bool:
    """Strict channel-isolation filter: allow ONLY phone:group and phone:dm:<char_id>."""
    rk = str(room_key or "").strip()
    if rk == "phone:group":
        return True
    if rk.startswith("phone:dm:") and len(rk) > len("phone:dm:"):
        return True
    return False


def _accepts_kwarg(fn: Any, name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return name in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )


def _infer_image_ext(attachment: dict[str, Any]) -> str | None:
    raw_ext = attachment.get("file_ext")
    if isinstance(raw_ext, str) and raw_ext.strip():
        return raw_ext.strip().lstrip(".").lower()

    filename = attachment.get("filename")
    if isinstance(filename, str) and filename.strip():
        suffix = Path(filename.strip()).suffix.lstrip(".").lower()
        if suffix:
            return suffix

    mime = str(attachment.get("mime") or attachment.get("mime_type") or "").strip().lower()
    if mime in _MIME_TO_EXT:
        return _MIME_TO_EXT[mime]

    return None


def _parse_aliases_json(raw: Any) -> list[str]:
    if isinstance(raw, list):
        return [str(v).strip() for v in raw if str(v or "").strip()]
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
        except (TypeError, ValueError):
            return []
        if isinstance(parsed, list):
            return [str(v).strip() for v in parsed if str(v or "").strip()]
    return []


def _parse_burst_index(raw_value: Any) -> int | None:
    """Safely parse burst_index metadata into a non-negative int, ignoring booleans and invalid inputs."""
    if raw_value is None or isinstance(raw_value, bool):
        return None
    if isinstance(raw_value, int):
        return raw_value if raw_value >= 0 else None
    if isinstance(raw_value, str):
        cleaned = raw_value.strip()
        if not cleaned:
            return None
        try:
            parsed = int(cleaned)
        except ValueError:
            return None
        return parsed if parsed >= 0 else None
    return None


async def _await_shielded(task: asyncio.Task[Any]) -> Any:
    """Await a task shielded from repeated CancelledError until completion, then propagate cancel/result."""
    cancelled_exc: asyncio.CancelledError | None = None
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError as exc:
            cancelled_exc = exc
    if cancelled_exc is not None:
        if not task.cancelled():
            exc = task.exception()
            if exc is not None:
                logger.warning("Shielded QQ bridge task failed while caller was cancelled: %r", exc)
        raise cancelled_exc
    return task.result()


def _compute_group_content_hash(parsed: ParsedInboundMessage, raw_message: Any) -> str:
    """Build a stable short SHA-256 digest of inbound group content across bots."""
    img_tokens: list[str]
    if parsed.image_files:
        img_tokens = list(parsed.image_files)
    else:
        img_tokens = []
        for u in parsed.image_urls:
            try:
                sp = urlsplit(u)
                img_tokens.append(f"{sp.scheme}://{sp.netloc}{sp.path}")
            except Exception:  # noqa: BLE001
                img_tokens.append(u)

    canonical_parts: list[str] = [
        f"t:{parsed.text}",
        f"r:{parsed.reply_qq_msg_id or ''}",
        f"a:{','.join(parsed.at_qq_ids)}",
        f"img:{','.join(img_tokens)}",
    ]
    if not parsed.text and not img_tokens:
        try:
            canonical_parts.append("raw:" + json.dumps(raw_message, ensure_ascii=False, sort_keys=True))
        except TypeError:
            canonical_parts.append(f"raw:{raw_message!r}")
    payload = "|".join(canonical_parts).encode("utf-8", errors="replace")
    return hashlib.sha256(payload).hexdigest()[:16]


class QqBridgeService:
    """Coordinates OneBot v11 reverse WS bots with Tide Town phone conversations and media."""

    def __init__(
        self,
        *,
        db: Database,
        settings: Settings,
        secrets: SecretManager,
        turn_orchestrator: Any = None,
        tts_service: Any = None,
        ws_hub: Any = None,
        http_client: httpx.AsyncClient | None = None,
        connection_hub: OneBotConnectionHub | None = None,
        message_id_bridge: MessageIdBridge | None = None,
        voice_only_fallback_timeout_s: float = DEFAULT_VOICE_ONLY_FALLBACK_TIMEOUT_S,
        inflight_wait_timeout_s: float = OUTBOUND_INFLIGHT_WAIT_TIMEOUT_S,
    ) -> None:
        self.db = db
        self.settings = settings
        self.secrets = secrets
        self.turn_orchestrator = turn_orchestrator
        self.tts_service = tts_service
        self.ws_hub = ws_hub
        self._http_client = http_client
        self.hub = connection_hub or OneBotConnectionHub()
        self.id_bridge = message_id_bridge or MessageIdBridge(max_entries=2000)
        self._voice_only_fallback_timeout_s = max(0.05, float(voice_only_fallback_timeout_s))
        self._inflight_wait_timeout_s = max(0.1, float(inflight_wait_timeout_s))

        self._active_single_dm_char_id: str = ""
        self._runtime_state_loaded: bool = False
        self._persisted_active_single_dm_char_id: str | None = None
        self._runtime_state_lock: asyncio.Lock = asyncio.Lock()
        self._config_write_lock: asyncio.Lock = asyncio.Lock()
        self._last_owner_qq: str | None = None
        self._closed: bool = False
        self._bg_tasks: set[asyncio.Task[Any]] = set()

        # Bounded inbound deduplication caches
        self._inbound_group_seen: OrderedDict[tuple[str, str], float] = OrderedDict()
        self._inbound_group_fp_seen: OrderedDict[tuple[str, str, str], tuple[float, str]] = OrderedDict()
        self._inbound_private_seen: OrderedDict[tuple[str, str], float] = OrderedDict()

        # Bounded outbound deduplication & voice fallback tracking
        self._outbound_delivery: OrderedDict[int, asyncio.Future[bool] | bool] = OrderedDict()
        self._sent_image_keys: OrderedDict[tuple[int, str], bool] = OrderedDict()
        self._inflight_image_keys: set[tuple[int, str]] = set()
        self._sent_audio_keys: OrderedDict[tuple[int, str], bool] = OrderedDict()
        self._inflight_audio_keys: set[tuple[int, str]] = set()
        self._pending_voice_only: dict[int, _PendingVoiceOnly] = {}
        self._voice_fallback_sent: OrderedDict[int, float] = OrderedDict()
        self._voice_fallback_inflight: dict[int, asyncio.Future[bool]] = {}

        # Per-target FIFO outbound locks, enqueue ordering chain, per-target queues, and Scheme 2A burst state
        self._outbound_target_locks: dict[tuple[str, str, str], asyncio.Lock] = {}
        self._last_outbound_burst_by_target: dict[tuple[str, str, str], tuple[str, str]] = {}
        self._enqueue_order_tail: asyncio.Future[None] | None = None
        self._outbound_target_queues: dict[tuple[str, str, str], asyncio.Queue[_QueuedOutboundMessage]] = {}
        self._outbound_target_workers: dict[tuple[str, str, str], asyncio.Task[None]] = {}
        self._routing_revision: int = 0
        self._routing_mutations_inflight: int = 0
        self._routing_idle_event: asyncio.Event = asyncio.Event()
        self._routing_idle_event.set()

        self._stats: dict[str, Any] = {
            "inbound_messages": 0,
            "outbound_messages": 0,
            "outbound_images": 0,
            "outbound_voices": 0,
            "last_error": None,
            "last_error_at": None,
        }

    # ------------------------------------------------------------------
    # Runtime snapshot, config helpers & background task management
    # ------------------------------------------------------------------

    def _record_error(self, message: str) -> None:
        cleaned = str(message or "").strip()[:500]
        if cleaned:
            self._stats["last_error"] = cleaned
            self._stats["last_error_at"] = utc_now_iso()

    def get_runtime_snapshot(self) -> dict[str, Any]:
        return {
            "connected_bots": self.hub.list_online_bots(),
            "active_single_dm_char_id": self._active_single_dm_char_id,
            "stats": {
                "inbound_messages": int(self._stats["inbound_messages"]),
                "outbound_messages": int(self._stats["outbound_messages"]),
                "outbound_images": int(self._stats["outbound_images"]),
                "outbound_voices": int(self._stats["outbound_voices"]),
                "last_error": self._stats["last_error"],
                "last_error_at": self._stats["last_error_at"],
            },
        }

    async def get_config_response(self) -> dict[str, Any]:
        await self._ensure_runtime_state_loaded()
        cfg = await load_qq_bridge_config(self.db, self.secrets, include_decrypted_token=False)
        return {
            "config": cfg,
            "ws_endpoint_path": QQ_WS_ENDPOINT_PATH,
            "runtime": self.get_runtime_snapshot(),
        }

    async def update_config(self, updates: dict[str, Any]) -> dict[str, Any]:
        await self._ensure_runtime_state_loaded()
        security_sensitive = bool(
            ("enabled" in updates and not bool(updates.get("enabled")))
            or ("access_token" in updates)
            or ("clear_access_token" in updates)
        )
        async with self._config_write_lock:
            async def _apply_and_enforce() -> dict[str, Any]:
                before_cfg = await load_qq_bridge_config(
                    self.db,
                    self.secrets,
                    include_decrypted_token=True,
                )
                before_pt = before_cfg.get("_access_token_plaintext")

                self._begin_routing_mutation()
                reconciled = False
                try:
                    saved = await save_qq_bridge_config(self.db, self.secrets, updates)
                    after_cfg = await load_qq_bridge_config(
                        self.db,
                        self.secrets,
                        include_decrypted_token=True,
                    )
                    after_pt = after_cfg.get("_access_token_plaintext")
                    if not after_cfg.get("enabled"):
                        closed = await self.hub.close_all(code=4403, reason="bridge_disabled")
                        if closed > 0:
                            logger.info(
                                "Closed %d active OneBot session(s) after QQ bridge was disabled",
                                closed,
                            )
                    elif before_pt != after_pt:
                        closed = await self.hub.close_all(code=4403, reason="token_updated")
                        if closed > 0:
                            logger.info(
                                "Closed %d active OneBot session(s) after access token change",
                                closed,
                            )
                    reconciled = True
                    return saved
                except AppError as exc:
                    if exc.status_code == 400:
                        # Pure input validation rejected before any DB mutation.
                        raise
                    if security_sensitive and not reconciled:
                        try:
                            closed = await self.hub.close_all(
                                code=4403,
                                reason="security_config_reconcile_failed",
                            )
                            if closed > 0:
                                logger.warning(
                                    "Fail-closed %d active OneBot session(s) after security-sensitive config error: %s",
                                    closed,
                                    exc,
                                )
                        except Exception as close_exc:  # noqa: BLE001
                            logger.warning(
                                "Failed fail-closed OneBot close_all during update_config error: %s",
                                close_exc,
                            )
                    raise
                except Exception as exc:  # noqa: BLE001
                    if security_sensitive and not reconciled:
                        try:
                            closed = await self.hub.close_all(
                                code=4403,
                                reason="security_config_reconcile_failed",
                            )
                            if closed > 0:
                                logger.warning(
                                    "Fail-closed %d active OneBot session(s) after post-write config error: %s",
                                    closed,
                                    exc,
                                )
                        except Exception as close_exc:  # noqa: BLE001
                            logger.warning(
                                "Failed fail-closed OneBot close_all during update_config failure: %s",
                                close_exc,
                            )
                    raise
                finally:
                    self._end_routing_mutation()

            saved = await _await_shielded(asyncio.create_task(_apply_and_enforce()))

        return {
            "config": saved,
            "ws_endpoint_path": QQ_WS_ENDPOINT_PATH,
            "runtime": self.get_runtime_snapshot(),
        }

    async def rotate_token(self) -> dict[str, Any]:
        async with self._config_write_lock:
            async def _rotate_and_revoke() -> dict[str, Any]:
                self._begin_routing_mutation()
                revoked = False
                try:
                    rotated = await rotate_qq_bridge_token(self.db, self.secrets)
                    closed = await self.hub.close_all(code=4403, reason="token_rotated")
                    revoked = True
                    if closed > 0:
                        logger.info(
                            "Closed %d active OneBot session(s) after access token rotation",
                            closed,
                        )
                    return rotated
                except Exception as exc:  # noqa: BLE001
                    if not revoked:
                        try:
                            closed = await self.hub.close_all(
                                code=4403,
                                reason="token_rotate_reconcile_failed",
                            )
                            if closed > 0:
                                logger.warning(
                                    "Fail-closed %d active OneBot session(s) after token rotation error: %s",
                                    closed,
                                    exc,
                                )
                        except Exception as close_exc:  # noqa: BLE001
                            logger.warning(
                                "Failed fail-closed OneBot close_all during rotate_token failure: %s",
                                close_exc,
                            )
                    raise
                finally:
                    self._end_routing_mutation()

            return await _await_shielded(asyncio.create_task(_rotate_and_revoke()))

    async def get_status_response(self) -> dict[str, Any]:
        await self._ensure_runtime_state_loaded()
        cfg = await load_qq_bridge_config(self.db, self.secrets, include_decrypted_token=False)
        return {
            "enabled": bool(cfg["enabled"]),
            "mode": str(cfg["mode"]),
            "ws_endpoint_path": QQ_WS_ENDPOINT_PATH,
            "runtime": self.get_runtime_snapshot(),
        }

    async def resolve_query_bot_qq(self, bot_qq: str | None = None) -> str:
        """Select a target online bot QQ for admin actions (/groups, /test-send) or raise 400."""
        cfg = await load_qq_bridge_config(self.db, self.secrets, include_decrypted_token=False)
        if not cfg.get("enabled"):
            raise AppError(
                ERR_QQ_BRIDGE_DISABLED,
                "QQ 手机桥接未启用",
                status_code=400,
            )

        online = self.hub.online_bot_qqs
        requested = str(bot_qq or "").strip()
        if requested:
            if requested not in online:
                raise AppError(
                    ERR_QQ_BRIDGE_BOT_OFFLINE,
                    f"QQ 小号 {requested} 当前未在线，请确认协议端已连入",
                    status_code=400,
                    detail={"bot_qq": requested},
                )
            return requested

        if not online:
            raise AppError(
                ERR_QQ_BRIDGE_BOT_OFFLINE,
                "当前没有在线的 QQ 小号，请先连接 OneBot 协议端后再试",
                status_code=400,
            )

        primary = select_primary_group_receiver(cfg, online)
        if primary and primary in online:
            return primary
        return online[0]

    async def list_bot_groups(self, bot_qq: str | None = None) -> dict[str, Any]:
        chosen_bot = await self.resolve_query_bot_qq(bot_qq)
        raw_groups = await self.hub.get_group_list(chosen_bot)
        groups = [
            {
                "group_id": str(item.get("group_id") or "").strip(),
                "group_name": str(item.get("group_name") or "").strip(),
                "member_count": int(item.get("member_count") or 0),
            }
            for item in raw_groups
            if str(item.get("group_id") or "").strip()
        ]
        return {
            "bot_qq": chosen_bot,
            "groups": groups,
        }

    async def send_test_message(
        self,
        *,
        target_type: Literal["private", "group"],
        target_id: str,
        bot_qq: str | None = None,
        message: str | None = None,
    ) -> dict[str, Any]:
        chosen_bot = await self.resolve_query_bot_qq(bot_qq)
        text = str(message or "").strip() or "【潮汐小镇】QQ 手机桥接测试消息：连接正常！"
        target_key = self._normalize_target_key(chosen_bot, target_type, target_id)
        async with self._get_outbound_target_lock(chosen_bot, target_type, target_id):
            try:
                qq_msg_id = await self.hub.send_message(
                    chosen_bot,
                    target_type,
                    target_id,
                    build_text_segments(text),
                )
            finally:
                self._last_outbound_burst_by_target.pop(target_key, None)
        return {
            "ok": True,
            "bot_qq": chosen_bot,
            "qq_message_id": qq_msg_id,
        }

    def _spawn_task(
        self,
        coro: Coroutine[Any, Any, Any],
        *,
        name: str,
    ) -> asyncio.Task[Any] | None:
        if self._closed:
            coro.close()
            logger.debug("QQ bridge service is closed; dropped task %s", name)
            return None
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            coro.close()
            logger.warning("QQ bridge cannot spawn task %s without running event loop", name)
            return None

        task = loop.create_task(coro, name=name)
        self._bg_tasks.add(task)

        def _on_done(done: asyncio.Task[Any]) -> None:
            self._bg_tasks.discard(done)
            try:
                exc = done.exception()
            except asyncio.CancelledError:
                return
            if exc is not None:
                logger.error(
                    "QQ bridge background task %s failed: %s",
                    name,
                    exc,
                    exc_info=(type(exc), exc, exc.__traceback__),
                )
                self._record_error(f"{name}: {exc}")

        task.add_done_callback(_on_done)
        return task

    def spawn_inbound_event(self, bot_qq: str, payload: dict[str, Any]) -> asyncio.Task[Any] | None:
        """Schedule inbound OneBot message handling off the WS receive loop to prevent deadlocks."""
        return self._spawn_task(
            self.handle_onebot_event(bot_qq, dict(payload)),
            name=f"qq-inbound-{bot_qq}",
        )

    def spawn_fetch_login_info(self, bot_qq: str) -> asyncio.Task[Any] | None:
        """Fetch bot login nickname in the background without blocking WS handshake or receive loop."""

        async def _runner() -> None:
            try:
                await self.hub.get_login_info(bot_qq)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Failed to fetch OneBot get_login_info for bot_qq=%s: %s",
                    bot_qq,
                    exc,
                )

        return self._spawn_task(_runner(), name=f"qq-login-info-{bot_qq}")

    async def aclose(self) -> None:
        """Gracefully cancel tracked background tasks, timers, and close all OneBot WS sessions."""
        self._closed = True
        self._routing_idle_event.set()

        # Cancel all pending voice-only fallback timers
        pending_voices = list(self._pending_voice_only.values())
        self._pending_voice_only.clear()
        for entry in pending_voices:
            if entry.timeout_task is not None and not entry.timeout_task.done():
                entry.timeout_task.cancel()

        # Cancel all tracked background tasks
        tasks = [t for t in list(self._bg_tasks) if not t.done()]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._bg_tasks.clear()

        # Drain any residual per-target FIFO queues and resolve enqueue tail before unblocking futures
        if self._enqueue_order_tail is not None and not self._enqueue_order_tail.done():
            self._enqueue_order_tail.set_result(None)
        self._enqueue_order_tail = None
        for q in list(self._outbound_target_queues.values()):
            while True:
                try:
                    leftover = q.get_nowait()
                except asyncio.QueueEmpty:
                    break
                if not leftover.delivery_future.done():
                    self._finish_outbound_delivery(leftover.message_id, leftover.delivery_future, False)
        self._outbound_target_queues.clear()
        self._outbound_target_workers.clear()

        # Unblock any waiting outbound deduplication futures
        for mid, val in list(self._outbound_delivery.items()):
            if isinstance(val, asyncio.Future) and not val.done():
                val.set_result(False)
                self._outbound_delivery[mid] = False

        self._last_outbound_burst_by_target.clear()
        for key in list(self._outbound_target_locks.keys()):
            if not self._outbound_target_locks[key].locked():
                self._outbound_target_locks.pop(key, None)

        await self.hub.close_all(code=1001, reason="server_shutdown")
        logger.info("QqBridgeService closed cleanly")

    # ------------------------------------------------------------------
    # Internal DB & dedupe helpers
    # ------------------------------------------------------------------

    def _preferred_owner_qq(self, cfg: dict[str, Any]) -> str | None:
        owners = [str(q).strip() for q in (cfg.get("owner_qq_ids") or []) if str(q).strip()]
        if self._last_owner_qq and self._last_owner_qq in owners:
            return self._last_owner_qq
        return owners[0] if owners else None

    async def _load_enabled_characters(self) -> list[dict[str, Any]]:
        rows = await self.db.fetchall(
            """
            SELECT id, name, aliases_json, sort_order
            FROM characters
            WHERE enabled = 1
            ORDER BY sort_order ASC, id ASC
            """
        )
        chars: list[dict[str, Any]] = []
        for row in rows:
            cid = str(row["id"] or "").strip()
            if not cid:
                continue
            chars.append(
                {
                    "id": cid,
                    "name": str(row["name"] or cid).strip(),
                    "aliases": _parse_aliases_json(row["aliases_json"]),
                    "sort_order": int(row["sort_order"] or 0),
                }
            )
        return chars

    async def _load_character_name(self, character_id: str) -> str:
        cid = str(character_id or "").strip()
        if not cid:
            return ""
        row = await self.db.fetchone("SELECT name FROM characters WHERE id = ?", (cid,))
        if row is not None and row["name"]:
            return str(row["name"]).strip()
        return cid

    async def _is_character_enabled(self, character_id: str) -> bool:
        cid = str(character_id or "").strip()
        if not cid:
            return False
        row = await self.db.fetchone("SELECT enabled FROM characters WHERE id = ?", (cid,))
        return row is not None and bool(row["enabled"])

    def _count_shared_private_chars(
        self,
        cfg: dict[str, Any],
        enabled_chars: list[dict[str, Any]],
    ) -> int:
        """Count enabled characters not bound to a dedicated 2-person DM group in single_bot mode."""
        mode = str(cfg.get("mode") or "single_bot").strip().lower()
        if mode != "single_bot":
            return 0
        dm_map = cfg.get("single_dm_group_map") or {}
        bound_cids = {
            str(cid).strip()
            for cid, gid in dm_map.items()
            if str(cid).strip() and str(gid or "").strip()
        }
        return sum(1 for ch in enabled_chars if ch["id"] not in bound_cids)

    async def _ensure_runtime_state_loaded(self) -> None:
        """Lazily restore persisted single_bot private DM focus on first access or restart."""
        if self._runtime_state_loaded or self._active_single_dm_char_id:
            self._runtime_state_loaded = True
            return
        async with self._runtime_state_lock:
            if self._runtime_state_loaded or self._active_single_dm_char_id:
                self._runtime_state_loaded = True
                return
            try:
                raw = await self.db.get_config(QQ_BRIDGE_RUNTIME_STATE_KEY, None)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Failed loading %s from system_config: %s",
                    QQ_BRIDGE_RUNTIME_STATE_KEY,
                    exc,
                )
                self._runtime_state_loaded = True
                return
            if isinstance(raw, dict):
                loaded_cid = str(raw.get("active_single_dm_char_id") or "").strip()
                self._persisted_active_single_dm_char_id = loaded_cid
                if loaded_cid and not self._active_single_dm_char_id:
                    self._active_single_dm_char_id = loaded_cid
                    logger.info(
                        "QQ single_bot restored active_single_dm_char_id=%s from %s",
                        loaded_cid,
                        QQ_BRIDGE_RUNTIME_STATE_KEY,
                    )
            self._runtime_state_loaded = True

    async def _set_active_single_dm_char_id(
        self,
        char_id: str,
        *,
        reason: str,
        require_enabled: bool = False,
    ) -> bool:
        """Update and persist single_bot active private DM focus in independent system_config key."""
        clean_cid = str(char_id or "").strip()
        async with self._runtime_state_lock:
            if require_enabled and clean_cid and not await self._is_character_enabled(clean_cid):
                logger.info(
                    "QQ single_bot skipped auto-follow focus for disabled character %s (reason=%s)",
                    clean_cid,
                    reason,
                )
                return False
            prev_cid = self._active_single_dm_char_id
            self._active_single_dm_char_id = clean_cid
            self._runtime_state_loaded = True
            should_persist = self._persisted_active_single_dm_char_id != clean_cid
            if should_persist:
                try:
                    await self.db.set_config(
                        QQ_BRIDGE_RUNTIME_STATE_KEY,
                        {
                            "active_single_dm_char_id": clean_cid,
                            "updated_at": utc_now_iso(),
                        },
                    )
                    self._persisted_active_single_dm_char_id = clean_cid
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "Failed persisting %s (active_single_dm_char_id=%s reason=%s): %s",
                        QQ_BRIDGE_RUNTIME_STATE_KEY,
                        clean_cid or "-",
                        reason,
                        exc,
                    )
        if prev_cid != clean_cid:
            logger.info(
                "QQ single_bot active_single_dm_char_id changed: %s -> %s (reason=%s)",
                prev_cid or "-",
                clean_cid or "-",
                reason,
            )
        return True

    async def _maybe_follow_single_dm_focus(
        self,
        *,
        cfg: dict[str, Any],
        target: OutboundTarget,
        room_key: str,
        character_id: str,
        reason: str,
    ) -> None:
        """Auto-follow single_bot shared private DM focus to the character who just spoke."""
        mode = str(cfg.get("mode") or "single_bot").strip().lower()
        cid = str(character_id or "").strip()
        if (
            mode != "single_bot"
            or target.target_type != "private"
            or not cid
            or room_key != f"phone:dm:{cid}"
        ):
            return
        await self._set_active_single_dm_char_id(cid, reason=reason, require_enabled=True)

    async def on_character_disabled(self, char_id: str) -> None:
        """Clear single_bot active focus, burst prefix state, and pending voice fallbacks when a character is disabled."""
        cid = str(char_id or "").strip()
        if not cid:
            return

        self._begin_routing_mutation()
        try:
            cleared_burst_keys = [
                target_key
                for target_key, (last_cid, _last_burst_gid) in list(self._last_outbound_burst_by_target.items())
                if last_cid == cid
            ]
            for target_key in cleared_burst_keys:
                self._last_outbound_burst_by_target.pop(target_key, None)

            cancelled_voice_mids: list[int] = []
            for mid, pending in list(self._pending_voice_only.items()):
                if pending.character_id == cid:
                    self._pop_pending_voice_only(mid)
                    cancelled_voice_mids.append(mid)
            if cancelled_voice_mids:
                logger.info(
                    "QQ bridge cancelled %d pending voice_only fallback(s) for disabled character %s (mids=%s)",
                    len(cancelled_voice_mids),
                    cid,
                    cancelled_voice_mids,
                )

            await self._ensure_runtime_state_loaded()
            cleared = False
            async with self._runtime_state_lock:
                if self._active_single_dm_char_id == cid:
                    self._active_single_dm_char_id = ""
                    self._runtime_state_loaded = True
                    cleared = True
                    try:
                        await self.db.set_config(
                            QQ_BRIDGE_RUNTIME_STATE_KEY,
                            {
                                "active_single_dm_char_id": "",
                                "updated_at": utc_now_iso(),
                            },
                        )
                        self._persisted_active_single_dm_char_id = ""
                    except Exception as exc:  # noqa: BLE001
                        logger.warning(
                            "Failed persisting cleared %s after disabling character %s: %s",
                            QQ_BRIDGE_RUNTIME_STATE_KEY,
                            cid,
                            exc,
                        )
            if cleared:
                logger.info(
                    "QQ single_bot cleared active_single_dm_char_id=%s because character was disabled",
                    cid,
                )
        finally:
            self._end_routing_mutation()

    def _is_authorized_single_bot_private_event(
        self,
        cfg: dict[str, Any],
        *,
        bot_qq: str,
        user_id: str,
    ) -> bool:
        if not user_id or user_id == bot_qq:
            return False
        owner_qq_set = {str(q).strip() for q in (cfg.get("owner_qq_ids") or []) if str(q).strip()}
        if user_id not in owner_qq_set:
            return False
        configured_bot = str(cfg.get("single_bot_qq") or "").strip()
        if configured_bot and configured_bot != bot_qq:
            return False
        return True

    async def _resolve_single_dm_quoted_character(
        self,
        *,
        bot_qq: str,
        reply_qq_msg_id: str,
    ) -> tuple[str | None, int | None]:
        """Resolve (quoted_char_id, timeline_msg_id) for a single_bot private quote reply."""
        reply_id = str(reply_qq_msg_id or "").strip()
        if not reply_id:
            return None, None

        timeline_msg_id = self.id_bridge.get_timeline_id(
            bot_qq,
            reply_id,
            fallback_any_bot=False,
        )
        quoted_char_id: str | None = None

        if timeline_msg_id is not None:
            try:
                row = await self.db.fetchone(
                    "SELECT room_key, sender_type, sender_id FROM timeline_messages WHERE id = ?",
                    (int(timeline_msg_id),),
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Failed querying timeline_messages for quoted msg_id=%d: %s",
                    int(timeline_msg_id),
                    exc,
                )
                row = None
            if row is not None:
                rk = str(row["room_key"] or "").strip()
                if not rk.startswith("phone:dm:"):
                    logger.info(
                        "QQ single_bot private quote-reply ignored non-DM timeline msg_id=%d "
                        "(room_key=%r reply_qq_msg_id=%s)",
                        int(timeline_msg_id),
                        rk,
                        reply_id,
                    )
                    return None, None
                dm_cid = rk.removeprefix("phone:dm:").strip()
                if dm_cid:
                    quoted_char_id = dm_cid
                if not quoted_char_id:
                    sender_type = str(row["sender_type"] or "").strip().lower()
                    sender_id = str(row["sender_id"] or "").strip()
                    if sender_type == "character" and sender_id:
                        quoted_char_id = sender_id
                return quoted_char_id, timeline_msg_id

        quoted_char_id = self.id_bridge.get_character_id(
            bot_qq,
            reply_id,
            fallback_any_bot=False,
        )
        if not quoted_char_id:
            return None, None

        return quoted_char_id, timeline_msg_id

    async def _maybe_reply_disabled_quoted_character(
        self,
        *,
        bot_qq: str,
        user_id: str,
        qq_msg_id: str | None,
        quoted_char_id: str,
        reply_qq_msg_id: str,
    ) -> bool:
        """If quoted_char_id refers to an existing disabled character, reply politely and block misrouting."""
        row = await self.db.fetchone(
            "SELECT name, enabled FROM characters WHERE id = ?",
            (quoted_char_id,),
        )
        if row is None or bool(row["enabled"]):
            return False
        disabled_name = str(row["name"] or quoted_char_id).strip()
        logger.info(
            "QQ single_bot private quote-reply blocked: quoted character %s (%s) is disabled "
            "(user=%s reply_qq_msg_id=%s)",
            quoted_char_id,
            disabled_name,
            user_id,
            reply_qq_msg_id,
        )
        await self._safe_send_qq_text(
            bot_qq,
            "private",
            user_id,
            f"（提示：{disabled_name}当前已停用封存，暂无法回复消息；可发送「/列表」查看启用中的居民，或在角色页重新启用）",
            reply_qq_msg_id=qq_msg_id,
        )
        return True

    async def _load_message_tv_share(self, message_id: int) -> dict[str, Any] | None:
        try:
            row = await self.db.fetchone(
                "SELECT metadata_json FROM timeline_messages WHERE id = ?",
                (int(message_id),),
            )
        except Exception:  # noqa: BLE001
            return None
        if row is None or not row["metadata_json"]:
            return None
        try:
            parsed = json.loads(row["metadata_json"])
        except (TypeError, ValueError):
            return None
        if isinstance(parsed, dict) and isinstance(parsed.get("tv_share"), dict):
            return dict(parsed["tv_share"])
        return None

    def _prune_ttl_map(
        self,
        cache: OrderedDict[Any, float],
        *,
        now: float,
        ttl_s: float,
    ) -> None:
        cutoff = now - ttl_s
        while cache:
            oldest_key, oldest_ts = next(iter(cache.items()))
            if oldest_ts < cutoff:
                cache.pop(oldest_key, None)
            else:
                break

    def _is_duplicate_inbound_private_msg(self, bot_qq: str, qq_msg_id: str | None) -> bool:
        qmid = str(qq_msg_id or "").strip()
        if not qmid:
            return False
        now = time.monotonic()
        self._prune_ttl_map(self._inbound_private_seen, now=now, ttl_s=INBOUND_DEDUPE_TTL_S)
        key = (str(bot_qq).strip(), f"priv:{qmid}")
        if key in self._inbound_private_seen:
            self._inbound_private_seen.move_to_end(key)
            return True
        self._inbound_private_seen[key] = now
        while len(self._inbound_private_seen) > INBOUND_DEDUPE_MAX:
            self._inbound_private_seen.popitem(last=False)
        return False

    def _is_duplicate_inbound_group_msg(
        self,
        *,
        group_id: str,
        bot_qq: str,
        user_id: str,
        qq_msg_id: str | None,
        msg_seq: str | None,
        content_hash: str | None,
        enable_cross_bot_fp: bool,
    ) -> bool:
        """Multi-key group deduplication covering message_seq, message_id, and 5s cross-bot fingerprint."""
        now = time.monotonic()
        gid = str(group_id).strip()
        bqq = str(bot_qq).strip()
        self._prune_ttl_map(self._inbound_group_seen, now=now, ttl_s=INBOUND_DEDUPE_TTL_S)

        fp_cutoff = now - INBOUND_CROSS_BOT_FP_TTL_S
        while self._inbound_group_fp_seen:
            oldest_fp_key, (oldest_fp_ts, _oldest_bot) = next(iter(self._inbound_group_fp_seen.items()))
            if oldest_fp_ts < fp_cutoff:
                self._inbound_group_fp_seen.pop(oldest_fp_key, None)
            else:
                break

        id_keys: list[tuple[str, str]] = []
        clean_seq = str(msg_seq or "").strip()
        clean_id = str(qq_msg_id or "").strip()
        if clean_seq:
            id_keys.append((gid, f"seq:{clean_seq}"))
        if clean_id:
            id_keys.append((gid, f"id:{clean_id}"))

        duplicate = False
        for key in id_keys:
            if key in self._inbound_group_seen:
                self._inbound_group_seen.move_to_end(key)
                duplicate = True

        fp_key: tuple[str, str, str] | None = None
        if enable_cross_bot_fp and content_hash and user_id:
            fp_key = (gid, str(user_id).strip(), content_hash)
            prev_fp = self._inbound_group_fp_seen.get(fp_key)
            if prev_fp is not None:
                prev_ts, prev_bot = prev_fp
                if (now - prev_ts) <= INBOUND_CROSS_BOT_FP_TTL_S and prev_bot != bqq:
                    duplicate = True

        # Always register all keys present on this event so failover across bots hits subsequent lookups
        for key in id_keys:
            self._inbound_group_seen[key] = now
            self._inbound_group_seen.move_to_end(key)
        while len(self._inbound_group_seen) > INBOUND_DEDUPE_MAX:
            self._inbound_group_seen.popitem(last=False)

        if fp_key is not None and not duplicate:
            self._inbound_group_fp_seen[fp_key] = (now, bqq)
            self._inbound_group_fp_seen.move_to_end(fp_key)
            while len(self._inbound_group_fp_seen) > INBOUND_DEDUPE_MAX:
                self._inbound_group_fp_seen.popitem(last=False)

        return duplicate

    def _trim_outbound_delivery_cache(self) -> None:
        while len(self._outbound_delivery) > OUTBOUND_DEDUPE_MAX:
            evicted = False
            for key, val in list(self._outbound_delivery.items()):
                if isinstance(val, bool):
                    self._outbound_delivery.pop(key, None)
                    evicted = True
                    break
            if not evicted:
                self._outbound_delivery.popitem(last=False)

    def _begin_or_await_outbound_delivery(
        self,
        message_id: int,
    ) -> tuple[bool, asyncio.Future[bool] | None, bool]:
        mid = int(message_id)
        existing = self._outbound_delivery.get(mid)
        if existing is not None:
            self._outbound_delivery.move_to_end(mid)
            if isinstance(existing, bool):
                return False, None, existing
            return False, existing, False

        fut: asyncio.Future[bool] = asyncio.get_running_loop().create_future()
        self._outbound_delivery[mid] = fut
        self._trim_outbound_delivery_cache()
        return True, fut, False

    def _finish_outbound_delivery(
        self,
        message_id: int,
        fut: asyncio.Future[bool],
        ok: bool,
    ) -> None:
        mid = int(message_id)
        result = bool(ok)
        self._outbound_delivery[mid] = result
        self._outbound_delivery.move_to_end(mid)
        if not fut.done():
            fut.set_result(result)
        self._trim_outbound_delivery_cache()

    async def _await_inflight_text_if_any(self, message_id: int) -> None:
        entry = self._outbound_delivery.get(int(message_id))
        if isinstance(entry, asyncio.Future) and not entry.done():
            try:
                await asyncio.wait_for(
                    asyncio.shield(entry),
                    timeout=self._inflight_wait_timeout_s,
                )
            except asyncio.TimeoutError:
                logger.warning(
                    "QQ bridge timed out waiting for in-flight text delivery (msg_id=%d timeout=%.1fs)",
                    int(message_id),
                    self._inflight_wait_timeout_s,
                )
            except Exception:  # noqa: BLE001
                pass

    def _mark_media_sent(
        self,
        cache: OrderedDict[tuple[int, str], bool],
        key: tuple[int, str],
    ) -> None:
        cache[key] = True
        cache.move_to_end(key)
        while len(cache) > MEDIA_DEDUPE_MAX:
            cache.popitem(last=False)

    def _mark_voice_fallback_sent(self, message_id: int) -> None:
        mid = int(message_id)
        self._voice_fallback_sent[mid] = time.monotonic()
        self._voice_fallback_sent.move_to_end(mid)
        while len(self._voice_fallback_sent) > VOICE_FALLBACK_DEDUPE_MAX:
            self._voice_fallback_sent.popitem(last=False)

    @staticmethod
    def _normalize_target_key(
        bot_qq: str,
        target_type: str,
        target_id: str,
    ) -> tuple[str, str, str]:
        return (
            str(bot_qq or "").strip(),
            str(target_type or "").strip().lower(),
            str(target_id or "").strip(),
        )

    def _get_outbound_target_lock(
        self,
        bot_qq: str,
        target_type: str,
        target_id: str,
    ) -> asyncio.Lock:
        key = self._normalize_target_key(bot_qq, target_type, target_id)
        lock = self._outbound_target_locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self._outbound_target_locks[key] = lock
        return lock

    def _should_add_outbound_prefix(
        self,
        *,
        target_key: tuple[str, str, str],
        default_add_prefix: bool,
        character_id: str,
        burst_group_id: str,
        burst_index: int | None,
    ) -> bool:
        """Scheme 2A: omit repeated 【character_name】 prefix only on consecutive bubbles of the same burst."""
        if not default_add_prefix:
            return False
        if not burst_group_id or burst_index is None or burst_index <= 0:
            return True
        if self._last_outbound_burst_by_target.get(target_key) == (character_id, burst_group_id):
            return False
        return True

    def _begin_routing_mutation(self) -> None:
        self._routing_revision += 1
        self._routing_mutations_inflight += 1
        self._routing_idle_event.clear()

    def _end_routing_mutation(self) -> None:
        self._routing_mutations_inflight = max(0, self._routing_mutations_inflight - 1)
        self._routing_revision += 1
        if self._routing_mutations_inflight == 0:
            self._routing_idle_event.set()

    @contextlib.contextmanager
    def routing_mutation_guard(self) -> Iterator[None]:
        """Public reentrant routing-fence context manager bracketing external DB mutations (e.g. character enabled)."""
        self._begin_routing_mutation()
        try:
            yield
        finally:
            self._end_routing_mutation()

    def _is_routing_revision_stable(self, expected_rev: int) -> bool:
        return (
            not self._closed
            and self._routing_revision == expected_rev
            and self._routing_mutations_inflight == 0
        )

    async def _resolve_live_outbound_target(
        self,
        *,
        room_key: str,
        character_id: str,
        require_character_id: bool = True,
        require_send_images: bool = False,
        require_send_voice: bool = False,
    ) -> tuple[
        bool,
        str | None,
        dict[str, Any] | None,
        OutboundTarget | None,
        dict[str, dict[str, Any]],
        int,
    ]:
        """Re-validate live bridge/character state and re-resolve outbound target under seqlock revision guard."""
        for _round in range(OUTBOUND_TARGET_RESOLVE_MAX_ROUNDS):
            if self._closed:
                return False, "qq_bridge_closed", None, None, {}, self._routing_revision
            if self._routing_mutations_inflight > 0:
                try:
                    await asyncio.wait_for(
                        self._routing_idle_event.wait(),
                        timeout=max(5.0, self._inflight_wait_timeout_s),
                    )
                except asyncio.TimeoutError:
                    return False, "routing_revision_unstable", None, None, {}, self._routing_revision
                if self._closed:
                    return False, "qq_bridge_closed", None, None, {}, self._routing_revision

            rev_start = self._routing_revision
            cfg_live = await load_qq_bridge_config(self.db, self.secrets, include_decrypted_token=False)
            if not cfg_live.get("enabled"):
                if not self._is_routing_revision_stable(rev_start):
                    continue
                return False, "qq_bridge_disabled", cfg_live, None, {}, rev_start
            if require_send_images and not bool(cfg_live.get("send_images", True)):
                if not self._is_routing_revision_stable(rev_start):
                    continue
                return False, "send_images_disabled", cfg_live, None, {}, rev_start
            if require_send_voice and not bool(cfg_live.get("send_voice", True)):
                if not self._is_routing_revision_stable(rev_start):
                    continue
                return False, "send_voice_disabled", cfg_live, None, {}, rev_start

            enabled_chars = await self._load_enabled_characters()
            enabled_by_id = {c["id"]: c for c in enabled_chars}
            cid = str(character_id or "").strip()
            if cid:
                if cid not in enabled_by_id:
                    if not self._is_routing_revision_stable(rev_start):
                        continue
                    return False, "character_disabled", cfg_live, None, enabled_by_id, rev_start
            elif require_character_id:
                return False, "character_disabled", cfg_live, None, enabled_by_id, rev_start

            live_target = resolve_outbound_target(
                cfg_live,
                room_key=room_key,
                character_id=cid,
                online_bot_qqs=self.hub.online_bot_qqs,
                primary_owner_qq=self._preferred_owner_qq(cfg_live),
                shared_private_char_count=self._count_shared_private_chars(cfg_live, enabled_chars),
            )
            if not self._is_routing_revision_stable(rev_start):
                continue
            if live_target is None:
                return False, "no_online_bot_target", cfg_live, None, enabled_by_id, rev_start

            return True, None, cfg_live, live_target, enabled_by_id, rev_start

        return False, "routing_revision_unstable", None, None, {}, self._routing_revision

    def _enqueue_target_message(
        self,
        target_key: tuple[str, str, str],
        item: _QueuedOutboundMessage,
    ) -> bool:
        """Append an outbound message to its target FIFO queue and lazily start a single consumer."""
        if self._closed:
            return False
        q = self._outbound_target_queues.get(target_key)
        if q is None:
            q = asyncio.Queue()
            self._outbound_target_queues[target_key] = q
        q.put_nowait(item)
        worker = self._outbound_target_workers.get(target_key)
        if worker is None or worker.done():
            new_worker = self._spawn_task(
                self._run_outbound_target_worker(target_key, q),
                name=f"qq-target-fifo-{target_key[0]}-{target_key[1]}-{target_key[2]}",
            )
            if new_worker is None:
                while not q.empty():
                    try:
                        dropped = q.get_nowait()
                    except asyncio.QueueEmpty:
                        break
                    if not dropped.delivery_future.done():
                        self._finish_outbound_delivery(dropped.message_id, dropped.delivery_future, False)
                if self._outbound_target_queues.get(target_key) is q:
                    self._outbound_target_queues.pop(target_key, None)
                return False
            self._outbound_target_workers[target_key] = new_worker
        return True

    async def _run_outbound_target_worker(
        self,
        target_key: tuple[str, str, str],
        q: asyncio.Queue[_QueuedOutboundMessage],
    ) -> None:
        """Strictly serialize outbound message.new items for one target_key and exit cleanly when drained."""
        current_task = asyncio.current_task()
        try:
            while not self._closed:
                try:
                    item = q.get_nowait()
                except asyncio.QueueEmpty:
                    if self._outbound_target_queues.get(target_key) is q:
                        self._outbound_target_queues.pop(target_key, None)
                    if self._outbound_target_workers.get(target_key) is current_task:
                        self._outbound_target_workers.pop(target_key, None)
                    return

                try:
                    await self._handle_ws_message_new(
                        item.payload,
                        message_id=item.message_id,
                        delivery_future=item.delivery_future,
                        initial_target=item.initial_target,
                        queued_item=item,
                    )
                except asyncio.CancelledError:
                    if not item.delivery_future.done():
                        self._finish_outbound_delivery(item.message_id, item.delivery_future, False)
                    raise
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "QQ target FIFO worker failed (target=%s msg_id=%d): %s",
                        target_key,
                        item.message_id,
                        exc,
                    )
                    if not item.delivery_future.done():
                        self._finish_outbound_delivery(item.message_id, item.delivery_future, False)
        finally:
            while True:
                try:
                    leftover = q.get_nowait()
                except asyncio.QueueEmpty:
                    break
                if not leftover.delivery_future.done():
                    self._finish_outbound_delivery(leftover.message_id, leftover.delivery_future, False)
            if self._outbound_target_queues.get(target_key) is q and q.empty():
                self._outbound_target_queues.pop(target_key, None)
            if self._outbound_target_workers.get(target_key) is current_task:
                self._outbound_target_workers.pop(target_key, None)

    async def _safe_send_qq_text(
        self,
        bot_qq: str,
        target_type: Literal["private", "group"],
        target_id: str,
        text: str,
        *,
        reply_qq_msg_id: str | None = None,
    ) -> str | None:
        clean_text = str(text or "")
        if not clean_text or not target_id:
            return None
        target_key = self._normalize_target_key(bot_qq, target_type, target_id)
        try:
            async with self._get_outbound_target_lock(bot_qq, target_type, target_id):
                try:
                    return await self.hub.send_message(
                        bot_qq,
                        target_type,
                        target_id,
                        build_text_segments(clean_text, reply_qq_msg_id=reply_qq_msg_id),
                    )
                finally:
                    self._last_outbound_burst_by_target.pop(target_key, None)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "QQ bridge failed sending helper text (bot=%s target=%s:%s): %s",
                bot_qq,
                target_type,
                target_id,
                exc,
            )
            self._record_error(f"send_text: {exc}")
            return None

    # ------------------------------------------------------------------
    # Inbound OneBot v11 -> Tide Town flow
    # ------------------------------------------------------------------

    def _resolve_single_bot_switch_target(
        self,
        arg: str,
        enabled_chars: list[dict[str, Any]],
    ) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
        """Match `/切 <arg>` by 1-based index, exact id/name/alias, or unique substring."""
        cleaned = str(arg or "").strip()
        if not cleaned:
            return None, []

        if cleaned.isdigit():
            idx = int(cleaned)
            if 1 <= idx <= len(enabled_chars):
                return enabled_chars[idx - 1], []
            return None, []

        lowered = cleaned.lower()
        for ch in enabled_chars:
            if ch["id"].lower() == lowered or ch["name"].lower() == lowered:
                return ch, []
        for ch in enabled_chars:
            for alias in ch.get("aliases") or ():
                if alias.lower() == lowered:
                    return ch, []
        matches: list[dict[str, Any]] = []
        for ch in enabled_chars:
            if lowered in ch["name"].lower() or any(
                lowered in alias.lower() for alias in (ch.get("aliases") or ())
            ):
                matches.append(ch)
        if len(matches) == 1:
            return matches[0], []
        return None, matches

    async def _handle_single_bot_command(
        self,
        *,
        action: str,
        arg: str,
        cfg: dict[str, Any],
        bot_qq: str,
        user_id: str,
        qq_msg_id: str | None,
        enabled_chars: list[dict[str, Any]],
    ) -> None:
        enabled_ids = [c["id"] for c in enabled_chars]
        char_name_by_id = {c["id"]: c["name"] for c in enabled_chars}

        effective_char_id = ""
        if self._active_single_dm_char_id and self._active_single_dm_char_id in char_name_by_id:
            effective_char_id = self._active_single_dm_char_id
        else:
            default_cid = str(cfg.get("single_default_char_id") or "").strip()
            if default_cid and default_cid in char_name_by_id:
                effective_char_id = default_cid
            elif enabled_ids:
                effective_char_id = enabled_ids[0]

        if action == "list":
            lines = ["小镇居民列表："]
            for idx, ch in enumerate(enabled_chars, start=1):
                mark = "（当前私聊）" if ch["id"] == effective_char_id else ""
                lines.append(f"{idx}. {ch['name']}{mark}")
            lines.append("发送「/切 编号或角色名」即可切换当前私聊对象。")
            reply_text = "\n".join(lines)
        elif action == "status":
            active_name = char_name_by_id.get(effective_char_id, effective_char_id or "未设置")
            online_cnt = len(self.hub.online_bot_qqs)
            reply_text = (
                f"当前私聊对象：{active_name}\n"
                f"桥接模式：单小号模式 · 在线小号 {online_cnt} 个\n"
                "可用指令：/列表、/状态、/切 <角色名或编号>"
            )
        elif action == "switch":
            target, ambiguous = self._resolve_single_bot_switch_target(arg, enabled_chars)
            if target is not None:
                await self._set_active_single_dm_char_id(target["id"], reason="slash_switch")
                reply_text = f"已切换当前私聊对象为：{target['name']}（后续私聊消息将直接发给{target['name']}）"
                logger.info(
                    "QQ single_bot active private DM character switched to %s (%s) by owner=%s",
                    target["id"],
                    target["name"],
                    user_id,
                )
            elif ambiguous:
                names = "、".join(c["name"] for c in ambiguous[:5])
                reply_text = f"匹配到多位居民（{names}），请输入更完整的名字或先发「/列表」按编号切换。"
            else:
                reply_text = f"未找到名为「{arg}」的启用居民，请发送「/列表」查看可切换的角色。"
        else:
            return

        await self._safe_send_qq_text(
            bot_qq,
            "private",
            user_id,
            reply_text,
            reply_qq_msg_id=qq_msg_id,
        )

    async def _ingest_inbound_images(
        self,
        *,
        bot_qq: str,
        parsed: ParsedInboundMessage,
    ) -> list[dict[str, Any]]:
        """Download or decode inbound QQ images with per-image error isolation."""
        candidates: list[tuple[str, str]] = []
        seen_keys: set[str] = set()

        for seg in parsed.raw_segments:
            if seg.get("type") != "image":
                continue
            data = seg.get("data") if isinstance(seg.get("data"), dict) else {}
            url = str(data.get("url") or "").strip()
            file_val = str(data.get("file") or "").strip()
            if not url and file_val.startswith(("http://", "https://")):
                url = file_val
            dedupe_key = url or file_val
            if dedupe_key and dedupe_key not in seen_keys:
                seen_keys.add(dedupe_key)
                candidates.append((url, file_val))

        if not candidates:
            for url in parsed.image_urls:
                if url and url not in seen_keys:
                    seen_keys.add(url)
                    candidates.append((url, ""))
            for file_val in parsed.image_files:
                if file_val and file_val not in seen_keys:
                    seen_keys.add(file_val)
                    url = file_val if file_val.startswith(("http://", "https://")) else ""
                    candidates.append((url, file_val))

        attachments: list[dict[str, Any]] = []
        for idx, (url, file_val) in enumerate(candidates, start=1):
            filename_hint = (
                Path(file_val).name
                if file_val and not file_val.startswith(("http://", "https://", "base64://", "data:"))
                else f"qq_image_{idx}"
            )
            try:
                upload: dict[str, Any] | None = None
                if url:
                    upload = await download_qq_image_to_upload(
                        self.settings,
                        url,
                        http_client=self._http_client,
                        filename_hint=filename_hint,
                    )
                elif file_val:
                    lower_file = file_val.lower()
                    if lower_file.startswith(("base64://", "data:image/")):
                        upload = decode_base64_image_to_upload(
                            self.settings,
                            file_val,
                            filename_hint=filename_hint,
                        )
                    else:
                        img_info = await self.hub.get_image(bot_qq, file_val)
                        info_url = str(img_info.get("url") or "").strip()
                        info_b64 = str(img_info.get("base64") or "").strip()
                        info_file = str(img_info.get("file") or "").strip()
                        if info_url:
                            upload = await download_qq_image_to_upload(
                                self.settings,
                                info_url,
                                http_client=self._http_client,
                                filename_hint=filename_hint,
                            )
                        elif info_b64:
                            upload = decode_base64_image_to_upload(
                                self.settings,
                                info_b64,
                                filename_hint=filename_hint,
                            )
                        elif info_file.startswith(("http://", "https://")):
                            upload = await download_qq_image_to_upload(
                                self.settings,
                                info_file,
                                http_client=self._http_client,
                                filename_hint=filename_hint,
                            )
                        elif info_file.lower().startswith(("base64://", "data:image/")):
                            upload = decode_base64_image_to_upload(
                                self.settings,
                                info_file,
                                filename_hint=filename_hint,
                            )
                        else:
                            logger.warning(
                                "QQ inbound get_image returned neither downloadable url nor base64 (bot=%s file=%r)",
                                bot_qq,
                                file_val,
                            )
                if upload is not None:
                    attachments.append(upload)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "QQ inbound image #%d failed and was isolated (bot=%s): %s",
                    idx,
                    bot_qq,
                    exc,
                )
                self._record_error(f"inbound_image: {exc}")

        return attachments

    def _format_all_asleep_notice(
        self,
        deferred_notices: list[dict[str, Any]],
        *,
        is_group: bool,
    ) -> str:
        if not deferred_notices:
            return ""
        if len(deferred_notices) == 1 and not is_group:
            item = deferred_notices[0]
            cname = str(item.get("character_name") or "").strip()
            notice = str(item.get("notice") or "").strip() or "她现在正在熟睡，醒来后会看手机回复你的消息"
            if cname and cname not in notice:
                return f"（{cname}：{notice}）"
            return f"（{notice}）"

        names = [
            str(item.get("character_name") or item.get("character_id") or "").strip()
            for item in deferred_notices
        ]
        clean_names = [n for n in names if n]
        if clean_names:
            return f"（{'、'.join(clean_names)}现在都在熟睡，醒来后会看手机回复你的消息）"
        return "（大家现在都在熟睡，醒来后会看手机回复你的消息）"

    async def _watch_turn_run(
        self,
        *,
        run: Any,
        queue: asyncio.Queue[dict[str, Any] | None],
        bot_qq: str,
        qq_msg_id: str | None,
        reply_target_type: Literal["private", "group"],
        reply_target_id: str,
        is_group: bool,
        total_target_count: int,
        user_bound: bool,
        deferred_notices: list[dict[str, Any]],
        saw_character_reply: bool,
        target_char_id: str | None = None,
    ) -> None:
        """Consume turn events until completion, bind user message ID if needed, and unsubscribe cleanly."""
        bound = user_bound
        saw_reply = saw_character_reply
        notices = list(deferred_notices)
        try:
            while True:
                evt = await queue.get()
                if evt is None:
                    break
                if not isinstance(evt, dict):
                    continue
                evt_type = str(evt.get("type") or "")
                if evt_type == "user_saved" and not bound and qq_msg_id:
                    mid = evt.get("message_id")
                    if mid is not None:
                        self.id_bridge.bind(bot_qq, qq_msg_id, int(mid), char_id=target_char_id)
                        bound = True
                elif evt_type == "defer_asleep":
                    notices.append(evt)
                elif evt_type == "character_done" and not evt.get("silent"):
                    saw_reply = True
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.warning("QQ turn watcher exited with error (bot=%s): %s", bot_qq, exc)
        finally:
            subscribers = getattr(run, "subscribers", None)
            if isinstance(subscribers, set):
                subscribers.discard(queue)

        all_targets_asleep = len(notices) >= max(1, total_target_count)
        if all_targets_asleep and not saw_reply and not self._closed:
            notice_text = self._format_all_asleep_notice(notices, is_group=is_group)
            if notice_text:
                await self._safe_send_qq_text(
                    bot_qq,
                    reply_target_type,
                    reply_target_id,
                    notice_text,
                    reply_qq_msg_id=qq_msg_id,
                )

    async def handle_onebot_event(
        self,
        bot_qq: str,
        payload: dict[str, Any],
        *,
        online_bot_qqs_override: list[str] | None = None,
    ) -> None:
        """Process a single inbound OneBot v11 event frame end-to-end."""
        if not isinstance(payload, dict):
            return

        post_type = str(payload.get("post_type") or "").strip().lower()
        if post_type != "message":
            logger.debug("QQ inbound ignored non-message post_type=%r (bot=%s)", post_type, bot_qq)
            return

        cfg = await load_qq_bridge_config(self.db, self.secrets, include_decrypted_token=False)
        if not cfg.get("enabled"):
            logger.debug("QQ inbound ignored: bridge is disabled (bot=%s)", bot_qq)
            return

        bot_qq_s = str(bot_qq or payload.get("self_id") or "").strip()
        message_type = str(payload.get("message_type") or "").strip().lower()
        user_id = str(payload.get("user_id") or "").strip()
        raw_group_id = payload.get("group_id")
        group_id = (
            str(raw_group_id).strip()
            if raw_group_id is not None and str(raw_group_id).strip()
            else None
        )
        raw_msg_id = payload.get("message_id")
        qq_msg_id = (
            str(raw_msg_id).strip()
            if raw_msg_id is not None and str(raw_msg_id).strip()
            else None
        )
        raw_msg_seq = payload.get("message_seq")
        msg_seq = (
            str(raw_msg_seq).strip()
            if raw_msg_seq is not None and str(raw_msg_seq).strip()
            else None
        )
        raw_message = payload.get("message")
        if raw_message is None or raw_message == "":
            raw_message = payload.get("raw_message")

        await self._ensure_runtime_state_loaded()
        enabled_chars = await self._load_enabled_characters()
        enabled_char_ids = [c["id"] for c in enabled_chars]
        char_name_by_id = {c["id"]: c["name"] for c in enabled_chars}
        mode = str(cfg.get("mode") or "single_bot").strip().lower()

        route = resolve_inbound_route(
            cfg,
            bot_qq=bot_qq_s,
            message_type=message_type,
            user_id=user_id,
            group_id=group_id,
            enabled_char_ids=enabled_char_ids,
            active_single_dm_char_id=self._active_single_dm_char_id or None,
        )
        if route is None:
            if (
                not enabled_char_ids
                and mode == "single_bot"
                and message_type == "private"
                and self._is_authorized_single_bot_private_event(
                    cfg,
                    bot_qq=bot_qq_s,
                    user_id=user_id,
                )
            ):
                parsed_disabled = parse_onebot_message(raw_message, self_id=bot_qq_s)
                if (
                    parsed_disabled.reply_qq_msg_id
                    and not self._is_duplicate_inbound_private_msg(bot_qq_s, qq_msg_id)
                ):
                    quoted_cid, _ = await self._resolve_single_dm_quoted_character(
                        bot_qq=bot_qq_s,
                        reply_qq_msg_id=parsed_disabled.reply_qq_msg_id,
                    )
                    if quoted_cid:
                        await self._maybe_reply_disabled_quoted_character(
                            bot_qq=bot_qq_s,
                            user_id=user_id,
                            qq_msg_id=qq_msg_id,
                            quoted_char_id=quoted_cid,
                            reply_qq_msg_id=parsed_disabled.reply_qq_msg_id,
                        )
            return

        # Multi-bot shared group primary receiver check (strict: empty online_bots blocks too!)
        if mode == "multi_bot" and message_type == "group":
            online_bots = (
                list(online_bot_qqs_override)
                if online_bot_qqs_override is not None
                else self.hub.online_bot_qqs
            )
            primary_bot = select_primary_group_receiver(cfg, online_bots)
            if primary_bot != bot_qq_s:
                logger.debug(
                    "QQ multi_bot group event skipped on non-primary/offline bot=%s "
                    "(primary=%s online=%d group=%s msg_id=%s msg_seq=%s)",
                    bot_qq_s,
                    primary_bot or "-",
                    len(online_bots),
                    group_id,
                    qq_msg_id,
                    msg_seq,
                )
                return

        bot_qq_to_char_name: dict[str, str] = {}
        if mode == "multi_bot":
            for entry in cfg.get("multi_bot_accounts") or []:
                if not isinstance(entry, dict) or not entry.get("enabled", True):
                    continue
                bqq = str(entry.get("bot_qq") or "").strip()
                cid = str(entry.get("character_id") or "").strip()
                if bqq and cid in char_name_by_id:
                    bot_qq_to_char_name[bqq] = char_name_by_id[cid]

        parsed = parse_onebot_message(
            raw_message,
            self_id=bot_qq_s,
            bot_qq_to_char_name=bot_qq_to_char_name,
        )

        # Inbound deduplication:
        # - Group (multi_bot + single_bot): seq + id + 5s cross-bot content fingerprint (multi_bot)
        # - Private (single_bot + multi_bot): (bot_qq, priv:<qq_msg_id>) 60s TTL
        if message_type == "group" and group_id:
            content_hash = (
                _compute_group_content_hash(parsed, raw_message)
                if mode == "multi_bot"
                else None
            )
            if self._is_duplicate_inbound_group_msg(
                group_id=group_id,
                bot_qq=bot_qq_s,
                user_id=user_id,
                qq_msg_id=qq_msg_id,
                msg_seq=msg_seq,
                content_hash=content_hash,
                enable_cross_bot_fp=(mode == "multi_bot"),
            ):
                logger.debug(
                    "QQ duplicate group message skipped (mode=%s bot=%s group=%s msg_id=%s msg_seq=%s)",
                    mode,
                    bot_qq_s,
                    group_id,
                    qq_msg_id,
                    msg_seq,
                )
                return
        elif message_type == "private":
            if self._is_duplicate_inbound_private_msg(bot_qq_s, qq_msg_id):
                logger.debug(
                    "QQ duplicate private message skipped (bot=%s user=%s msg_id=%s)",
                    bot_qq_s,
                    user_id,
                    qq_msg_id,
                )
                return

        # Single-bot private shortcut commands (/列表, /状态, /切)
        if (
            mode == "single_bot"
            and message_type == "private"
            and bool(cfg.get("single_allow_private_switch", True))
        ):
            cmd = parse_single_bot_command(parsed.text)
            if cmd is not None:
                action, arg = cmd
                await self._handle_single_bot_command(
                    action=action,
                    arg=arg,
                    cfg=cfg,
                    bot_qq=bot_qq_s,
                    user_id=user_id,
                    qq_msg_id=qq_msg_id,
                    enabled_chars=enabled_chars,
                )
                return

        # Single-bot private quote-reply precise routing (highest priority for shared private window)
        quote_override_char_id: str | None = None
        single_private_reply_to_id: int | None = None
        resolved_single_private_quote = False
        if mode == "single_bot" and message_type == "private" and parsed.reply_qq_msg_id:
            resolved_single_private_quote = True
            quoted_char_id, single_private_reply_to_id = (
                await self._resolve_single_dm_quoted_character(
                    bot_qq=bot_qq_s,
                    reply_qq_msg_id=parsed.reply_qq_msg_id,
                )
            )
            if quoted_char_id:
                if quoted_char_id not in char_name_by_id:
                    if await self._maybe_reply_disabled_quoted_character(
                        bot_qq=bot_qq_s,
                        user_id=user_id,
                        qq_msg_id=qq_msg_id,
                        quoted_char_id=quoted_char_id,
                        reply_qq_msg_id=parsed.reply_qq_msg_id,
                    ):
                        return
                    logger.info(
                        "QQ single_bot private quote-reply target char=%s not found in characters table; "
                        "keeping default route (reply_qq_msg_id=%s)",
                        quoted_char_id,
                        parsed.reply_qq_msg_id,
                    )
                    if quoted_char_id != route.target_char_id:
                        single_private_reply_to_id = None
                else:
                    dm_map = cfg.get("single_dm_group_map") or {}
                    bound_gid = str(dm_map.get(quoted_char_id) or "").strip()
                    if not bound_gid:
                        route = InboundRoute(
                            room_key=f"phone:dm:{quoted_char_id}",
                            channel="phone",
                            visible_char_ids=[quoted_char_id],
                            kind="dm",
                            target_char_id=quoted_char_id,
                        )
                        quote_override_char_id = quoted_char_id
                        logger.info(
                            "QQ single_bot private quote-reply routed to phone:dm:%s "
                            "(reply_qq_msg_id=%s timeline_msg_id=%s)",
                            quoted_char_id,
                            parsed.reply_qq_msg_id,
                            single_private_reply_to_id,
                        )
                    else:
                        logger.info(
                            "QQ single_bot private quote-reply skipped route override: char=%s is bound to "
                            "dedicated DM group=%s (reply_qq_msg_id=%s)",
                            quoted_char_id,
                            bound_gid,
                            parsed.reply_qq_msg_id,
                        )
                        if quoted_char_id != route.target_char_id:
                            single_private_reply_to_id = None

        # Group @-mention filter (applies only to shared phone:group, NOT 2-person DM groups)
        if route.kind == "group" and bool(cfg.get("require_at_in_group", False)):
            bot_candidates: set[str] = set(self.hub.online_bot_qqs) | {bot_qq_s}
            if mode == "multi_bot":
                for entry in cfg.get("multi_bot_accounts") or []:
                    if isinstance(entry, dict) and entry.get("enabled", True):
                        bqq = str(entry.get("bot_qq") or "").strip()
                        if bqq:
                            bot_candidates.add(bqq)
                fb_qq = str(cfg.get("multi_fallback_bot_qq") or "").strip()
                if fb_qq:
                    bot_candidates.add(fb_qq)
            at_any_bot = parsed.is_at_self or bool(set(parsed.at_qq_ids) & bot_candidates)
            if not at_any_bot:
                logger.debug(
                    "QQ group message ignored: require_at_in_group=True and no bot @mentioned (bot=%s group=%s)",
                    bot_qq_s,
                    group_id,
                )
                return

        # Inbound image ingestion (isolated per image)
        attachments: list[dict[str, Any]] = []
        if bool(cfg.get("receive_images", True)) and (parsed.image_urls or parsed.image_files):
            attachments = await self._ingest_inbound_images(bot_qq=bot_qq_s, parsed=parsed)

        if parsed.text == "" and not attachments:
            logger.debug(
                "QQ inbound ignored: empty text and no valid attachments (bot=%s msg_id=%s)",
                bot_qq_s,
                qq_msg_id,
            )
            return

        if self.turn_orchestrator is None:
            logger.warning("QQ inbound dropped: turn_orchestrator is not wired")
            return

        if quote_override_char_id:
            await self._set_active_single_dm_char_id(quote_override_char_id, reason="quote_reply")

        reply_target_type: Literal["private", "group"] = (
            "group" if message_type == "group" else "private"
        )
        reply_target_id = (group_id or "") if message_type == "group" else user_id

        # Same-room phone guard check when bypass_same_room_guard is False
        bypass_same_room = bool(cfg.get("bypass_same_room_guard", True))
        if not bypass_same_room:
            try:
                await self.turn_orchestrator.assert_phone_allowed("phone", route.visible_char_ids)
            except AppError as exc:
                if exc.status_code == 409 or exc.code == "ERR_CHARACTER_IN_SAME_ROOM":
                    await self._safe_send_qq_text(
                        bot_qq_s,
                        reply_target_type,
                        reply_target_id,
                        f"（提示：{exc.message}）",
                        reply_qq_msg_id=qq_msg_id,
                    )
                    return
                raise

        # Quote reply restoration via MessageIdBridge (group allows cross-bot lookup for multi_bot)
        reply_to_message_id: int | None = None
        if parsed.reply_qq_msg_id:
            if resolved_single_private_quote:
                reply_to_message_id = single_private_reply_to_id
            else:
                reply_to_message_id = self.id_bridge.get_timeline_id(
                    bot_qq_s,
                    parsed.reply_qq_msg_id,
                    fallback_any_bot=(message_type == "group"),
                )

        self._last_owner_qq = user_id

        start_kwargs: dict[str, Any] = {
            "channel": "phone",
            "room_key": route.room_key,
            "visible_char_ids": list(route.visible_char_ids),
            "content": parsed.text,
            "attachments": attachments,
            "reply_to_message_id": reply_to_message_id,
        }
        if _accepts_kwarg(self.turn_orchestrator.start_send_turn, "allow_same_room_phone"):
            start_kwargs["allow_same_room_phone"] = bypass_same_room

        try:
            run, queue = await self.turn_orchestrator.start_send_turn(**start_kwargs)
        except ValueError as exc:
            # Stale/recalled/cross-room reply_to_message_id: retry gracefully without quote binding
            if reply_to_message_id is not None:
                logger.warning(
                    "QQ inbound reply_to_message_id=%s rejected (%s); retrying without reply target",
                    reply_to_message_id,
                    exc,
                )
                start_kwargs["reply_to_message_id"] = None
                run, queue = await self.turn_orchestrator.start_send_turn(**start_kwargs)
            else:
                raise
        except AppError as exc:
            if exc.status_code == 409 or exc.code == "ERR_CHARACTER_IN_SAME_ROOM":
                await self._safe_send_qq_text(
                    bot_qq_s,
                    reply_target_type,
                    reply_target_id,
                    f"（提示：{exc.message}）",
                    reply_qq_msg_id=qq_msg_id,
                )
                return
            self._record_error(f"start_send_turn: {exc.message}")
            raise

        self._stats["inbound_messages"] += 1

        def _discard_queue() -> None:
            subscribers = getattr(run, "subscribers", None)
            if isinstance(subscribers, set):
                subscribers.discard(queue)

        # Drain synchronously-queued events immediately so user message_id binds before LLM finishes
        user_bound = False
        saw_character_reply = False
        finished = False
        deferred_notices: list[dict[str, Any]] = []

        try:
            while True:
                try:
                    evt = queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
                if evt is None:
                    finished = True
                    break
                if not isinstance(evt, dict):
                    continue
                evt_type = str(evt.get("type") or "")
                if evt_type == "user_saved" and qq_msg_id:
                    mid = evt.get("message_id")
                    if mid is not None:
                        self.id_bridge.bind(
                            bot_qq_s,
                            qq_msg_id,
                            int(mid),
                            char_id=(route.target_char_id if route.room_key.startswith("phone:dm:") else None),
                        )
                        user_bound = True
                elif evt_type == "defer_asleep":
                    deferred_notices.append(evt)
                elif evt_type == "character_done" and not evt.get("silent"):
                    saw_character_reply = True
        except Exception:
            _discard_queue()
            raise

        total_target_count = len(route.visible_char_ids)
        if finished:
            _discard_queue()
            if len(deferred_notices) >= max(1, total_target_count) and not saw_character_reply:
                notice_text = self._format_all_asleep_notice(
                    deferred_notices,
                    is_group=(route.kind == "group"),
                )
                if notice_text:
                    await self._safe_send_qq_text(
                        bot_qq_s,
                        reply_target_type,
                        reply_target_id,
                        notice_text,
                        reply_qq_msg_id=qq_msg_id,
                    )
        else:
            watch_task = self._spawn_task(
                self._watch_turn_run(
                    run=run,
                    queue=queue,
                    bot_qq=bot_qq_s,
                    qq_msg_id=qq_msg_id,
                    reply_target_type=reply_target_type,
                    reply_target_id=reply_target_id,
                    is_group=(route.kind == "group"),
                    total_target_count=total_target_count,
                    user_bound=user_bound,
                    deferred_notices=deferred_notices,
                    saw_character_reply=saw_character_reply,
                    target_char_id=(route.target_char_id if route.room_key.startswith("phone:dm:") else None),
                ),
                name=f"qq-turn-watch-{getattr(run, 'run_id', 'run')}",
            )
            if watch_task is None:
                _discard_queue()
            else:
                watch_task.add_done_callback(lambda _t: _discard_queue())

    # ------------------------------------------------------------------
    # Outbound Tide Town -> OneBot v11 flow
    # ------------------------------------------------------------------

    async def _send_voice_only_fallback_text(
        self,
        pending: _PendingVoiceOnly,
        *,
        reason: str,
    ) -> bool:
        mid = int(pending.message_id)
        if (
            self._closed
            or mid in self._voice_fallback_sent
            or mid in self._voice_fallback_inflight
        ):
            return False

        # Claim inflight atomically with a Future BEFORE the first await so a racing audio_ready
        # can await the outcome: skip on True (no double-send), or take over on False (no loss).
        fut: asyncio.Future[bool] = asyncio.get_running_loop().create_future()
        self._voice_fallback_inflight[mid] = fut
        delivered = False
        try:
            cfg = await load_qq_bridge_config(self.db, self.secrets, include_decrypted_token=False)
            if not cfg.get("enabled"):
                return False

            enabled_chars = await self._load_enabled_characters()
            enabled_ids = {c["id"] for c in enabled_chars}
            if pending.character_id not in enabled_ids:
                logger.info(
                    "QQ voice_only fallback skipped: character %s is disabled (msg_id=%d reason=%s)",
                    pending.character_id,
                    mid,
                    reason,
                )
                return False

            target = resolve_outbound_target(
                cfg,
                room_key=pending.room_key,
                character_id=pending.character_id,
                online_bot_qqs=self.hub.online_bot_qqs,
                primary_owner_qq=self._preferred_owner_qq(cfg),
                shared_private_char_count=self._count_shared_private_chars(cfg, enabled_chars),
            )
            if target is None:
                logger.debug(
                    "QQ voice_only fallback skipped (no online bot target): msg_id=%d reason=%s",
                    mid,
                    reason,
                )
                return False

            if not str(pending.voice_text or "").strip():
                return False

            current_target = target
            live_cfg = cfg
            final_target = target
            try:
                for attempt in range(OUTBOUND_TARGET_REBIND_MAX_ATTEMPTS):
                    target_key = self._normalize_target_key(
                        current_target.bot_qq,
                        current_target.target_type,
                        current_target.target_id,
                    )
                    next_target: OutboundTarget | None = None
                    async with self._get_outbound_target_lock(
                        current_target.bot_qq,
                        current_target.target_type,
                        current_target.target_id,
                    ):
                        (
                            allowed,
                            block_reason,
                            checked_cfg,
                            live_target,
                            _live_enabled_by_id,
                            resolved_rev,
                        ) = await self._resolve_live_outbound_target(
                            room_key=pending.room_key,
                            character_id=pending.character_id,
                        )
                        if not allowed or live_target is None:
                            logger.info(
                                "QQ voice_only fallback aborted after lock recheck: "
                                "reason=%s msg_id=%d char=%s fallback_reason=%s",
                                block_reason,
                                mid,
                                pending.character_id,
                                reason,
                            )
                            return False
                        live_target_key = self._normalize_target_key(
                            live_target.bot_qq,
                            live_target.target_type,
                            live_target.target_id,
                        )
                        if live_target_key != target_key or not self._is_routing_revision_stable(resolved_rev):
                            next_target = live_target
                        else:
                            if checked_cfg is not None:
                                live_cfg = checked_cfg
                            final_target = live_target
                            formatted = format_character_text(
                                pending.voice_text,
                                character_name=pending.character_name,
                                add_prefix=live_target.add_name_prefix,
                            )
                            if not formatted:
                                return False
                            if not self._is_routing_revision_stable(resolved_rev):
                                next_target = live_target
                            else:
                                try:
                                    qq_msg_id = await self.hub.send_message(
                                        live_target.bot_qq,
                                        live_target.target_type,
                                        live_target.target_id,
                                        build_text_segments(formatted),
                                    )
                                except BaseException:
                                    self._last_outbound_burst_by_target.pop(live_target_key, None)
                                    raise
                                self._last_outbound_burst_by_target[live_target_key] = (
                                    pending.character_id,
                                    "",
                                )
                                self._mark_voice_fallback_sent(mid)
                                delivered = True
                                if qq_msg_id:
                                    self.id_bridge.bind(
                                        live_target.bot_qq,
                                        qq_msg_id,
                                        mid,
                                        char_id=(
                                            pending.character_id
                                            if pending.room_key.startswith("phone:dm:")
                                            else None
                                        ),
                                    )
                                self._stats["outbound_messages"] += 1
                                break

                    if next_target is not None:
                        logger.info(
                            "QQ voice_only fallback target changed while queued; rebinding lock "
                            "(msg_id=%d char=%s %s -> %s:%s:%s)",
                            mid,
                            pending.character_id,
                            target_key,
                            next_target.bot_qq,
                            next_target.target_type,
                            next_target.target_id,
                        )
                        current_target = next_target
                        if attempt == OUTBOUND_TARGET_REBIND_MAX_ATTEMPTS - 1:
                            logger.warning(
                                "QQ voice_only fallback aborted: target changed repeatedly (msg_id=%d char=%s)",
                                mid,
                                pending.character_id,
                            )
                            return False
                    else:
                        break
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "QQ voice_only text fallback failed (msg_id=%d reason=%s): %s",
                    mid,
                    reason,
                    exc,
                )
                self._record_error(f"voice_fallback: {exc}")
                return False

            if not delivered:
                return False

            await self._maybe_follow_single_dm_focus(
                cfg=live_cfg,
                target=final_target,
                room_key=pending.room_key,
                character_id=pending.character_id,
                reason="outbound_voice_fallback",
            )
            logger.info(
                "QQ voice_only message fell back to text (msg_id=%d char=%s reason=%s)",
                mid,
                pending.character_id,
                reason,
            )
            return True
        finally:
            if self._voice_fallback_inflight.get(mid) is fut:
                self._voice_fallback_inflight.pop(mid, None)
            if not fut.done():
                fut.set_result(delivered)

    def _register_pending_voice_only(
        self,
        *,
        message_id: int,
        room_key: str,
        character_id: str,
        character_name: str,
        voice_text: str,
    ) -> None:
        mid = int(message_id)
        existing = self._pending_voice_only.pop(mid, None)
        if existing is not None and existing.timeout_task is not None and not existing.timeout_task.done():
            existing.timeout_task.cancel()

        pending = _PendingVoiceOnly(
            message_id=mid,
            room_key=room_key,
            character_id=character_id,
            character_name=character_name,
            voice_text=voice_text,
            created_at=time.monotonic(),
        )
        self._pending_voice_only[mid] = pending

        async def _timeout_fallback() -> None:
            await asyncio.sleep(self._voice_only_fallback_timeout_s)
            active = self._pending_voice_only.pop(mid, None)
            if active is None:
                return
            await self._send_voice_only_fallback_text(active, reason="timeout")

        pending.timeout_task = self._spawn_task(
            _timeout_fallback(),
            name=f"qq-voice-only-timeout-{mid}",
        )

    def _pop_pending_voice_only(self, message_id: int) -> _PendingVoiceOnly | None:
        pending = self._pending_voice_only.pop(int(message_id), None)
        if pending is not None and pending.timeout_task is not None and not pending.timeout_task.done():
            pending.timeout_task.cancel()
        return pending

    async def on_ws_event(
        self,
        event_type: str,
        payload: dict[str, Any],
        _client_types: frozenset[str] | None = None,
    ) -> None:
        """Non-blocking WSHub event listener: validates in 0ms and spawns tracked async delivery tasks."""
        if self._closed or not isinstance(payload, dict):
            return

        if event_type == "message.new":
            msg = payload.get("message") if isinstance(payload.get("message"), dict) else {}
            room_key = str(payload.get("room_key") or msg.get("room_key") or "").strip()
            if not _is_allowed_phone_room(room_key):
                return
            sender_type = str(
                msg.get("sender_type") or payload.get("sender_type") or ""
            ).strip().lower()
            if sender_type != "character":
                return
            raw_mid = payload.get("message_id")
            if raw_mid is None:
                raw_mid = msg.get("id")
            if raw_mid is None:
                logger.debug("QQ outbound skipped message.new without message_id (room_key=%s)", room_key)
                return
            message_id = int(raw_mid)

            # Synchronously reserve in-flight Future before spawning so concurrent deliver_proactive /
            # image_ready / audio_ready coordinate deterministically while ws_hub.broadcast returns in 0ms!
            is_leader, fut, _prior_ok = self._begin_or_await_outbound_delivery(message_id)
            if not is_leader or fut is None:
                logger.debug("QQ outbound message.new deduplicated (message_id=%d)", message_id)
                return

            # Decouple strict arrival-order enqueueing (pure local DB/config resolution, ~0.2ms, zero network I/O)
            # from actual OneBot network sending inside per-target FIFO queues so slow sends never cause timeout
            # overtaking and distinct targets (e.g. group vs DM, or multi_bot per-character bots) stay concurrent!
            enqueue_done: asyncio.Future[None] = asyncio.get_running_loop().create_future()
            prev_enqueue = self._enqueue_order_tail
            if prev_enqueue is not None and prev_enqueue.done():
                prev_enqueue = None
            self._enqueue_order_tail = enqueue_done

            def _cleanup_enqueue_tail(
                _done_fut: asyncio.Future[None],
                cur_fut: asyncio.Future[None] = enqueue_done,
            ) -> None:
                if self._enqueue_order_tail is cur_fut:
                    self._enqueue_order_tail = None

            enqueue_done.add_done_callback(_cleanup_enqueue_tail)

            task = self._spawn_task(
                self._enqueue_ws_message_new(
                    dict(payload),
                    message_id=message_id,
                    delivery_future=fut,
                    prev_enqueue_future=prev_enqueue,
                    enqueue_done_future=enqueue_done,
                ),
                name=f"qq-ws-enqueue-{message_id}",
            )
            if task is None:
                if not enqueue_done.done():
                    enqueue_done.set_result(None)
                self._finish_outbound_delivery(message_id, fut, False)
            return

        if event_type == "message.image_ready":
            if not _is_allowed_phone_room(payload.get("room_key")):
                return
            if payload.get("message_id") is None or not isinstance(payload.get("attachment"), dict):
                return
            self._spawn_task(
                self._handle_ws_image_ready(dict(payload)),
                name=f"qq-ws-img-{payload.get('message_id')}",
            )
            return

        if event_type == "message.audio_ready":
            if not _is_allowed_phone_room(payload.get("room_key")):
                return
            if payload.get("message_id") is None:
                return
            self._spawn_task(
                self._handle_ws_audio_ready(dict(payload)),
                name=f"qq-ws-audio-{payload.get('message_id')}",
            )
            return

        if event_type == "message.audio_failed":
            if not _is_allowed_phone_room(payload.get("room_key")):
                return
            if payload.get("message_id") is None:
                return
            self._spawn_task(
                self._handle_ws_audio_failed(dict(payload)),
                name=f"qq-ws-audio-fail-{payload.get('message_id')}",
            )

    async def _enqueue_ws_message_new(
        self,
        payload: dict[str, Any],
        *,
        message_id: int,
        delivery_future: asyncio.Future[bool],
        prev_enqueue_future: asyncio.Future[None] | None,
        enqueue_done_future: asyncio.Future[None],
    ) -> None:
        """Resolve outbound target in strict arrival order (no network I/O) and enqueue onto its target FIFO."""
        enqueued = False
        msg = payload.get("message") if isinstance(payload.get("message"), dict) else {}
        room_key = str(payload.get("room_key") or msg.get("room_key") or "").strip()
        try:
            if prev_enqueue_future is not None and not prev_enqueue_future.done():
                await asyncio.shield(prev_enqueue_future)

            if self._closed or not _is_allowed_phone_room(room_key):
                self._finish_outbound_delivery(message_id, delivery_future, False)
                return

            sender_type = str(
                msg.get("sender_type") or payload.get("sender_type") or ""
            ).strip().lower()
            if sender_type != "character":
                self._finish_outbound_delivery(message_id, delivery_future, False)
                return

            cfg = await load_qq_bridge_config(self.db, self.secrets, include_decrypted_token=False)
            if not cfg.get("enabled"):
                self._finish_outbound_delivery(message_id, delivery_future, False)
                return

            char_id = str(
                payload.get("character_id")
                or msg.get("sender_id")
                or (room_key.removeprefix("phone:dm:") if room_key.startswith("phone:dm:") else "")
            ).strip()
            if not char_id:
                self._finish_outbound_delivery(message_id, delivery_future, False)
                return

            enabled_chars = await self._load_enabled_characters()
            enabled_by_id = {c["id"]: c for c in enabled_chars}
            if char_id not in enabled_by_id:
                logger.info(
                    "QQ outbound message.new skipped: character %s is disabled (msg_id=%d room_key=%s)",
                    char_id,
                    message_id,
                    room_key,
                )
                self._finish_outbound_delivery(message_id, delivery_future, False)
                return

            char_name = str(msg.get("sender_name") or payload.get("character_name") or "").strip()
            if not char_name:
                char_name = enabled_by_id[char_id]["name"]

            content = str(msg.get("content") if "content" in msg else (payload.get("content") or ""))
            raw_metadata = msg.get("metadata") if isinstance(msg.get("metadata"), dict) else payload.get("metadata")
            metadata = raw_metadata if isinstance(raw_metadata, dict) else {}
            voice_only = bool(metadata.get("voice_only", False))
            voice_text = str(metadata.get("voice_text") or content or "").strip()

            if voice_only and bool(cfg.get("send_voice", True)) and voice_text:
                self._register_pending_voice_only(
                    message_id=message_id,
                    room_key=room_key,
                    character_id=char_id,
                    character_name=char_name,
                    voice_text=voice_text,
                )
                self._finish_outbound_delivery(message_id, delivery_future, True)
                return

            target = resolve_outbound_target(
                cfg,
                room_key=room_key,
                character_id=char_id,
                online_bot_qqs=self.hub.online_bot_qqs,
                primary_owner_qq=self._preferred_owner_qq(cfg),
                shared_private_char_count=self._count_shared_private_chars(cfg, enabled_chars),
            )
            if target is None:
                self._finish_outbound_delivery(message_id, delivery_future, False)
                return

            target_key = self._normalize_target_key(
                target.bot_qq,
                target.target_type,
                target.target_id,
            )
            enqueued = self._enqueue_target_message(
                target_key,
                _QueuedOutboundMessage(
                    payload=payload,
                    message_id=message_id,
                    delivery_future=delivery_future,
                    initial_target=target,
                ),
            )
            if not enqueued:
                self._finish_outbound_delivery(message_id, delivery_future, False)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "QQ outbound message.new enqueue failed (msg_id=%d room_key=%s): %s",
                message_id,
                room_key,
                exc,
            )
            self._record_error(f"outbound_enqueue: {exc}")
            if not enqueued and not delivery_future.done():
                self._finish_outbound_delivery(message_id, delivery_future, False)
        finally:
            if not enqueue_done_future.done():
                enqueue_done_future.set_result(None)
            if not enqueued and not delivery_future.done():
                self._finish_outbound_delivery(message_id, delivery_future, False)

    async def _handle_ws_message_new(
        self,
        payload: dict[str, Any],
        *,
        message_id: int | None = None,
        delivery_future: asyncio.Future[bool] | None = None,
        initial_target: OutboundTarget | None = None,
        queued_item: _QueuedOutboundMessage | None = None,
    ) -> None:
        msg = payload.get("message") if isinstance(payload.get("message"), dict) else {}
        room_key = str(payload.get("room_key") or msg.get("room_key") or "").strip()

        fut = delivery_future
        mid = message_id
        if mid is None:
            raw_mid = payload.get("message_id")
            if raw_mid is None:
                raw_mid = msg.get("id")
            if raw_mid is None:
                return
            mid = int(raw_mid)

        if fut is None:
            is_leader, fut, _prior_ok = self._begin_or_await_outbound_delivery(mid)
            if not is_leader or fut is None:
                return

        migrated_to_queue = False
        try:
            if self._closed or not _is_allowed_phone_room(room_key):
                self._finish_outbound_delivery(mid, fut, False)
                return

            sender_type = str(
                msg.get("sender_type") or payload.get("sender_type") or ""
            ).strip().lower()
            if sender_type != "character":
                self._finish_outbound_delivery(mid, fut, False)
                return

            char_id = str(
                payload.get("character_id")
                or msg.get("sender_id")
                or (room_key.removeprefix("phone:dm:") if room_key.startswith("phone:dm:") else "")
            ).strip()
            if not char_id:
                self._finish_outbound_delivery(mid, fut, False)
                return

            content = str(msg.get("content") if "content" in msg else (payload.get("content") or ""))
            raw_metadata = msg.get("metadata") if isinstance(msg.get("metadata"), dict) else payload.get("metadata")
            metadata = raw_metadata if isinstance(raw_metadata, dict) else {}
            tv_share = metadata.get("tv_share") if isinstance(metadata.get("tv_share"), dict) else None
            voice_only = bool(metadata.get("voice_only", False))
            voice_text = str(metadata.get("voice_text") or content or "").strip()
            burst_group_id = str(metadata.get("burst_group_id") or "").strip()
            burst_index = _parse_burst_index(metadata.get("burst_index"))
            char_name = str(msg.get("sender_name") or payload.get("character_name") or "").strip()

            cfg: dict[str, Any] | None = None
            target = initial_target
            if target is None:
                cfg = await load_qq_bridge_config(self.db, self.secrets, include_decrypted_token=False)
                if not cfg.get("enabled"):
                    self._finish_outbound_delivery(mid, fut, False)
                    return

                enabled_chars = await self._load_enabled_characters()
                enabled_by_id = {c["id"]: c for c in enabled_chars}
                if char_id not in enabled_by_id:
                    logger.info(
                        "QQ outbound message.new skipped: character %s is disabled (msg_id=%d room_key=%s)",
                        char_id,
                        mid,
                        room_key,
                    )
                    self._finish_outbound_delivery(mid, fut, False)
                    return

                if not char_name:
                    char_name = enabled_by_id[char_id]["name"]

                # Voice-only message: defer text until TTS succeeds (voice) or fails/times out (text fallback)
                if voice_only and bool(cfg.get("send_voice", True)) and voice_text:
                    self._register_pending_voice_only(
                        message_id=mid,
                        room_key=room_key,
                        character_id=char_id,
                        character_name=char_name,
                        voice_text=voice_text,
                    )
                    self._finish_outbound_delivery(mid, fut, True)
                    return

                target = resolve_outbound_target(
                    cfg,
                    room_key=room_key,
                    character_id=char_id,
                    online_bot_qqs=self.hub.online_bot_qqs,
                    primary_owner_qq=self._preferred_owner_qq(cfg),
                    shared_private_char_count=self._count_shared_private_chars(cfg, enabled_chars),
                )
                if target is None:
                    self._finish_outbound_delivery(mid, fut, False)
                    return

            body_text = voice_text if (voice_only and not content.strip()) else content
            current_target = target
            live_cfg = cfg
            final_target = target
            delivered_ok = False
            for attempt in range(OUTBOUND_TARGET_REBIND_MAX_ATTEMPTS):
                target_key = self._normalize_target_key(
                    current_target.bot_qq,
                    current_target.target_type,
                    current_target.target_id,
                )
                next_target: OutboundTarget | None = None
                migrate_target: OutboundTarget | None = None
                async with self._get_outbound_target_lock(
                    current_target.bot_qq,
                    current_target.target_type,
                    current_target.target_id,
                ):
                    (
                        allowed,
                        block_reason,
                        checked_cfg,
                        live_target,
                        live_enabled_by_id,
                        resolved_rev,
                    ) = await self._resolve_live_outbound_target(
                        room_key=room_key,
                        character_id=char_id,
                    )
                    if not allowed or live_target is None:
                        logger.info(
                            "QQ outbound message.new aborted after lock recheck: "
                            "reason=%s char=%s msg_id=%d room_key=%s",
                            block_reason,
                            char_id,
                            mid,
                            room_key,
                        )
                        break

                    live_target_key = self._normalize_target_key(
                        live_target.bot_qq,
                        live_target.target_type,
                        live_target.target_id,
                    )
                    if live_target_key != target_key:
                        if queued_item is not None:
                            migrate_target = live_target
                        else:
                            next_target = live_target
                    elif not self._is_routing_revision_stable(resolved_rev):
                        next_target = live_target
                    else:
                        if checked_cfg is not None:
                            live_cfg = checked_cfg
                        final_target = live_target
                        effective_char_name = char_name or live_enabled_by_id[char_id]["name"]
                        effective_add_prefix = self._should_add_outbound_prefix(
                            target_key=live_target_key,
                            default_add_prefix=live_target.add_name_prefix,
                            character_id=char_id,
                            burst_group_id=burst_group_id,
                            burst_index=burst_index,
                        )
                        formatted = format_character_text(
                            body_text,
                            character_name=effective_char_name,
                            add_prefix=effective_add_prefix,
                            tv_share=tv_share,
                        )
                        if not formatted:
                            break
                        if not self._is_routing_revision_stable(resolved_rev):
                            next_target = live_target
                        else:
                            try:
                                qq_msg_id = await self.hub.send_message(
                                    live_target.bot_qq,
                                    live_target.target_type,
                                    live_target.target_id,
                                    build_text_segments(formatted),
                                )
                            except BaseException:
                                self._last_outbound_burst_by_target.pop(live_target_key, None)
                                raise
                            self._last_outbound_burst_by_target[live_target_key] = (
                                char_id,
                                burst_group_id,
                            )
                            if qq_msg_id:
                                self.id_bridge.bind(
                                    live_target.bot_qq,
                                    qq_msg_id,
                                    mid,
                                    char_id=(char_id if room_key.startswith("phone:dm:") else None),
                                )
                            self._stats["outbound_messages"] += 1
                            delivered_ok = True
                            break

                if migrate_target is not None and queued_item is not None:
                    if queued_item.rebind_hops >= OUTBOUND_TARGET_REBIND_MAX_HOPS:
                        logger.warning(
                            "QQ outbound message.new aborted: exceeded FIFO target migration hops "
                            "(msg_id=%d char=%s hops=%d %s -> %s:%s:%s)",
                            mid,
                            char_id,
                            queued_item.rebind_hops,
                            target_key,
                            migrate_target.bot_qq,
                            migrate_target.target_type,
                            migrate_target.target_id,
                        )
                        break
                    dest_key = self._normalize_target_key(
                        migrate_target.bot_qq,
                        migrate_target.target_type,
                        migrate_target.target_id,
                    )
                    logger.info(
                        "QQ outbound message.new target migrated; enqueuing at destination FIFO tail "
                        "(msg_id=%d char=%s hop=%d %s -> %s)",
                        mid,
                        char_id,
                        queued_item.rebind_hops + 1,
                        target_key,
                        dest_key,
                    )
                    migrated_to_queue = self._enqueue_target_message(
                        dest_key,
                        _QueuedOutboundMessage(
                            payload=payload,
                            message_id=mid,
                            delivery_future=fut,
                            initial_target=migrate_target,
                            rebind_hops=queued_item.rebind_hops + 1,
                        ),
                    )
                    if migrated_to_queue:
                        return
                    break

                if next_target is not None:
                    logger.info(
                        "QQ outbound message.new target changed while queued; rebinding lock "
                        "(msg_id=%d char=%s %s -> %s:%s:%s)",
                        mid,
                        char_id,
                        target_key,
                        next_target.bot_qq,
                        next_target.target_type,
                        next_target.target_id,
                    )
                    current_target = next_target
                    if attempt == OUTBOUND_TARGET_REBIND_MAX_ATTEMPTS - 1:
                        logger.warning(
                            "QQ outbound message.new aborted: target changed repeatedly (msg_id=%d char=%s)",
                            mid,
                            char_id,
                        )
                else:
                    break

            if not delivered_ok:
                self._finish_outbound_delivery(mid, fut, False)
                return

            if live_cfg is not None:
                await self._maybe_follow_single_dm_focus(
                    cfg=live_cfg,
                    target=final_target,
                    room_key=room_key,
                    character_id=char_id,
                    reason="outbound_message_new",
                )
            self._finish_outbound_delivery(mid, fut, True)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "QQ outbound message.new send failed (msg_id=%d room_key=%s): %s",
                mid,
                room_key,
                exc,
            )
            self._record_error(f"outbound_text: {exc}")
            self._finish_outbound_delivery(mid, fut, False)
        finally:
            # Guarantee CancelledError (BaseException) NEVER leaves a pending Future deadlocking waiters!
            if not migrated_to_queue and not fut.done():
                self._finish_outbound_delivery(mid, fut, False)

    async def deliver_proactive(
        self,
        *,
        record_id: int,
        character_id: str,
        character_name: str,
        message_id: int | None,
        content: str,
        intent: str = "life",
        room_key: str | None = None,
    ) -> dict[str, Any]:
        """Deliver a proactive/tv_share phone message to QQ with unified message_id deduplication."""
        if self._closed:
            return {"delivered": False, "suppress_ntfy": False, "error": "qq_bridge_closed"}

        cfg = await load_qq_bridge_config(self.db, self.secrets, include_decrypted_token=False)
        if not cfg.get("enabled"):
            return {"delivered": False, "suppress_ntfy": False, "error": "qq_bridge_disabled"}

        char_id = str(character_id or "").strip()
        target_room_key = str(room_key or "").strip() or (f"phone:dm:{char_id}" if char_id else "")
        if not _is_allowed_phone_room(target_room_key):
            return {"delivered": False, "suppress_ntfy": False, "error": "non_phone_room"}

        enabled_chars = await self._load_enabled_characters()
        enabled_by_id = {c["id"]: c for c in enabled_chars}
        if not char_id or char_id not in enabled_by_id:
            logger.info(
                "QQ outbound deliver_proactive skipped: character %s is disabled (record_id=%d msg_id=%s)",
                char_id or "-",
                record_id,
                message_id,
            )
            return {"delivered": False, "suppress_ntfy": False, "error": "character_disabled"}

        shared_private_char_count = self._count_shared_private_chars(cfg, enabled_chars)
        suppress_cfg = bool(cfg.get("suppress_ntfy_on_delivered", True))

        if message_id is not None:
            mid = int(message_id)
            is_leader, fut, prior_ok = self._begin_or_await_outbound_delivery(mid)
            if not is_leader:
                if fut is not None:
                    try:
                        ok = await asyncio.wait_for(
                            asyncio.shield(fut),
                            timeout=self._inflight_wait_timeout_s,
                        )
                    except asyncio.TimeoutError:
                        logger.warning(
                            "QQ deliver_proactive timed out waiting for in-flight delivery (record_id=%d msg_id=%d)",
                            record_id,
                            mid,
                        )
                        return {
                            "delivered": False,
                            "suppress_ntfy": False,
                            "error": "inflight_delivery_timeout",
                        }
                else:
                    ok = prior_ok
                return {
                    "delivered": bool(ok),
                    "suppress_ntfy": suppress_cfg if ok else False,
                    "error": None if ok else "previous_delivery_failed",
                }
            assert fut is not None
            try:
                target = resolve_outbound_target(
                    cfg,
                    room_key=target_room_key,
                    character_id=char_id,
                    online_bot_qqs=self.hub.online_bot_qqs,
                    primary_owner_qq=self._preferred_owner_qq(cfg),
                    shared_private_char_count=shared_private_char_count,
                )
                if target is None:
                    self._finish_outbound_delivery(mid, fut, False)
                    return {
                        "delivered": False,
                        "suppress_ntfy": False,
                        "error": "no_online_bot_target",
                    }

                tv_share = await self._load_message_tv_share(mid) if intent == "tv_share" else None
                char_label = str(character_name or "").strip() or enabled_by_id[char_id]["name"]
                if not format_character_text(
                    content,
                    character_name=char_label,
                    add_prefix=False,
                    tv_share=tv_share,
                ):
                    self._finish_outbound_delivery(mid, fut, False)
                    return {"delivered": False, "suppress_ntfy": False, "error": "empty_content"}

                current_target = target
                live_cfg = cfg
                final_target = target
                block_reason: str | None = None
                sent_ok = False
                for attempt in range(OUTBOUND_TARGET_REBIND_MAX_ATTEMPTS):
                    target_key = self._normalize_target_key(
                        current_target.bot_qq,
                        current_target.target_type,
                        current_target.target_id,
                    )
                    next_target: OutboundTarget | None = None
                    async with self._get_outbound_target_lock(
                        current_target.bot_qq,
                        current_target.target_type,
                        current_target.target_id,
                    ):
                        (
                            allowed,
                            block_reason,
                            checked_cfg,
                            live_target,
                            _live_enabled_by_id,
                            resolved_rev,
                        ) = await self._resolve_live_outbound_target(
                            room_key=target_room_key,
                            character_id=char_id,
                        )
                        if not allowed or live_target is None:
                            logger.info(
                                "QQ outbound deliver_proactive aborted after lock recheck: "
                                "reason=%s record_id=%d msg_id=%d char=%s",
                                block_reason,
                                record_id,
                                mid,
                                char_id,
                            )
                            break
                        live_target_key = self._normalize_target_key(
                            live_target.bot_qq,
                            live_target.target_type,
                            live_target.target_id,
                        )
                        if live_target_key != target_key or not self._is_routing_revision_stable(resolved_rev):
                            next_target = live_target
                        else:
                            if checked_cfg is not None:
                                live_cfg = checked_cfg
                            final_target = live_target
                            formatted = format_character_text(
                                content,
                                character_name=char_label,
                                add_prefix=live_target.add_name_prefix,
                                tv_share=tv_share,
                            )
                            if not formatted:
                                block_reason = "empty_content"
                                break
                            if not self._is_routing_revision_stable(resolved_rev):
                                next_target = live_target
                            else:
                                try:
                                    qq_msg_id = await self.hub.send_message(
                                        live_target.bot_qq,
                                        live_target.target_type,
                                        live_target.target_id,
                                        build_text_segments(formatted),
                                    )
                                except BaseException:
                                    self._last_outbound_burst_by_target.pop(live_target_key, None)
                                    raise
                                self._last_outbound_burst_by_target[live_target_key] = (char_id, "")
                                if qq_msg_id:
                                    self.id_bridge.bind(
                                        live_target.bot_qq,
                                        qq_msg_id,
                                        mid,
                                        char_id=(
                                            char_id
                                            if target_room_key.startswith("phone:dm:")
                                            else None
                                        ),
                                    )
                                self._stats["outbound_messages"] += 1
                                sent_ok = True
                                break

                    if next_target is not None:
                        logger.info(
                            "QQ outbound deliver_proactive target changed while queued; rebinding lock "
                            "(record_id=%d msg_id=%d char=%s %s -> %s:%s:%s)",
                            record_id,
                            mid,
                            char_id,
                            target_key,
                            next_target.bot_qq,
                            next_target.target_type,
                            next_target.target_id,
                        )
                        current_target = next_target
                        if attempt == OUTBOUND_TARGET_REBIND_MAX_ATTEMPTS - 1:
                            block_reason = "target_rebind_exhausted"
                            logger.warning(
                                "QQ outbound deliver_proactive aborted: target changed repeatedly "
                                "(record_id=%d msg_id=%d char=%s)",
                                record_id,
                                mid,
                                char_id,
                            )
                    else:
                        break

                if not sent_ok:
                    self._finish_outbound_delivery(mid, fut, False)
                    return {
                        "delivered": False,
                        "suppress_ntfy": False,
                        "error": block_reason or "delivery_aborted",
                    }
                await self._maybe_follow_single_dm_focus(
                    cfg=live_cfg,
                    target=final_target,
                    room_key=target_room_key,
                    character_id=char_id,
                    reason="outbound_proactive",
                )
                self._finish_outbound_delivery(mid, fut, True)
                return {
                    "delivered": True,
                    "suppress_ntfy": bool(live_cfg.get("suppress_ntfy_on_delivered", True)),
                    "error": None,
                }
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "QQ deliver_proactive failed (record_id=%d msg_id=%d char=%s): %s",
                    record_id,
                    mid,
                    char_id,
                    exc,
                )
                self._record_error(f"proactive: {exc}")
                self._finish_outbound_delivery(mid, fut, False)
                return {
                    "delivered": False,
                    "suppress_ntfy": False,
                    "error": str(exc),
                }
            finally:
                if not fut.done():
                    self._finish_outbound_delivery(mid, fut, False)

        # Defensive branch if invoked without a persisted message_id
        target = resolve_outbound_target(
            cfg,
            room_key=target_room_key,
            character_id=char_id,
            online_bot_qqs=self.hub.online_bot_qqs,
            primary_owner_qq=self._preferred_owner_qq(cfg),
            shared_private_char_count=shared_private_char_count,
        )
        if target is None:
            return {"delivered": False, "suppress_ntfy": False, "error": "no_online_bot_target"}
        char_label = str(character_name or "").strip() or enabled_by_id[char_id]["name"]
        if not format_character_text(
            content,
            character_name=char_label,
            add_prefix=False,
        ):
            return {"delivered": False, "suppress_ntfy": False, "error": "empty_content"}
        current_target = target
        live_cfg = cfg
        final_target = target
        block_reason_nomid: str | None = None
        sent_ok_nomid = False
        try:
            for attempt in range(OUTBOUND_TARGET_REBIND_MAX_ATTEMPTS):
                target_key = self._normalize_target_key(
                    current_target.bot_qq,
                    current_target.target_type,
                    current_target.target_id,
                )
                next_target: OutboundTarget | None = None
                async with self._get_outbound_target_lock(
                    current_target.bot_qq,
                    current_target.target_type,
                    current_target.target_id,
                ):
                    (
                        allowed,
                        block_reason_nomid,
                        checked_cfg,
                        live_target,
                        _live_enabled_by_id,
                        resolved_rev,
                    ) = await self._resolve_live_outbound_target(
                        room_key=target_room_key,
                        character_id=char_id,
                    )
                    if not allowed or live_target is None:
                        logger.info(
                            "QQ outbound deliver_proactive(no_mid) aborted after lock recheck: "
                            "reason=%s record_id=%d char=%s",
                            block_reason_nomid,
                            record_id,
                            char_id,
                        )
                        break
                    live_target_key = self._normalize_target_key(
                        live_target.bot_qq,
                        live_target.target_type,
                        live_target.target_id,
                    )
                    if live_target_key != target_key or not self._is_routing_revision_stable(resolved_rev):
                        next_target = live_target
                    else:
                        if checked_cfg is not None:
                            live_cfg = checked_cfg
                        final_target = live_target
                        formatted = format_character_text(
                            content,
                            character_name=char_label,
                            add_prefix=live_target.add_name_prefix,
                        )
                        if not formatted:
                            block_reason_nomid = "empty_content"
                            break
                        if not self._is_routing_revision_stable(resolved_rev):
                            next_target = live_target
                        else:
                            try:
                                qq_msg_id = await self.hub.send_message(
                                    live_target.bot_qq,
                                    live_target.target_type,
                                    live_target.target_id,
                                    build_text_segments(formatted),
                                )
                            except BaseException:
                                self._last_outbound_burst_by_target.pop(live_target_key, None)
                                raise
                            self._last_outbound_burst_by_target[live_target_key] = (char_id, "")
                            if qq_msg_id and char_id and target_room_key.startswith("phone:dm:"):
                                self.id_bridge.bind_character(live_target.bot_qq, qq_msg_id, char_id)
                            self._stats["outbound_messages"] += 1
                            sent_ok_nomid = True
                            break

                if next_target is not None:
                    logger.info(
                        "QQ outbound deliver_proactive(no_mid) target changed while queued; rebinding lock "
                        "(record_id=%d char=%s %s -> %s:%s:%s)",
                        record_id,
                        char_id,
                        target_key,
                        next_target.bot_qq,
                        next_target.target_type,
                        next_target.target_id,
                    )
                    current_target = next_target
                    if attempt == OUTBOUND_TARGET_REBIND_MAX_ATTEMPTS - 1:
                        block_reason_nomid = "target_rebind_exhausted"
                        logger.warning(
                            "QQ outbound deliver_proactive(no_mid) aborted: target changed repeatedly "
                            "(record_id=%d char=%s)",
                            record_id,
                            char_id,
                        )
                else:
                    break

            if not sent_ok_nomid:
                return {
                    "delivered": False,
                    "suppress_ntfy": False,
                    "error": block_reason_nomid or "delivery_aborted",
                }
            await self._maybe_follow_single_dm_focus(
                cfg=live_cfg,
                target=final_target,
                room_key=target_room_key,
                character_id=char_id,
                reason="outbound_proactive_no_mid",
            )
            return {
                "delivered": True,
                "suppress_ntfy": bool(live_cfg.get("suppress_ntfy_on_delivered", True)),
                "error": None,
            }
        except Exception as exc:  # noqa: BLE001
            self._record_error(f"proactive: {exc}")
            return {"delivered": False, "suppress_ntfy": False, "error": str(exc)}

    async def _handle_ws_image_ready(self, payload: dict[str, Any]) -> None:
        room_key = str(payload.get("room_key") or "").strip()
        if not _is_allowed_phone_room(room_key):
            return

        cfg = await load_qq_bridge_config(self.db, self.secrets, include_decrypted_token=False)
        if not cfg.get("enabled") or not bool(cfg.get("send_images", True)):
            return

        raw_mid = payload.get("message_id")
        attachment = payload.get("attachment")
        if raw_mid is None or not isinstance(attachment, dict):
            return
        message_id = int(raw_mid)
        asset_id = str(attachment.get("asset_id") or attachment.get("id") or "").strip()
        if not asset_id:
            return

        dedupe_key = (message_id, asset_id)
        if dedupe_key in self._sent_image_keys or dedupe_key in self._inflight_image_keys:
            return
        self._inflight_image_keys.add(dedupe_key)

        try:
            # Wait for matching text bubble if still in flight so reply quote links cleanly
            await self._await_inflight_text_if_any(message_id)

            char_id = str(
                payload.get("character_id")
                or (room_key.removeprefix("phone:dm:") if room_key.startswith("phone:dm:") else "")
            ).strip()
            enabled_chars = await self._load_enabled_characters()
            enabled_ids = {c["id"] for c in enabled_chars}
            if char_id and char_id not in enabled_ids:
                logger.info(
                    "QQ outbound image_ready skipped: character %s is disabled (msg_id=%d asset_id=%s)",
                    char_id,
                    message_id,
                    asset_id,
                )
                return

            target = resolve_outbound_target(
                cfg,
                room_key=room_key,
                character_id=char_id,
                online_bot_qqs=self.hub.online_bot_qqs,
                primary_owner_qq=self._preferred_owner_qq(cfg),
                shared_private_char_count=self._count_shared_private_chars(cfg, enabled_chars),
            )
            if target is None:
                return

            file_ext = _infer_image_ext(attachment)
            img_b64 = await asyncio.to_thread(
                load_generated_image_base64,
                self.settings,
                asset_id,
                file_ext,
            )
            if not img_b64:
                return

            dm_char_id = (char_id or None) if room_key.startswith("phone:dm:") else None
            current_target = target
            live_cfg = cfg
            final_target = target
            linked_qq_id: str | None = None
            image_delivered = False
            for attempt in range(OUTBOUND_TARGET_REBIND_MAX_ATTEMPTS):
                target_key = self._normalize_target_key(
                    current_target.bot_qq,
                    current_target.target_type,
                    current_target.target_id,
                )
                next_target: OutboundTarget | None = None
                async with self._get_outbound_target_lock(
                    current_target.bot_qq,
                    current_target.target_type,
                    current_target.target_id,
                ):
                    (
                        allowed,
                        block_reason,
                        checked_cfg,
                        live_target,
                        _live_enabled_by_id,
                        resolved_rev,
                    ) = await self._resolve_live_outbound_target(
                        room_key=room_key,
                        character_id=char_id,
                        require_character_id=False,
                        require_send_images=True,
                    )
                    if not allowed or live_target is None:
                        logger.info(
                            "QQ outbound image_ready aborted after lock recheck: "
                            "reason=%s char=%s msg_id=%d asset_id=%s",
                            block_reason,
                            char_id or "-",
                            message_id,
                            asset_id,
                        )
                        break
                    live_target_key = self._normalize_target_key(
                        live_target.bot_qq,
                        live_target.target_type,
                        live_target.target_id,
                    )
                    if live_target_key != target_key or not self._is_routing_revision_stable(resolved_rev):
                        next_target = live_target
                    else:
                        if checked_cfg is not None:
                            live_cfg = checked_cfg
                        final_target = live_target
                        linked_qq_id = self.id_bridge.get_qq_id(message_id, bot_qq=live_target.bot_qq)
                        segments = build_image_segments(img_b64, reply_qq_msg_id=linked_qq_id)
                        if not self._is_routing_revision_stable(resolved_rev):
                            next_target = live_target
                        else:
                            try:
                                qq_msg_id = await self.hub.send_message(
                                    live_target.bot_qq,
                                    live_target.target_type,
                                    live_target.target_id,
                                    segments,
                                )
                            except BaseException:
                                self._last_outbound_burst_by_target.pop(live_target_key, None)
                                raise
                            self._last_outbound_burst_by_target.pop(live_target_key, None)
                            self._mark_media_sent(self._sent_image_keys, dedupe_key)
                            self._stats["outbound_images"] += 1
                            image_delivered = True
                            if qq_msg_id:
                                if linked_qq_id is None:
                                    self.id_bridge.bind(
                                        live_target.bot_qq,
                                        qq_msg_id,
                                        message_id,
                                        char_id=dm_char_id,
                                    )
                                elif dm_char_id:
                                    self.id_bridge.bind_character(live_target.bot_qq, qq_msg_id, dm_char_id)
                            break

                if next_target is not None:
                    logger.info(
                        "QQ outbound image_ready target changed while queued; rebinding lock "
                        "(msg_id=%d asset_id=%s %s -> %s:%s:%s)",
                        message_id,
                        asset_id,
                        target_key,
                        next_target.bot_qq,
                        next_target.target_type,
                        next_target.target_id,
                    )
                    current_target = next_target
                    if attempt == OUTBOUND_TARGET_REBIND_MAX_ATTEMPTS - 1:
                        logger.warning(
                            "QQ outbound image_ready aborted: target changed repeatedly (msg_id=%d asset_id=%s)",
                            message_id,
                            asset_id,
                        )
                else:
                    break

            if not image_delivered:
                return
            if linked_qq_id is None and char_id:
                await self._maybe_follow_single_dm_focus(
                    cfg=live_cfg,
                    target=final_target,
                    room_key=room_key,
                    character_id=char_id,
                    reason="outbound_image_only",
                )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "QQ outbound image_ready send failed (msg_id=%d asset_id=%s): %s",
                message_id,
                asset_id,
                exc,
            )
            self._record_error(f"outbound_image: {exc}")
        finally:
            self._inflight_image_keys.discard(dedupe_key)

    async def _handle_ws_audio_ready(self, payload: dict[str, Any]) -> None:
        room_key = str(payload.get("room_key") or "").strip()
        if not _is_allowed_phone_room(room_key):
            return

        raw_mid = payload.get("message_id")
        if raw_mid is None:
            return
        message_id = int(raw_mid)

        # Wait for in-flight message.new FIRST so pending_voice_only is registered before we pop it
        await self._await_inflight_text_if_any(message_id)

        cfg = await load_qq_bridge_config(self.db, self.secrets, include_decrypted_token=False)
        if not cfg.get("enabled"):
            self._pop_pending_voice_only(message_id)
            return

        if not bool(cfg.get("send_voice", True)):
            pending = self._pop_pending_voice_only(message_id)
            if pending is not None:
                await self._send_voice_only_fallback_text(pending, reason="send_voice_disabled")
            return

        audio_asset_id = str(
            payload.get("audio_asset_id") or payload.get("asset_id") or ""
        ).strip()
        if not audio_asset_id:
            pending = self._pop_pending_voice_only(message_id)
            if pending is not None:
                await self._send_voice_only_fallback_text(pending, reason="empty_audio_asset_id")
            return

        # Coordinate with any in-flight voice_only text fallback:
        # - _send_voice_only_fallback_text has bounded I/O timeouts and always resolves its Future in `finally`
        #   (including on failure, cancellation, or aclose()), so awaiting it cannot deadlock.
        # - If fallback delivers (True), skip audio to avoid double-send.
        # - If fallback fails (False), even after a slow attempt, this same audio_ready takes over (zero loss).
        while True:
            if message_id in self._voice_fallback_sent:
                logger.info(
                    "QQ outbound audio_ready skipped: voice_only already fell back to text "
                    "(msg_id=%d audio_asset_id=%s)",
                    message_id,
                    audio_asset_id,
                )
                return
            inflight_fb = self._voice_fallback_inflight.get(message_id)
            if inflight_fb is None:
                break
            fallback_delivered = bool(await asyncio.shield(inflight_fb))
            if fallback_delivered or message_id in self._voice_fallback_sent:
                logger.info(
                    "QQ outbound audio_ready skipped: in-flight voice_only fallback delivered "
                    "(msg_id=%d audio_asset_id=%s)",
                    message_id,
                    audio_asset_id,
                )
                return
            logger.info(
                "QQ outbound audio_ready taking over after failed voice_only text fallback "
                "(msg_id=%d audio_asset_id=%s)",
                message_id,
                audio_asset_id,
            )

        dedupe_key = (message_id, audio_asset_id)
        if dedupe_key in self._sent_audio_keys or dedupe_key in self._inflight_audio_keys:
            return
        self._inflight_audio_keys.add(dedupe_key)

        # Claim pending voice-only atomically BEFORE awaiting I/O so timeout timer cannot race us
        pending_voice = self._pop_pending_voice_only(message_id)
        voice_delivered = False
        try:
            char_id = str(
                payload.get("character_id")
                or (pending_voice.character_id if pending_voice is not None else "")
                or (room_key.removeprefix("phone:dm:") if room_key.startswith("phone:dm:") else "")
            ).strip()
            enabled_chars = await self._load_enabled_characters()
            enabled_ids = {c["id"] for c in enabled_chars}
            if char_id and char_id not in enabled_ids:
                logger.info(
                    "QQ outbound audio_ready skipped: character %s is disabled (msg_id=%d audio_asset_id=%s)",
                    char_id,
                    message_id,
                    audio_asset_id,
                )
                return

            target = resolve_outbound_target(
                cfg,
                room_key=room_key,
                character_id=char_id,
                online_bot_qqs=self.hub.online_bot_qqs,
                primary_owner_qq=self._preferred_owner_qq(cfg),
                shared_private_char_count=self._count_shared_private_chars(cfg, enabled_chars),
            )
            if target is None:
                return

            audio_b64 = await load_tts_audio_base64(self.tts_service, audio_asset_id)
            if not audio_b64:
                self._record_error(f"outbound_voice: failed loading audio asset {audio_asset_id}")
                if pending_voice is not None:
                    await self._send_voice_only_fallback_text(
                        pending_voice,
                        reason="audio_asset_unavailable",
                    )
                return

            segments = build_record_segments(audio_b64)
            dm_char_id = (char_id or None) if room_key.startswith("phone:dm:") else None
            current_target = target
            live_cfg = cfg
            final_target = target
            audio_block_reason: str | None = None
            for attempt in range(OUTBOUND_TARGET_REBIND_MAX_ATTEMPTS):
                target_key = self._normalize_target_key(
                    current_target.bot_qq,
                    current_target.target_type,
                    current_target.target_id,
                )
                next_target: OutboundTarget | None = None
                async with self._get_outbound_target_lock(
                    current_target.bot_qq,
                    current_target.target_type,
                    current_target.target_id,
                ):
                    (
                        allowed,
                        audio_block_reason,
                        checked_cfg,
                        live_target,
                        _live_enabled_by_id,
                        resolved_rev,
                    ) = await self._resolve_live_outbound_target(
                        room_key=room_key,
                        character_id=char_id,
                        require_character_id=False,
                        require_send_voice=True,
                    )
                    if not allowed or live_target is None:
                        logger.info(
                            "QQ outbound audio_ready aborted after lock recheck: "
                            "reason=%s char=%s msg_id=%d audio_asset_id=%s",
                            audio_block_reason,
                            char_id or "-",
                            message_id,
                            audio_asset_id,
                        )
                        break
                    live_target_key = self._normalize_target_key(
                        live_target.bot_qq,
                        live_target.target_type,
                        live_target.target_id,
                    )
                    if live_target_key != target_key or not self._is_routing_revision_stable(resolved_rev):
                        next_target = live_target
                    else:
                        if checked_cfg is not None:
                            live_cfg = checked_cfg
                        final_target = live_target
                        if not self._is_routing_revision_stable(resolved_rev):
                            next_target = live_target
                        else:
                            try:
                                qq_msg_id = await self.hub.send_message(
                                    live_target.bot_qq,
                                    live_target.target_type,
                                    live_target.target_id,
                                    segments,
                                )
                            except BaseException:
                                self._last_outbound_burst_by_target.pop(live_target_key, None)
                                raise
                            voice_delivered = True
                            self._last_outbound_burst_by_target.pop(live_target_key, None)
                            self._mark_media_sent(self._sent_audio_keys, dedupe_key)
                            self._stats["outbound_voices"] += 1
                            if qq_msg_id:
                                if self.id_bridge.get_qq_id(message_id, bot_qq=live_target.bot_qq) is None:
                                    self.id_bridge.bind(
                                        live_target.bot_qq,
                                        qq_msg_id,
                                        message_id,
                                        char_id=dm_char_id,
                                    )
                                elif dm_char_id:
                                    self.id_bridge.bind_character(live_target.bot_qq, qq_msg_id, dm_char_id)
                            break

                if next_target is not None:
                    logger.info(
                        "QQ outbound audio_ready target changed while queued; rebinding lock "
                        "(msg_id=%d audio_asset_id=%s %s -> %s:%s:%s)",
                        message_id,
                        audio_asset_id,
                        target_key,
                        next_target.bot_qq,
                        next_target.target_type,
                        next_target.target_id,
                    )
                    current_target = next_target
                    if attempt == OUTBOUND_TARGET_REBIND_MAX_ATTEMPTS - 1:
                        audio_block_reason = "target_rebind_exhausted"
                        logger.warning(
                            "QQ outbound audio_ready aborted: target changed repeatedly "
                            "(msg_id=%d audio_asset_id=%s)",
                            message_id,
                            audio_asset_id,
                        )
                else:
                    break

            if not voice_delivered:
                if audio_block_reason == "send_voice_disabled" and pending_voice is not None:
                    await self._send_voice_only_fallback_text(
                        pending_voice,
                        reason="send_voice_disabled",
                    )
                return
            if pending_voice is not None:
                await self._maybe_follow_single_dm_focus(
                    cfg=live_cfg,
                    target=final_target,
                    room_key=room_key,
                    character_id=char_id,
                    reason="outbound_voice_only",
                )
        except asyncio.CancelledError:
            # Protect voice_only messages against silent loss if audio task is cancelled before shutdown
            if pending_voice is not None and not voice_delivered and not self._closed:
                logger.warning(
                    "QQ outbound audio_ready cancelled mid-flight; scheduling voice_only text fallback (msg_id=%d)",
                    message_id,
                )
                self._spawn_task(
                    self._send_voice_only_fallback_text(
                        pending_voice,
                        reason="audio_task_cancelled",
                    ),
                    name=f"qq-voice-cancel-fallback-{message_id}",
                )
            raise
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "QQ outbound audio_ready send failed (msg_id=%d audio_asset_id=%s): %s",
                message_id,
                audio_asset_id,
                exc,
            )
            self._record_error(f"outbound_voice: {exc}")
            if pending_voice is not None:
                await self._send_voice_only_fallback_text(
                    pending_voice,
                    reason="qq_record_send_failed",
                )
        finally:
            self._inflight_audio_keys.discard(dedupe_key)

    async def _handle_ws_audio_failed(self, payload: dict[str, Any]) -> None:
        room_key = str(payload.get("room_key") or "").strip()
        if not _is_allowed_phone_room(room_key):
            return
        raw_mid = payload.get("message_id")
        if raw_mid is None:
            return
        message_id = int(raw_mid)
        await self._await_inflight_text_if_any(message_id)
        pending = self._pop_pending_voice_only(message_id)
        if pending is None:
            return
        err = str(payload.get("error") or "tts_failed").strip()
        await self._send_voice_only_fallback_text(pending, reason=f"audio_failed:{err}")
