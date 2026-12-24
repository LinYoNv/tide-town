"""In-process WebSocket event hub for live town/schedule/chat/push updates."""

from __future__ import annotations

import asyncio
import inspect
import logging
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Iterable

from app.db.database import utc_now_iso

logger = logging.getLogger(__name__)

VALID_CLIENT_TYPES = frozenset({"web", "android_apk"})

AckListener = Callable[..., Awaitable[None] | None]
EventListener = Callable[..., Awaitable[None] | None]


@dataclass(slots=True)
class WSClient:
    """Represents a single authenticated WebSocket client session."""

    websocket: Any
    client_type: str
    connected_at: str
    last_seen_at: str
    session_id: str | None = None


class WSHub:
    """Manages active WebSocket clients, resilient JSON broadcast, and ACK hooks."""

    def __init__(
        self,
        *,
        send_timeout_s: float = 5.0,
        max_ack_history: int = 500,
    ) -> None:
        self._clients: dict[Any, WSClient] = {}
        self._ack_listeners: list[AckListener] = []
        self._event_listeners: list[EventListener] = []
        self._recent_acks: OrderedDict[str, str] = OrderedDict()
        self._send_timeout_s = max(0.5, float(send_timeout_s))
        self._max_ack_history = max(10, int(max_ack_history))

    def register(
        self,
        websocket: Any,
        client_type: str = "web",
        session_id: str | None = None,
    ) -> WSClient:
        """Register an accepted WebSocket connection and return its WSClient entry."""
        normalized_type = client_type if client_type in VALID_CLIENT_TYPES else "web"
        if client_type not in VALID_CLIENT_TYPES:
            logger.warning(
                "Unknown WS client_type=%r; normalizing to 'web'",
                client_type,
            )
        normalized_session_id = (
            session_id.strip() if isinstance(session_id, str) and session_id.strip() else None
        )
        now = utc_now_iso()
        client = WSClient(
            websocket=websocket,
            client_type=normalized_type,
            connected_at=now,
            last_seen_at=now,
            session_id=normalized_session_id,
        )
        self._clients[websocket] = client
        logger.info(
            "WS client registered: client_type=%s session_id=%s active=%d",
            normalized_type,
            normalized_session_id or "-",
            len(self._clients),
        )
        return client

    async def disconnect_sessions(
        self,
        *,
        session_ids: set[str] | None = None,
        keep_session_id: str | None = None,
        close_code: int = 4401,
        reason: str = "session_revoked",
    ) -> int:
        """Close and unregister active WebSocket connections matching the session filter.

        - ``session_ids`` only: disconnects clients whose ``session_id`` is in ``session_ids``.
        - ``keep_session_id`` only: disconnects all clients whose ``session_id != keep_session_id``
          (including connections without a bound ``session_id``).
        - Both set: disconnects clients in ``session_ids`` except ``keep_session_id``.
        - Neither set: no-op returning 0.
        """
        normalized_keep = (
            keep_session_id.strip()
            if isinstance(keep_session_id, str) and keep_session_id.strip()
            else None
        )
        target_ids: set[str] | None = None
        if session_ids is not None:
            target_ids = {s.strip() for s in session_ids if isinstance(s, str) and s.strip()}
            if not target_ids:
                return 0

        if target_ids is None and normalized_keep is None:
            logger.debug("disconnect_sessions called without session_ids or keep_session_id; skipping")
            return 0

        targets: list[WSClient] = []
        for client in list(self._clients.values()):
            if normalized_keep is not None and client.session_id == normalized_keep:
                continue
            if target_ids is not None and client.session_id not in target_ids:
                continue
            targets.append(client)

        if not targets:
            return 0

        # Unregister first so revoked sessions cannot receive further broadcasts while closing.
        for client in targets:
            self.unregister(client)

        async def _close_client(client: WSClient) -> None:
            close_fn = getattr(client.websocket, "close", None)
            if not callable(close_fn):
                return
            try:
                result = close_fn(code=close_code, reason=reason)
                if inspect.isawaitable(result):
                    await asyncio.wait_for(result, timeout=self._send_timeout_s)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "WS force-close failed for revoked session (type=%s session_id=%s err=%r)",
                    client.client_type,
                    client.session_id or "-",
                    exc,
                )

        await asyncio.gather(*(_close_client(c) for c in targets))
        logger.info(
            "Disconnected %d WS client(s) (code=%d reason=%s keep_session_id=%s)",
            len(targets),
            close_code,
            reason,
            normalized_keep or "-",
        )
        return len(targets)

    def unregister(self, client_or_ws: WSClient | Any) -> None:
        """Remove a WebSocket client idempotently."""
        ws_key = client_or_ws.websocket if isinstance(client_or_ws, WSClient) else client_or_ws
        removed = self._clients.pop(ws_key, None)
        if removed is not None:
            logger.info(
                "WS client unregistered: client_type=%s active=%d",
                removed.client_type,
                len(self._clients),
            )

    def touch(self, client_or_ws: WSClient | Any) -> None:
        """Update last_seen_at for an active client upon receiving heartbeat/data."""
        ws_key = client_or_ws.websocket if isinstance(client_or_ws, WSClient) else client_or_ws
        client = self._clients.get(ws_key)
        if client is not None:
            client.last_seen_at = utc_now_iso()

    def active_count(self, client_type: str | None = None) -> int:
        """Return number of currently connected clients, optionally filtered by type."""
        if client_type is None:
            return len(self._clients)
        return sum(1 for c in self._clients.values() if c.client_type == client_type)

    def list_clients(self, client_type: str | None = None) -> list[WSClient]:
        """Return a snapshot list of connected clients."""
        clients = list(self._clients.values())
        if client_type is None:
            return clients
        return [c for c in clients if c.client_type == client_type]

    async def broadcast(
        self,
        event_type: str,
        payload: dict[str, Any] | None = None,
        *,
        client_types: Iterable[str] | None = None,
    ) -> int:
        """Broadcast an event frame to matching clients, isolating & pruning broken sockets.

        Frame shape preserves both ``evt.payload`` and top-level payload keys:
        ``{"type": event_type, "payload": payload, "ts": utc_now_iso(), **payload}``
        while guaranteeing ``type``, ``payload``, and ``ts`` cannot be clobbered.
        """
        safe_payload = dict(payload or {})
        ts = utc_now_iso()
        frame: dict[str, Any] = {
            "type": event_type,
            "payload": safe_payload,
            "ts": ts,
        }
        for key, value in safe_payload.items():
            if key not in ("type", "payload", "ts"):
                frame[key] = value

        allowed_types = frozenset(client_types) if client_types is not None else None
        targets = [
            c
            for c in list(self._clients.values())
            if allowed_types is None or c.client_type in allowed_types
        ]

        delivered_count = 0
        if targets:
            async def _deliver(client: WSClient) -> bool:
                try:
                    await asyncio.wait_for(
                        client.websocket.send_json(frame),
                        timeout=self._send_timeout_s,
                    )
                    return True
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "WS broadcast failed; pruning dead client (type=%s event=%s err=%r)",
                        client.client_type,
                        event_type,
                        exc,
                    )
                    self.unregister(client)
                    return False

            results = await asyncio.gather(*(_deliver(c) for c in targets))
            delivered_count = sum(1 for ok in results if ok)

        if self._event_listeners:
            await self._notify_event_listeners(event_type, safe_payload, allowed_types)

        return delivered_count

    def add_event_listener(self, listener: EventListener) -> None:
        """Register an internal broadcast event listener hook (fires even with 0 WS clients)."""
        if listener not in self._event_listeners:
            self._event_listeners.append(listener)

    def remove_event_listener(self, listener: EventListener) -> None:
        """Remove a previously registered internal broadcast event listener hook."""
        try:
            self._event_listeners.remove(listener)
        except ValueError:
            pass

    async def _notify_event_listeners(
        self,
        event_type: str,
        safe_payload: dict[str, Any],
        allowed_types: frozenset[str] | None,
    ) -> None:
        for listener in list(self._event_listeners):
            try:
                result = _invoke_event_listener(
                    listener,
                    event_type,
                    dict(safe_payload),
                    allowed_types,
                )
                if inspect.isawaitable(result):
                    await result
            except Exception:  # noqa: BLE001
                logger.exception(
                    "WS event listener raised an exception for event_type=%r",
                    event_type,
                )

    def add_ack_listener(self, listener: AckListener) -> None:
        """Register an ACK callback hook (for M4/M5 push delivery confirmation)."""
        if listener not in self._ack_listeners:
            self._ack_listeners.append(listener)

    def remove_ack_listener(self, listener: AckListener) -> None:
        """Remove a previously registered ACK callback hook."""
        try:
            self._ack_listeners.remove(listener)
        except ValueError:
            pass

    async def record_ack(
        self,
        msg_id: Any,
        *,
        client: WSClient | None = None,
    ) -> None:
        """Record a client ACK for msg_id and notify all registered hooks safely."""
        if msg_id is None or (isinstance(msg_id, str) and not msg_id.strip()):
            logger.debug("Ignored empty WS ack msg_id=%r", msg_id)
            return

        now = utc_now_iso()
        key = str(msg_id)
        self._recent_acks[key] = now
        self._recent_acks.move_to_end(key)
        while len(self._recent_acks) > self._max_ack_history:
            self._recent_acks.popitem(last=False)

        if client is not None:
            self.touch(client)

        for listener in list(self._ack_listeners):
            try:
                result = _invoke_ack_listener(listener, msg_id, client)
                if inspect.isawaitable(result):
                    await result
            except Exception:  # noqa: BLE001
                logger.exception(
                    "WS ACK listener raised an exception for msg_id=%r",
                    msg_id,
                )

    def get_ack_timestamp(self, msg_id: Any) -> str | None:
        """Return ISO-8601 UTC timestamp when msg_id was last acknowledged, if any."""
        return self._recent_acks.get(str(msg_id))


def _invoke_ack_listener(
    listener: AckListener,
    msg_id: Any,
    client: WSClient | None,
) -> Any:
    """Support both 1-arg ``(msg_id)`` and 2-arg ``(msg_id, client)`` ACK callbacks."""
    try:
        sig = inspect.signature(listener)
        params = [
            p
            for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        has_varargs = any(
            p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values()
        )
        if has_varargs or len(params) >= 2:
            return listener(msg_id, client)
        return listener(msg_id)
    except (TypeError, ValueError):
        return listener(msg_id)


def _invoke_event_listener(
    listener: EventListener,
    event_type: str,
    payload: dict[str, Any],
    client_types: frozenset[str] | None,
) -> Any:
    """Support both 2-arg ``(event_type, payload)`` and 3-arg ``(event_type, payload, client_types)`` hooks."""
    try:
        sig = inspect.signature(listener)
        params = [
            p
            for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        has_varargs = any(
            p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values()
        )
        if has_varargs or len(params) >= 3:
            return listener(event_type, payload, client_types)
        return listener(event_type, payload)
    except (TypeError, ValueError):
        return listener(event_type, payload)
