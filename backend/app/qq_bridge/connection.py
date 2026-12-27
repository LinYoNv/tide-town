"""Reverse WebSocket connection hub and bidirectional message-ID bridge for OneBot v11."""

from __future__ import annotations

import asyncio
import inspect
import logging
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Literal

from app.config import AppError
from app.db.database import utc_now_iso

logger = logging.getLogger(__name__)

ERR_QQ_BOT_OFFLINE = "ERR_QQ_BOT_OFFLINE"
ERR_QQ_API_TIMEOUT = "ERR_QQ_API_TIMEOUT"
ERR_QQ_API_FAILED = "ERR_QQ_API_FAILED"
ERR_INVALID_QQ_TARGET = "ERR_INVALID_QQ_TARGET"


@dataclass(slots=True)
class BotSession:
    """Represents a single connected OneBot v11 reverse WebSocket bot session."""

    bot_qq: str
    websocket: Any
    connected_at: str
    last_heartbeat_at: str
    remote_addr: str = ""
    nickname: str = ""

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "bot_qq": self.bot_qq,
            "nickname": self.nickname,
            "connected_at": self.connected_at,
            "last_heartbeat_at": self.last_heartbeat_at,
            "remote_addr": self.remote_addr,
        }


class MessageIdBridge:
    """Bounded LRU bidirectional mapping between (bot_qq, qq_msg_id) and timeline_msg_id."""

    def __init__(self, max_entries: int = 2000) -> None:
        self._max_entries = max(1, int(max_entries))
        self._qq_to_timeline: OrderedDict[tuple[str, str], int] = OrderedDict()
        self._timeline_to_qq: OrderedDict[tuple[int, str], str] = OrderedDict()
        self._timeline_latest: OrderedDict[int, tuple[str, str]] = OrderedDict()
        self._qq_to_char: OrderedDict[tuple[str, str], str] = OrderedDict()

    def __len__(self) -> int:
        return len(self._qq_to_timeline)

    def clear(self) -> None:
        self._qq_to_timeline.clear()
        self._timeline_to_qq.clear()
        self._timeline_latest.clear()
        self._qq_to_char.clear()

    def bind_character(self, bot_qq: str, qq_msg_id: str | int, char_id: str) -> None:
        """Record a bounded LRU mapping from (bot_qq, qq_msg_id) to character_id."""
        bqq = str(bot_qq or "").strip()
        qmid = str(qq_msg_id if qq_msg_id is not None else "").strip()
        cid = str(char_id or "").strip()
        if not bqq or not qmid or not cid:
            logger.debug(
                "Ignored empty MessageIdBridge.bind_character(bot_qq=%r, qq_msg_id=%r, char_id=%r)",
                bot_qq,
                qq_msg_id,
                char_id,
            )
            return
        qq_key = (bqq, qmid)
        self._qq_to_char[qq_key] = cid
        self._qq_to_char.move_to_end(qq_key)
        while len(self._qq_to_char) > self._max_entries:
            self._qq_to_char.popitem(last=False)

    def get_character_id(
        self,
        bot_qq: str,
        qq_msg_id: str | int,
        *,
        fallback_any_bot: bool = False,
    ) -> str | None:
        """Look up the character_id recorded for (bot_qq, qq_msg_id)."""
        bqq = str(bot_qq or "").strip()
        qmid = str(qq_msg_id if qq_msg_id is not None else "").strip()
        if not qmid:
            return None
        if bqq:
            key = (bqq, qmid)
            val = self._qq_to_char.get(key)
            if val is not None:
                self._qq_to_char.move_to_end(key)
                return val
        if not fallback_any_bot:
            return None
        for (entry_bqq, entry_qmid), cid in reversed(self._qq_to_char.items()):
            if entry_qmid == qmid:
                self._qq_to_char.move_to_end((entry_bqq, entry_qmid))
                return cid
        return None

    def bind(
        self,
        bot_qq: str,
        qq_msg_id: str | int,
        timeline_msg_id: int,
        *,
        char_id: str | None = None,
    ) -> None:
        bqq = str(bot_qq or "").strip()
        qmid = str(qq_msg_id if qq_msg_id is not None else "").strip()
        if not bqq or not qmid:
            logger.debug("Ignored empty MessageIdBridge.bind(bot_qq=%r, qq_msg_id=%r)", bot_qq, qq_msg_id)
            return
        tmid = int(timeline_msg_id)
        if char_id:
            self.bind_character(bqq, qmid, char_id)

        qq_key = (bqq, qmid)
        prev_tmid = self._qq_to_timeline.get(qq_key)
        if prev_tmid is not None and prev_tmid != tmid:
            if self._timeline_to_qq.get((prev_tmid, bqq)) == qmid:
                del self._timeline_to_qq[(prev_tmid, bqq)]
            if self._timeline_latest.get(prev_tmid) == (bqq, qmid):
                del self._timeline_latest[prev_tmid]

        self._qq_to_timeline[qq_key] = tmid
        self._qq_to_timeline.move_to_end(qq_key)

        rev_key = (tmid, bqq)
        self._timeline_to_qq[rev_key] = qmid
        self._timeline_to_qq.move_to_end(rev_key)

        self._timeline_latest[tmid] = (bqq, qmid)
        self._timeline_latest.move_to_end(tmid)

        while len(self._qq_to_timeline) > self._max_entries:
            (ev_bqq, ev_qmid), ev_tmid = self._qq_to_timeline.popitem(last=False)
            if self._timeline_to_qq.get((ev_tmid, ev_bqq)) == ev_qmid:
                del self._timeline_to_qq[(ev_tmid, ev_bqq)]
            if self._timeline_latest.get(ev_tmid) == (ev_bqq, ev_qmid):
                del self._timeline_latest[ev_tmid]

        while len(self._timeline_to_qq) > self._max_entries:
            self._timeline_to_qq.popitem(last=False)
        while len(self._timeline_latest) > self._max_entries:
            self._timeline_latest.popitem(last=False)

    def get_timeline_id(
        self,
        bot_qq: str,
        qq_msg_id: str | int,
        *,
        fallback_any_bot: bool = False,
    ) -> int | None:
        bqq = str(bot_qq or "").strip()
        qmid = str(qq_msg_id if qq_msg_id is not None else "").strip()
        if not qmid:
            return None
        if bqq:
            key = (bqq, qmid)
            val = self._qq_to_timeline.get(key)
            if val is not None:
                self._qq_to_timeline.move_to_end(key)
                return val
        if not fallback_any_bot:
            return None
        for (entry_bqq, entry_qmid), tmid in reversed(self._qq_to_timeline.items()):
            if entry_qmid == qmid:
                self._qq_to_timeline.move_to_end((entry_bqq, entry_qmid))
                return tmid
        return None

    def get_qq_id(self, timeline_msg_id: int, bot_qq: str | None = None) -> str | None:
        tmid = int(timeline_msg_id)
        if bot_qq is not None:
            bqq = str(bot_qq or "").strip()
            if not bqq:
                return None
            rev_key = (tmid, bqq)
            qmid = self._timeline_to_qq.get(rev_key)
            if qmid is not None:
                self._timeline_to_qq.move_to_end(rev_key)
            return qmid
        entry = self._timeline_latest.get(tmid)
        if entry is None:
            return None
        self._timeline_latest.move_to_end(tmid)
        return entry[1]


class OneBotConnectionHub:
    """Manages reverse-WS OneBot v11 sessions, echo request/response calls, and per-target send ordering."""

    def __init__(self, *, close_timeout_s: float = 3.0) -> None:
        self._sessions: dict[str, BotSession] = {}
        self._active_websockets: set[Any] = set()
        self._pending_calls: dict[str, tuple[str, asyncio.Future[dict[str, Any]]]] = {}
        self._target_locks: dict[tuple[str, str, str], asyncio.Lock] = {}
        self._close_timeout_s = max(0.2, float(close_timeout_s))

    def track_websocket(self, websocket: Any) -> None:
        """Track an accepted OneBot WebSocket before or after self_id registration."""
        if websocket is not None:
            self._active_websockets.add(websocket)

    def untrack_websocket(self, websocket: Any) -> None:
        """Stop tracking a WebSocket idempotently."""
        self._active_websockets.discard(websocket)

    @property
    def online_bot_qqs(self) -> list[str]:
        return list(self._sessions.keys())

    def list_online_bots(self) -> list[dict[str, Any]]:
        return [session.to_public_dict() for session in self._sessions.values()]

    def get_session(self, bot_qq: str) -> BotSession | None:
        return self._sessions.get(str(bot_qq or "").strip())

    def _fail_pending_for_bot(self, bot_qq: str, message: str) -> None:
        to_fail: list[tuple[str, asyncio.Future[dict[str, Any]]]] = []
        for echo, (pending_bot, fut) in list(self._pending_calls.items()):
            if pending_bot == bot_qq:
                self._pending_calls.pop(echo, None)
                to_fail.append((echo, fut))
        for _echo, fut in to_fail:
            if not fut.done():
                fut.set_exception(
                    AppError(
                        ERR_QQ_BOT_OFFLINE,
                        message,
                        status_code=503,
                        detail={"bot_qq": bot_qq},
                    )
                )

    def _prune_unlocked_target_locks(self, bot_qq: str) -> None:
        for key in list(self._target_locks.keys()):
            if key[0] == bot_qq and not self._target_locks[key].locked():
                self._target_locks.pop(key, None)

    def _get_target_lock(self, bot_qq: str, target_type: str, target_id: str) -> asyncio.Lock:
        key = (bot_qq, target_type, target_id)
        lock = self._target_locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self._target_locks[key] = lock
        return lock

    async def _safe_close_ws(self, websocket: Any, *, code: int, reason: str, bot_qq: str) -> None:
        close_fn = getattr(websocket, "close", None)
        if not callable(close_fn):
            return
        try:
            result = close_fn(code=code, reason=reason)
            if inspect.isawaitable(result):
                await asyncio.wait_for(result, timeout=self._close_timeout_s)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "OneBot WS close failed (bot_qq=%s code=%d reason=%s err=%r)",
                bot_qq,
                code,
                reason,
                exc,
            )

    async def register(
        self,
        bot_qq: str,
        websocket: Any,
        *,
        remote_addr: str = "",
        nickname: str = "",
    ) -> BotSession:
        """Register a connected OneBot v11 bot, replacing and gracefully closing any prior session."""
        bqq = str(bot_qq or "").strip()
        if not bqq:
            raise ValueError("bot_qq must not be empty")

        now = utc_now_iso()
        new_session = BotSession(
            bot_qq=bqq,
            websocket=websocket,
            connected_at=now,
            last_heartbeat_at=now,
            remote_addr=str(remote_addr or "").strip(),
            nickname=str(nickname or "").strip(),
        )

        old_session = self._sessions.get(bqq)
        self._sessions[bqq] = new_session
        self.track_websocket(websocket)

        if old_session is not None and old_session.websocket is not websocket:
            logger.info("Replacing existing OneBot session for bot_qq=%s", bqq)
            self.untrack_websocket(old_session.websocket)
            self._fail_pending_for_bot(bqq, f"QQ 机器人 {bqq} 已被新连接替换")
            await self._safe_close_ws(
                old_session.websocket,
                code=4001,
                reason="replaced_by_new_connection",
                bot_qq=bqq,
            )

        logger.info(
            "OneBot session registered: bot_qq=%s remote=%s online=%d",
            bqq,
            new_session.remote_addr or "-",
            len(self._sessions),
        )
        return new_session

    async def unregister(self, bot_qq: str, websocket: Any | None = None) -> bool:
        """Unregister a bot session idempotently, protecting newer sessions if websocket differs."""
        bqq = str(bot_qq or "").strip()
        current = self._sessions.get(bqq)
        if current is None:
            if websocket is not None:
                self.untrack_websocket(websocket)
            return False
        if websocket is not None and current.websocket is not websocket:
            self.untrack_websocket(websocket)
            logger.debug(
                "Skipped unregister for stale websocket on bot_qq=%s (newer session active)",
                bqq,
            )
            return False

        self._sessions.pop(bqq, None)
        self.untrack_websocket(current.websocket)
        if websocket is not None:
            self.untrack_websocket(websocket)
        self._fail_pending_for_bot(bqq, f"QQ 机器人 {bqq} 已断开连接")
        self._prune_unlocked_target_locks(bqq)
        logger.info("OneBot session unregistered: bot_qq=%s online=%d", bqq, len(self._sessions))
        return True

    def touch_heartbeat(self, bot_qq: str, *, websocket: Any | None = None) -> None:
        bqq = str(bot_qq or "").strip()
        session = self._sessions.get(bqq)
        if session is None:
            return
        if websocket is not None and session.websocket is not websocket:
            return
        session.last_heartbeat_at = utc_now_iso()

    def update_nickname(self, bot_qq: str, nickname: str) -> None:
        bqq = str(bot_qq or "").strip()
        session = self._sessions.get(bqq)
        if session is not None and nickname:
            session.nickname = str(nickname).strip()

    def handle_api_response(
        self,
        payload: dict[str, Any],
        *,
        bot_qq: str | None = None,
    ) -> bool:
        """Resolve a pending call_api Future when an OneBot response with matching echo arrives."""
        if not isinstance(payload, dict):
            return False
        echo = payload.get("echo")
        if echo is None:
            return False
        echo_key = str(echo)
        pending = self._pending_calls.get(echo_key)
        if pending is None:
            logger.debug("Ignored unmatched OneBot API response echo=%s", echo_key)
            return False

        expected_bot_qq, fut = pending
        if bot_qq is not None and str(bot_qq).strip() != expected_bot_qq:
            logger.warning(
                "Ignored cross-bot OneBot API response echo=%s from bot_qq=%s (expected=%s)",
                echo_key,
                bot_qq,
                expected_bot_qq,
            )
            return False

        self._pending_calls.pop(echo_key, None)
        if not fut.done():
            fut.set_result(dict(payload))
        return True

    async def call_api(
        self,
        bot_qq: str,
        action: str,
        params: dict[str, Any] | None = None,
        timeout: float = 15.0,
    ) -> dict[str, Any]:
        """Send an OneBot v11 action over reverse WS and await its correlated echo response."""
        bqq = str(bot_qq or "").strip()
        session = self._sessions.get(bqq)
        if session is None:
            raise AppError(
                ERR_QQ_BOT_OFFLINE,
                f"QQ 机器人 {bqq} 未在线",
                status_code=503,
                detail={"bot_qq": bqq, "action": action},
            )

        effective_timeout = max(0.05, float(timeout))
        echo = f"qqb_{uuid.uuid4().hex}"
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        self._pending_calls[echo] = (bqq, fut)

        frame: dict[str, Any] = {
            "action": action,
            "params": dict(params or {}),
            "echo": echo,
        }

        try:
            try:
                await asyncio.wait_for(
                    session.websocket.send_json(frame),
                    timeout=effective_timeout,
                )
            except asyncio.TimeoutError as exc:
                raise AppError(
                    ERR_QQ_API_TIMEOUT,
                    f"向 QQ 机器人 {bqq} 发送 {action} 超时（{effective_timeout:.1f}s）",
                    status_code=504,
                    detail={"bot_qq": bqq, "action": action, "timeout": effective_timeout},
                ) from exc
            except Exception as exc:  # noqa: BLE001
                raise AppError(
                    ERR_QQ_BOT_OFFLINE,
                    f"向 QQ 机器人 {bqq} 发送 {action} 失败: {exc}",
                    status_code=503,
                    detail={"bot_qq": bqq, "action": action, "error": str(exc)},
                ) from exc

            try:
                response = await asyncio.wait_for(fut, timeout=effective_timeout)
            except asyncio.TimeoutError as exc:
                raise AppError(
                    ERR_QQ_API_TIMEOUT,
                    f"QQ 机器人 {bqq} 响应 {action} 超时（{effective_timeout:.1f}s）",
                    status_code=504,
                    detail={"bot_qq": bqq, "action": action, "timeout": effective_timeout},
                ) from exc
        finally:
            self._pending_calls.pop(echo, None)

        status = str(response.get("status") or "").strip().lower()
        retcode = response.get("retcode")
        failed = status == "failed" or (retcode is not None and retcode not in (0, 1))
        if failed:
            wording = (
                response.get("wording")
                or response.get("message")
                or response.get("msg")
                or "OneBot API failed"
            )
            raise AppError(
                ERR_QQ_API_FAILED,
                f"QQ OneBot API {action} 调用失败 (retcode={retcode}): {wording}",
                status_code=502,
                detail={
                    "bot_qq": bqq,
                    "action": action,
                    "retcode": retcode,
                    "status": status,
                    "wording": str(wording),
                },
            )
        return response

    async def _send_message_unlocked(
        self,
        bot_qq: str,
        target_type: Literal["private", "group"],
        target_id: str,
        message: list[dict[str, Any]] | str,
        *,
        timeout: float = 15.0,
    ) -> str | None:
        tid_str = str(target_id or "").strip()
        if not tid_str:
            raise AppError(
                ERR_INVALID_QQ_TARGET,
                "target_id 不能为空",
                status_code=400,
                detail={"target_type": target_type},
            )
        tid_value: int | str = int(tid_str) if tid_str.isdigit() else tid_str

        if target_type == "private":
            action = "send_private_msg"
            params: dict[str, Any] = {"user_id": tid_value, "message": message}
        elif target_type == "group":
            action = "send_group_msg"
            params = {"group_id": tid_value, "message": message}
        else:
            raise AppError(
                ERR_INVALID_QQ_TARGET,
                f"不支持的 target_type: {target_type!r}",
                status_code=400,
                detail={"target_type": target_type},
            )

        resp = await self.call_api(bot_qq, action, params, timeout=timeout)
        data = resp.get("data")
        if isinstance(data, dict) and data.get("message_id") is not None:
            return str(data["message_id"])
        return None

    async def send_message(
        self,
        bot_qq: str,
        target_type: Literal["private", "group"],
        target_id: str,
        message: list[dict[str, Any]] | str,
        *,
        timeout: float = 15.0,
    ) -> str | None:
        """Send a private or group message strictly serialized per (bot_qq, target_type, target_id)."""
        bqq = str(bot_qq or "").strip()
        tid = str(target_id or "").strip()
        lock = self._get_target_lock(bqq, target_type, tid)
        async with lock:
            return await self._send_message_unlocked(
                bqq,
                target_type,
                tid,
                message,
                timeout=timeout,
            )

    async def send_messages_ordered(
        self,
        bot_qq: str,
        target_type: Literal["private", "group"],
        target_id: str,
        messages: list[list[dict[str, Any]] | str],
        *,
        timeout: float = 15.0,
    ) -> list[str | None]:
        """Send a multi-part sequence (e.g. text -> image -> voice) atomically in order under one target lock."""
        bqq = str(bot_qq or "").strip()
        tid = str(target_id or "").strip()
        lock = self._get_target_lock(bqq, target_type, tid)
        msg_ids: list[str | None] = []
        async with lock:
            for msg in messages:
                msg_id = await self._send_message_unlocked(
                    bqq,
                    target_type,
                    tid,
                    msg,
                    timeout=timeout,
                )
                msg_ids.append(msg_id)
        return msg_ids

    async def get_group_list(
        self,
        bot_qq: str,
        *,
        timeout: float = 15.0,
    ) -> list[dict[str, Any]]:
        """Fetch and normalize the bot's joined QQ groups."""
        resp = await self.call_api(bot_qq, "get_group_list", {}, timeout=timeout)
        data = resp.get("data")
        if not isinstance(data, list):
            return []
        groups: list[dict[str, Any]] = []
        for item in data:
            if not isinstance(item, dict):
                continue
            gid = str(item.get("group_id") or "").strip()
            if not gid:
                continue
            groups.append(
                {
                    "group_id": gid,
                    "group_name": str(item.get("group_name") or "").strip(),
                    "member_count": int(item.get("member_count") or 0),
                    "max_member_count": int(item.get("max_member_count") or 0),
                }
            )
        return groups

    async def get_login_info(
        self,
        bot_qq: str,
        *,
        timeout: float = 15.0,
    ) -> dict[str, Any]:
        """Fetch login info (user_id, nickname) and update cached session nickname."""
        resp = await self.call_api(bot_qq, "get_login_info", {}, timeout=timeout)
        data = resp.get("data")
        if not isinstance(data, dict):
            data = {}
        user_id = str(data.get("user_id") or bot_qq).strip()
        nickname = str(data.get("nickname") or "").strip()
        if nickname:
            self.update_nickname(bot_qq, nickname)
        return {
            "user_id": user_id,
            "nickname": nickname,
        }

    async def get_image(
        self,
        bot_qq: str,
        file: str,
        *,
        timeout: float = 15.0,
    ) -> dict[str, Any]:
        """Fetch image metadata / downloadable URL / base64 from OneBot implementation."""
        resp = await self.call_api(bot_qq, "get_image", {"file": str(file)}, timeout=timeout)
        data = resp.get("data")
        return dict(data) if isinstance(data, dict) else {}

    async def close_all(
        self,
        code: int = 1001,
        reason: str = "server_shutdown",
    ) -> int:
        """Close all registered sessions and tracked unregistered WebSockets without double-closing."""
        sessions = list(self._sessions.values())
        self._sessions.clear()
        tracked_websockets = list(self._active_websockets)
        self._active_websockets.clear()

        for echo, (bqq, fut) in list(self._pending_calls.items()):
            self._pending_calls.pop(echo, None)
            if not fut.done():
                fut.set_exception(
                    AppError(
                        ERR_QQ_BOT_OFFLINE,
                        f"QQ 桥接连接中心正在关闭（bot_qq={bqq}）",
                        status_code=503,
                        detail={"bot_qq": bqq},
                    )
                )

        to_close: list[tuple[Any, str]] = []
        seen_ws_ids: set[int] = set()
        for session in sessions:
            ws = session.websocket
            if ws is not None and id(ws) not in seen_ws_ids:
                seen_ws_ids.add(id(ws))
                to_close.append((ws, session.bot_qq))
        for ws in tracked_websockets:
            if ws is not None and id(ws) not in seen_ws_ids:
                seen_ws_ids.add(id(ws))
                to_close.append((ws, "<unregistered>"))

        if to_close:
            await asyncio.gather(
                *(
                    self._safe_close_ws(
                        ws,
                        code=code,
                        reason=reason,
                        bot_qq=label,
                    )
                    for ws, label in to_close
                )
            )

        for key in list(self._target_locks.keys()):
            if not self._target_locks[key].locked():
                self._target_locks.pop(key, None)

        return len(to_close)
