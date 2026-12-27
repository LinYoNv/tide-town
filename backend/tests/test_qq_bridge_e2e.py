"""End-to-end integration tests for QQ mobile bridge (service, FastAPI REST/WS, container wiring)."""

from __future__ import annotations

import asyncio
import base64
import socket
import struct
import threading
import time
import zlib
from pathlib import Path
from typing import Any, AsyncIterator

import httpx
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app.config import AppError, Settings
from app.db.database import utc_now_iso
from app.main import create_app
from app.proactive.dispatcher import save_proactive_config
from app.qq_bridge import (
    ERR_INVALID_QQ_BRIDGE_CONFIG,
    ERR_INVALID_QQ_TARGET,
    ERR_QQ_BRIDGE_BOT_OFFLINE,
    QQ_BRIDGE_CONFIG_KEY,
    QQ_BRIDGE_RUNTIME_STATE_KEY,
    QQ_WS_ENDPOINT_PATH,
    QqBridgeService,
)
from app.qq_bridge.service import ERR_QQ_BRIDGE_DISABLED

ADMIN_PASSWORD = "E2eQqBridgePassword!2026"


def _make_png(rgb: tuple[int, int, int] = (32, 160, 210)) -> bytes:
    """Build a valid 1x1 PNG image."""

    def _chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes([0, rgb[0], rgb[1], rgb[2]]))
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def _mock_dns_map(monkeypatch: pytest.MonkeyPatch, mapping: dict[str, list[str]]) -> None:
    """Patch socket.getaddrinfo deterministically for SSRF-checked public CDN image URLs."""

    def _fake_getaddrinfo(
        host: str,
        port: Any,
        family: int = 0,
        type: int = 0,
        proto: int = 0,
        flags: int = 0,
    ) -> list[tuple[Any, Any, int, str, tuple[Any, ...]]]:
        norm = str(host).strip().lower().rstrip(".")
        if norm not in mapping:
            raise socket.gaierror(f"NXDOMAIN: {norm}")
        port_int = int(port) if port is not None else 0
        out: list[tuple[Any, Any, int, str, tuple[Any, ...]]] = []
        for ip_str in mapping[norm]:
            if ":" in ip_str:
                out.append((socket.AF_INET6, socket.SOCK_STREAM, 6, "", (ip_str, port_int, 0, 0)))
            else:
                out.append((socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip_str, port_int)))
        return out

    monkeypatch.setattr(socket, "getaddrinfo", _fake_getaddrinfo)


class StubLLMClient:
    """Deterministic stub for external LLM streaming (explicit test double for external network)."""

    def __init__(self, reply_by_char: dict[str, str] | None = None) -> None:
        self.reply_by_char = dict(reply_by_char or {})
        self.calls: list[dict[str, Any]] = []

    async def stream_chat(
        self,
        *,
        messages: list[dict[str, Any]],
        character_id: str | None = None,
        **_kwargs: Any,
    ) -> AsyncIterator[dict[str, Any]]:
        cid = str(character_id or "")
        self.calls.append({"character_id": cid, "messages": list(messages)})
        reply = self.reply_by_char.get(cid, f"收到来自QQ的消息啦（{cid or 'bot'}）")
        yield {"type": "delta", "content": reply}
        yield {"type": "done", "content": reply, "trace_id": f"trace_{len(self.calls)}"}

    async def aclose(self) -> None:
        return None


class MockOneBotWsClient:
    """Thread-backed mock OneBot v11 reverse-WS client over a REAL FastAPI TestClient WebSocket.

    Responds to server-initiated OneBot actions (`get_login_info`, `get_group_list`,
    `get_image`, `send_private_msg`, `send_group_msg`) on its own reader thread so
    we verify real ASGI reverse-WS framing and zero receive-loop deadlocks end-to-end.
    """

    def __init__(
        self,
        ws: Any,
        *,
        bot_qq: str,
        nickname: str = "测试小号",
        groups: list[dict[str, Any]] | None = None,
        image_map: dict[str, dict[str, Any]] | None = None,
        fail_record: bool = False,
        send_delay_s: float = 0.0,
    ) -> None:
        self.ws = ws
        self.bot_qq = str(bot_qq)
        self.nickname = nickname
        self.groups = list(groups or [])
        self.image_map = dict(image_map or {})
        self.fail_record = fail_record
        self.send_delay_s = float(send_delay_s)

        self.received_actions: list[dict[str, Any]] = []
        self.sent_messages: list[dict[str, Any]] = []
        self.disconnected = threading.Event()
        self.disconnect_code: int | None = None
        self._msg_seq = 50000
        self._lock = threading.Lock()
        self._new_action_cv = threading.Condition(self._lock)
        self._send_lock = threading.Lock()
        self._stop = False
        self._reader_thread = threading.Thread(
            target=self._reader_loop,
            name=f"mock-onebot-{bot_qq}",
            daemon=True,
        )
        self._reader_thread.start()

    def send_event(self, event: dict[str, Any]) -> None:
        with self._send_lock:
            self.ws.send_json(event)

    def _send_response(self, payload: dict[str, Any]) -> None:
        with self._send_lock:
            self.ws.send_json(payload)

    def _reader_loop(self) -> None:
        try:
            while not self._stop:
                try:
                    frame = self.ws.receive_json()
                except WebSocketDisconnect as exc:
                    self.disconnect_code = exc.code
                    break
                except Exception:
                    break
                if not isinstance(frame, dict):
                    continue

                action = str(frame.get("action") or "")
                params = frame.get("params") if isinstance(frame.get("params"), dict) else {}
                echo = frame.get("echo")

                resp: dict[str, Any]
                if action == "get_login_info":
                    resp = {
                        "status": "ok",
                        "retcode": 0,
                        "data": {"user_id": int(self.bot_qq), "nickname": self.nickname},
                        "echo": echo,
                    }
                elif action == "get_group_list":
                    resp = {
                        "status": "ok",
                        "retcode": 0,
                        "data": list(self.groups),
                        "echo": echo,
                    }
                elif action == "get_image":
                    file_key = str(params.get("file") or "")
                    resp = {
                        "status": "ok",
                        "retcode": 0,
                        "data": dict(self.image_map.get(file_key) or {}),
                        "echo": echo,
                    }
                elif action in ("send_private_msg", "send_group_msg"):
                    if self.send_delay_s > 0:
                        time.sleep(self.send_delay_s)
                    segs = params.get("message")
                    is_record = isinstance(segs, list) and any(
                        isinstance(s, dict) and s.get("type") == "record" for s in segs
                    )
                    if is_record and self.fail_record:
                        resp = {
                            "status": "failed",
                            "retcode": 1400,
                            "wording": "ffmpeg not found for record segment",
                            "echo": echo,
                        }
                    else:
                        with self._lock:
                            self._msg_seq += 1
                            mid = self._msg_seq
                            self.sent_messages.append(
                                {
                                    "action": action,
                                    "params": params,
                                    "message_id": str(mid),
                                }
                            )
                        resp = {
                            "status": "ok",
                            "retcode": 0,
                            "data": {"message_id": mid},
                            "echo": echo,
                        }
                else:
                    resp = {"status": "ok", "retcode": 0, "data": {}, "echo": echo}

                with self._new_action_cv:
                    self.received_actions.append(frame)
                    self._new_action_cv.notify_all()

                if echo is not None:
                    try:
                        self._send_response(resp)
                    except Exception:
                        break
        finally:
            self.disconnected.set()

    def wait_for_sent_count(self, expected: int, *, timeout: float = 5.0) -> list[dict[str, Any]]:
        deadline = time.monotonic() + timeout
        with self._new_action_cv:
            while len(self.sent_messages) < expected:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise AssertionError(
                        f"Timed out waiting for {expected} outbound QQ messages on bot {self.bot_qq}; "
                        f"got {len(self.sent_messages)}: {self.sent_messages!r}"
                    )
                self._new_action_cv.wait(timeout=min(0.1, remaining))
            return list(self.sent_messages)

    def wait_for_action(self, action_name: str, *, timeout: float = 5.0) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        with self._new_action_cv:
            while True:
                for act in self.received_actions:
                    if act.get("action") == action_name:
                        return act
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise AssertionError(
                        f"Timed out waiting for action={action_name!r} on bot {self.bot_qq}; "
                        f"received={[a.get('action') for a in self.received_actions]}"
                    )
                self._new_action_cv.wait(timeout=min(0.1, remaining))

    def stop(self) -> None:
        self._stop = True


def _run_on_app_loop(client: TestClient, coro: Any) -> Any:
    """Execute an async coroutine on the TestClient's active portal event loop."""
    portal = client.portal
    assert portal is not None
    return portal.call(lambda: coro)


def _seed_test_characters(client: TestClient) -> None:
    container = client.app.state.container
    now = utc_now_iso()

    async def _seed() -> None:
        await container.db.execute_write("DELETE FROM characters")
        await container.db.execute_write("DELETE FROM character_states")
        for idx, (cid, name, aliases) in enumerate(
            [
                ("char_a", "测试甲", '["小甲"]'),
                ("char_b", "测试乙", '["小乙"]'),
            ],
            start=1,
        ):
            await container.db.execute_write(
                """
                INSERT INTO characters (
                  id, name, aliases_json, avatar_url, short_bio, persona_text,
                  default_routine_json, tts_provider, tts_voice_id, tts_config_json,
                  sort_order, enabled, created_at, updated_at
                )
                VALUES (?, ?, ?, NULL, '测试简介', '测试人设', '{}', 'fish_audio', NULL, '{}', ?, 1, ?, ?)
                """,
                (cid, name, aliases, idx, now, now),
            )
            await container.db.execute_write(
                """
                INSERT OR REPLACE INTO character_states (
                  character_id, room_id, activity_text, mood_updated_at,
                  sleep_state, updated_at
                )
                VALUES (?, 'home_kitchen', '看书', ?, 'awake', ?)
                """,
                (cid, now, now),
            )
        await container.db.set_config("user_room_id", "home_living")
        await container.db.set_config("phone_debounce_enabled", False)
        await container.db.set_config("sleep_gate_enabled", True)

    _run_on_app_loop(client, _seed())


def _login_admin(client: TestClient) -> dict[str, str]:
    resp = client.post(
        "/api/auth/login",
        json={"password": ADMIN_PASSWORD, "issue_token": True},
    )
    assert resp.status_code == 200, resp.text
    token = resp.json()["token"]
    assert isinstance(token, str) and token
    return {"Authorization": f"Bearer {token}"}


def _make_app_client(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    llm_replies: dict[str, str] | None = None,
) -> tuple[TestClient, Settings, StubLLMClient]:
    monkeypatch.setenv("RP_TOWN_DISABLE_SCHEDULER", "1")
    settings = Settings(
        data_dir=tmp_path / "data",
        admin_password=ADMIN_PASSWORD,
        upload_max_bytes=1024 * 1024,
    )
    app = create_app(settings)
    stub_llm = StubLLMClient(reply_by_char=llm_replies)
    client = TestClient(app)
    client.__enter__()
    try:
        container = app.state.container
        # Replace only external LLM client so real TurnOrchestrator + DB + WSHub + QqBridgeService execute
        container.llm_client = stub_llm
        container.turn_orchestrator.llm_client = stub_llm
        _seed_test_characters(client)
    except Exception:
        client.__exit__(None, None, None)
        raise
    return client, settings, stub_llm


def _extract_first_text(sent_entry: dict[str, Any]) -> str:
    msg = sent_entry["params"]["message"]
    if isinstance(msg, str):
        return msg
    return "".join(
        str(seg.get("data", {}).get("text") or "")
        for seg in msg
        if isinstance(seg, dict) and seg.get("type") == "text"
    )


# ===========================================================================
# 1. REST API contract, P1-1 enabled kill-switch, P1-2 TOCTOU-free WS auth
# ===========================================================================


def test_rest_api_contract_and_reverse_ws_fail_closed_auth(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    client, _settings, _stub_llm = _make_app_client(tmp_path, monkeypatch)
    try:
        # Container wiring check
        container = client.app.state.container
        assert isinstance(container.qq_bridge_service, QqBridgeService)
        assert container.push_dispatcher.qq_bridge_service is container.qq_bridge_service
        assert container.qq_bridge_service.on_ws_event in container.ws_hub._event_listeners

        # All admin REST routes require auth (401 without session)
        for method, path in (
            ("GET", "/api/qq-bridge/config"),
            ("PUT", "/api/qq-bridge/config"),
            ("POST", "/api/qq-bridge/token/rotate"),
            ("GET", "/api/qq-bridge/status"),
            ("GET", "/api/qq-bridge/groups"),
            ("POST", "/api/qq-bridge/test-send"),
        ):
            r = client.request(method, path, json={} if method in ("PUT", "POST") else None)
            assert r.status_code == 401, f"{method} {path} should require auth"

        headers = _login_admin(client)

        # GET /config matches frontend QqBridgeConfigResponse schema exactly
        cfg_res = client.get("/api/qq-bridge/config", headers=headers)
        assert cfg_res.status_code == 200
        cfg_body = cfg_res.json()
        assert cfg_body["ws_endpoint_path"] == QQ_WS_ENDPOINT_PATH
        assert cfg_body["config"]["enabled"] is False
        assert cfg_body["config"]["mode"] == "single_bot"
        assert cfg_body["config"]["has_access_token"] is False
        assert cfg_body["runtime"] == {
            "connected_bots": [],
            "active_single_dm_char_id": "",
            "stats": {
                "inbound_messages": 0,
                "outbound_messages": 0,
                "outbound_images": 0,
                "outbound_voices": 0,
                "last_error": None,
                "last_error_at": None,
            },
        }

        # P1-1: While enabled=False, /groups & /test-send return HTTP 400 ERR_QQ_BRIDGE_DISABLED
        grp_dis = client.get("/api/qq-bridge/groups", headers=headers)
        assert grp_dis.status_code == 400
        assert grp_dis.json()["error"]["code"] == ERR_QQ_BRIDGE_DISABLED

        ts_dis = client.post(
            "/api/qq-bridge/test-send",
            headers=headers,
            json={"target_type": "private", "target_id": "10001"},
        )
        assert ts_dis.status_code == 400
        assert ts_dis.json()["error"]["code"] == ERR_QQ_BRIDGE_DISABLED

        # Invalid target checks still return 400 ERR_INVALID_QQ_TARGET
        ts_bad_type = client.post(
            "/api/qq-bridge/test-send",
            headers=headers,
            json={"target_type": "channel", "target_id": "10001"},
        )
        assert ts_bad_type.status_code == 400
        assert ts_bad_type.json()["error"]["code"] == ERR_INVALID_QQ_TARGET

        ts_bad_id = client.post(
            "/api/qq-bridge/test-send",
            headers=headers,
            json={"target_type": "private", "target_id": "001"},
        )
        assert ts_bad_id.status_code == 400
        assert ts_bad_id.json()["error"]["code"] == ERR_INVALID_QQ_TARGET

        # Invalid PUT /config returns 400 ERR_INVALID_QQ_BRIDGE_CONFIG
        bad_put = client.put(
            "/api/qq-bridge/config",
            headers=headers,
            json={"owner_qq_ids": ["000123"]},
        )
        assert bad_put.status_code == 400
        assert bad_put.json()["error"]["code"] == ERR_INVALID_QQ_BRIDGE_CONFIG

        # Rotate token -> returns plaintext once + hint
        rot = client.post("/api/qq-bridge/token/rotate", headers=headers)
        assert rot.status_code == 200
        rot_data = rot.json()
        token = rot_data["access_token"]
        assert token.startswith("qqb_")
        assert rot_data["has_access_token"] is True
        assert rot_data["access_token_hint"]

        # Fail-closed WS auth when enabled=False even with valid token!
        with caplog.at_level("WARNING"):
            with pytest.raises(WebSocketDisconnect):
                with client.websocket_connect(
                    QQ_WS_ENDPOINT_PATH,
                    headers={"Authorization": f"Bearer {token}", "X-Self-ID": "20001"},
                ):
                    pass

        # Enable bridge (also verify round-tripping read-only fields from GET /config works cleanly)
        put_ok = client.put(
            "/api/qq-bridge/config",
            headers=headers,
            json={
                **cfg_body["config"],
                "enabled": True,
                "mode": "single_bot",
                "owner_qq_ids": ["10001"],
                "single_bot_qq": "20001",
            },
        )
        assert put_ok.status_code == 200
        assert put_ok.json()["config"]["enabled"] is True
        assert put_ok.json()["config"]["has_access_token"] is True

        # Enabled but offline -> /groups & /test-send return HTTP 400 ERR_QQ_BRIDGE_BOT_OFFLINE
        grp_off = client.get("/api/qq-bridge/groups", headers=headers)
        assert grp_off.status_code == 400
        assert grp_off.json()["error"]["code"] == ERR_QQ_BRIDGE_BOT_OFFLINE

        ts_off = client.post(
            "/api/qq-bridge/test-send",
            headers=headers,
            json={"target_type": "private", "target_id": "10001"},
        )
        assert ts_off.status_code == 400
        assert ts_off.json()["error"]["code"] == ERR_QQ_BRIDGE_BOT_OFFLINE

        # Fail-closed WS auth when enabled=True with missing or wrong token
        caplog.clear()
        with caplog.at_level("WARNING"):
            for bad_url, bad_headers in (
                (QQ_WS_ENDPOINT_PATH, {}),
                (QQ_WS_ENDPOINT_PATH, {"Authorization": "Bearer wrong_secret_123"}),
                (QQ_WS_ENDPOINT_PATH, {"Authorization": "Token wrong_secret_123"}),
                (f"{QQ_WS_ENDPOINT_PATH}?access_token=wrong_secret_123", {}),
                # Invalid Authorization header must NOT fall back to valid query param
                (f"{QQ_WS_ENDPOINT_PATH}?access_token={token}", {"Authorization": "Bearer wrong"}),
            ):
                with pytest.raises(WebSocketDisconnect):
                    with client.websocket_connect(bad_url, headers=bad_headers):
                        pass

        # Plaintext tokens must NEVER appear in logs
        all_log_text = "\n".join(r.getMessage() for r in caplog.records)
        assert token not in all_log_text
        assert "wrong_secret_123" not in all_log_text

        # Valid WS connect via Authorization: Bearer + X-Self-ID -> immediate register + get_login_info
        with client.websocket_connect(
            QQ_WS_ENDPOINT_PATH,
            headers={"Authorization": f"Bearer {token}", "X-Self-ID": "20001"},
        ) as ws:
            bot = MockOneBotWsClient(
                ws,
                bot_qq="20001",
                nickname="小镇主小号",
                groups=[
                    {"group_id": 90001, "group_name": "小镇家庭大群", "member_count": 4, "max_member_count": 200}
                ],
            )
            bot.wait_for_action("get_login_info")
            deadline = time.monotonic() + 3.0
            status_data: dict[str, Any] = {}
            while time.monotonic() < deadline:
                status_data = client.get("/api/qq-bridge/status", headers=headers).json()
                bots_online = status_data["runtime"]["connected_bots"]
                if bots_online and bots_online[0]["nickname"] == "小镇主小号":
                    break
                time.sleep(0.02)

            assert status_data["enabled"] is True
            assert status_data["mode"] == "single_bot"
            assert status_data["ws_endpoint_path"] == QQ_WS_ENDPOINT_PATH
            assert len(status_data["runtime"]["connected_bots"]) == 1
            assert status_data["runtime"]["connected_bots"][0]["bot_qq"] == "20001"
            assert status_data["runtime"]["connected_bots"][0]["nickname"] == "小镇主小号"

            # GET /groups over live WS
            grp_res = client.get("/api/qq-bridge/groups", headers=headers)
            assert grp_res.status_code == 200
            assert grp_res.json() == {
                "bot_qq": "20001",
                "groups": [
                    {"group_id": "90001", "group_name": "小镇家庭大群", "member_count": 4}
                ],
            }

            # POST /test-send over live WS
            ts_ok = client.post(
                "/api/qq-bridge/test-send",
                headers=headers,
                json={"target_type": "private", "target_id": "10001", "message": "握手测试"},
            )
            assert ts_ok.status_code == 200
            ts_json = ts_ok.json()
            assert ts_json["ok"] is True
            assert ts_json["bot_qq"] == "20001"
            assert ts_json["qq_message_id"] == "50001"
            assert _extract_first_text(bot.sent_messages[0]) == "握手测试"

            # P1-1: Disabling enabled=False MUST actively kick live WS (code=4403) and clear connected_bots!
            dis_res = client.put(
                "/api/qq-bridge/config",
                headers=headers,
                json={"enabled": False},
            )
            assert dis_res.status_code == 200
            assert dis_res.json()["runtime"]["connected_bots"] == []
            assert bot.disconnected.wait(timeout=3.0)
            assert bot.disconnect_code == 4403
            assert client.get("/api/qq-bridge/groups", headers=headers).json()["error"]["code"] == ERR_QQ_BRIDGE_DISABLED
            bot.stop()

        # Re-enable bridge for P1-2 TOCTOU reproduction test (NO X-Self-ID header!)
        client.put("/api/qq-bridge/config", headers=headers, json={"enabled": True})

        # P1-2: Unregistered WS (no X-Self-ID) MUST be kicked on token/rotate & NEVER register with old token!
        with client.websocket_connect(
            f"{QQ_WS_ENDPOINT_PATH}/unreg-hint?access_token={token}",
        ) as ws_unreg:
            bot_unreg = MockOneBotWsClient(ws_unreg, bot_qq="20001", nickname="未注册幽灵")
            assert client.get("/api/qq-bridge/status", headers=headers).json()["runtime"]["connected_bots"] == []
            # Rotate token while ws_unreg is accepted but unregistered
            rot2 = client.post("/api/qq-bridge/token/rotate", headers=headers)
            assert rot2.status_code == 200
            new_token = rot2.json()["access_token"]
            assert new_token != token
            # Server MUST have closed the tracked unregistered WS with 4403!
            assert bot_unreg.disconnected.wait(timeout=3.0)
            assert bot_unreg.disconnect_code == 4403
            # Attempting to send a self_id frame afterwards cannot register it
            try:
                bot_unreg.send_event(
                    {
                        "post_type": "meta_event",
                        "meta_event_type": "lifecycle",
                        "sub_type": "connect",
                        "self_id": 20001,
                    }
                )
            except Exception:
                pass
            assert client.get("/api/qq-bridge/status", headers=headers).json()["runtime"]["connected_bots"] == []
            bot_unreg.stop()

        # P1-2 (second check): Unregistered WS (no X-Self-ID) is also kicked when enabled=False!
        with client.websocket_connect(
            f"{QQ_WS_ENDPOINT_PATH}?access_token={new_token}",
        ) as ws_unreg_dis:
            bot_unreg_dis = MockOneBotWsClient(ws_unreg_dis, bot_qq="20001")
            client.put("/api/qq-bridge/config", headers=headers, json={"enabled": False})
            assert bot_unreg_dis.disconnected.wait(timeout=3.0)
            assert bot_unreg_dis.disconnect_code == 4403
            bot_unreg_dis.stop()

        # Re-enable and verify delayed registration works cleanly with valid new_token
        client.put("/api/qq-bridge/config", headers=headers, json={"enabled": True})
        with client.websocket_connect(
            f"{QQ_WS_ENDPOINT_PATH}/main-hint?access_token={new_token}",
        ) as ws2:
            bot2 = MockOneBotWsClient(ws2, bot_qq="20001", nickname="延迟注册小号")
            assert client.get("/api/qq-bridge/status", headers=headers).json()["runtime"]["connected_bots"] == []
            bot2.send_event(
                {
                    "post_type": "meta_event",
                    "meta_event_type": "lifecycle",
                    "sub_type": "connect",
                    "self_id": 20001,
                }
            )
            bot2.wait_for_action("get_login_info")
            deadline = time.monotonic() + 3.0
            bots_online: list[dict[str, Any]] = []
            while time.monotonic() < deadline:
                bots_online = client.get("/api/qq-bridge/status", headers=headers).json()["runtime"]["connected_bots"]
                if bots_online and bots_online[0]["nickname"] == "延迟注册小号":
                    break
                time.sleep(0.02)
            assert bots_online[0]["bot_qq"] == "20001"
            assert bots_online[0]["nickname"] == "延迟注册小号"
            bot2.stop()

        # Old token rejected via Authorization: Token; new token accepted
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect(
                QQ_WS_ENDPOINT_PATH,
                headers={"Authorization": f"Token {token}", "X-Self-ID": "20001"},
            ):
                pass

        with client.websocket_connect(
            QQ_WS_ENDPOINT_PATH,
            headers={"Authorization": f"Token {new_token}", "X-Self-ID": "20001"},
        ) as ws3:
            bot3 = MockOneBotWsClient(ws3, bot_qq="20001")
            bot3.wait_for_action("get_login_info")
            bot3.stop()
    finally:
        client.__exit__(None, None, None)


# ===========================================================================
# 2. Single-bot full loop: slash commands, non-deadlock get_image, quote reply, private dedupe
# ===========================================================================


def test_single_bot_e2e_commands_image_quote_and_group_routing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_dns_map(monkeypatch, {"multimedia.nt.qq.com.cn": ["93.184.216.34"]})
    png_bytes = _make_png((90, 180, 240))

    client, _settings, stub_llm = _make_app_client(
        tmp_path,
        monkeypatch,
        llm_replies={
            "char_a": "我是测试甲，收到啦！",
            "char_b": "我是测试乙，看到你的照片了！",
        },
    )
    mock_http = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda req: httpx.Response(200, content=png_bytes)
            if req.url.host == "multimedia.nt.qq.com.cn"
            else httpx.Response(404)
        )
    )
    try:
        container = client.app.state.container
        container.qq_bridge_service._http_client = mock_http

        headers = _login_admin(client)
        token = client.post("/api/qq-bridge/token/rotate", headers=headers).json()["access_token"]
        put_res = client.put(
            "/api/qq-bridge/config",
            headers=headers,
            json={
                "enabled": True,
                "mode": "single_bot",
                "owner_qq_ids": ["10001"],
                "single_bot_qq": "20001",
                "single_group_id": "90001",
                "single_dm_group_map": {"char_a": "90002"},
                "single_default_char_id": "char_a",
                "single_allow_private_switch": True,
                "receive_images": True,
                "require_at_in_group": True,
                "prefix_in_group": True,
                "prefix_in_dm": False,
            },
        )
        assert put_res.status_code == 200

        with client.websocket_connect(
            QQ_WS_ENDPOINT_PATH,
            headers={"Authorization": f"Bearer {token}", "X-Self-ID": "20001"},
        ) as ws:
            bot = MockOneBotWsClient(
                ws,
                bot_qq="20001",
                nickname="主小号",
                image_map={
                    "qq_photo_1.png": {
                        "file": "qq_photo_1.png",
                        "url": "https://multimedia.nt.qq.com.cn/download/qq_photo_1.png",
                    }
                },
            )
            bot.wait_for_action("get_login_info")

            # A. Stranger message ignored completely
            bot.send_event(
                {
                    "post_type": "message",
                    "message_type": "private",
                    "self_id": 20001,
                    "user_id": 99999,
                    "message_id": 70001,
                    "message": [{"type": "text", "data": {"text": "陌生人消息"}}],
                }
            )
            time.sleep(0.1)
            assert len(bot.sent_messages) == 0

            # B. Slash commands: /列表, /状态, /切 2 (must NEVER hit TurnOrchestrator!)
            bot.send_event(
                {
                    "post_type": "message",
                    "message_type": "private",
                    "self_id": 20001,
                    "user_id": 10001,
                    "message_id": 70002,
                    "message": "/列表",
                }
            )
            sent1 = bot.wait_for_sent_count(1)
            list_text = _extract_first_text(sent1[0])
            assert "1. 测试甲" in list_text and "2. 测试乙" in list_text

            bot.send_event(
                {
                    "post_type": "message",
                    "message_type": "private",
                    "self_id": 20001,
                    "user_id": 10001,
                    "message_id": 70003,
                    "message": "/切 2",
                }
            )
            sent2 = bot.wait_for_sent_count(2)
            assert "测试乙" in _extract_first_text(sent2[1])
            status_after_switch = client.get("/api/qq-bridge/status", headers=headers).json()
            assert status_after_switch["runtime"]["active_single_dm_char_id"] == "char_b"

            bot.send_event(
                {
                    "post_type": "message",
                    "message_type": "private",
                    "self_id": 20001,
                    "user_id": 10001,
                    "message_id": 70004,
                    "message": "/状态",
                }
            )
            sent3 = bot.wait_for_sent_count(3)
            assert "当前私聊对象：测试乙" in _extract_first_text(sent3[2])
            assert len(stub_llm.calls) == 0

            # C. Private chat with image (no URL -> triggers get_image over SAME WS -> proves zero deadlock!)
            private_img_evt = {
                "post_type": "message",
                "message_type": "private",
                "self_id": 20001,
                "user_id": 10001,
                "message_id": 70010,
                "message": [
                    {"type": "text", "data": {"text": "看看这张猫猫图"}},
                    {"type": "image", "data": {"file": "qq_photo_1.png"}},
                ],
            }
            bot.send_event(private_img_evt)
            sent4 = bot.wait_for_sent_count(4)
            bot.wait_for_action("get_image")
            char_b_reply_entry = sent4[3]
            assert char_b_reply_entry["action"] == "send_private_msg"
            assert char_b_reply_entry["params"]["user_id"] == 10001
            # char_a is bound to dedicated DM group 90002, so only char_b uses the private window -> respects prefix_in_dm=False
            assert _extract_first_text(char_b_reply_entry) == "我是测试乙，看到你的照片了！"
            char_b_qq_msg_id = char_b_reply_entry["message_id"]

            # P1-5: Replaying exact same private message_id=70010 is deduplicated!
            bot.send_event(private_img_evt)
            time.sleep(0.12)
            dm_b_msgs = _run_on_app_loop(
                client,
                container.timeline_service.list_messages(room_key="phone:dm:char_b"),
            )
            assert len(dm_b_msgs) == 2
            assert dm_b_msgs[0]["sender_type"] == "user"
            assert dm_b_msgs[0]["content"] == "看看这张猫猫图"
            assert len(dm_b_msgs[0]["attachments"]) == 1
            assert dm_b_msgs[0]["attachments"][0]["mime"] == "image/png"
            assert dm_b_msgs[1]["sender_type"] == "character"
            assert dm_b_msgs[1]["sender_id"] == "char_b"
            char_b_timeline_id = int(dm_b_msgs[1]["id"])

            # D. Quote reply in QQ referencing char_b's QQ message_id restores reply_to_message_id!
            bot.send_event(
                {
                    "post_type": "message",
                    "message_type": "private",
                    "self_id": 20001,
                    "user_id": 10001,
                    "message_id": 70011,
                    "message": [
                        {"type": "reply", "data": {"id": char_b_qq_msg_id}},
                        {"type": "text", "data": {"text": "对呀超可爱"}},
                    ],
                }
            )
            bot.wait_for_sent_count(5)
            dm_b_msgs_after = _run_on_app_loop(
                client,
                container.timeline_service.list_messages(room_key="phone:dm:char_b"),
            )
            quoted_user_msg = [m for m in dm_b_msgs_after if m["content"] == "对呀超可爱"][0]
            assert quoted_user_msg["reply_to_message_id"] == char_b_timeline_id

            # E. Dedicated 2-person DM group (90002 -> phone:dm:char_a): works WITHOUT @ even when require_at_in_group=True!
            bot.send_event(
                {
                    "post_type": "message",
                    "message_type": "group",
                    "self_id": 20001,
                    "user_id": 10001,
                    "group_id": 90002,
                    "message_id": 70020,
                    "message": [{"type": "text", "data": {"text": "小甲在干嘛"}}],
                }
            )
            sent6 = bot.wait_for_sent_count(6)
            assert sent6[5]["action"] == "send_group_msg"
            assert sent6[5]["params"]["group_id"] == 90002
            assert _extract_first_text(sent6[5]) == "我是测试甲，收到啦！"

            # F. Big group (90001 -> phone:group): require_at_in_group=True ignores non-@ and accepts @bot
            before_count = len(bot.sent_messages)
            bot.send_event(
                {
                    "post_type": "message",
                    "message_type": "group",
                    "self_id": 20001,
                    "user_id": 10001,
                    "group_id": 90001,
                    "message_id": 70030,
                    "message": [{"type": "text", "data": {"text": "没艾特的消息"}}],
                }
            )
            time.sleep(0.15)
            assert len(bot.sent_messages) == before_count

            bot.send_event(
                {
                    "post_type": "message",
                    "message_type": "group",
                    "self_id": 20001,
                    "user_id": 10001,
                    "group_id": 90001,
                    "message_id": 70031,
                    "message": [
                        {"type": "at", "data": {"qq": "20001"}},
                        {"type": "text", "data": {"text": " 大家晚上好"}},
                    ],
                }
            )
            sent_grp = bot.wait_for_sent_count(before_count + 1)
            grp_reply_text = _extract_first_text(sent_grp[before_count])
            assert grp_reply_text.startswith("【测试")
            assert sent_grp[before_count]["params"]["group_id"] == 90001
            bot.stop()
    finally:
        _run_on_app_loop(client, mock_http.aclose())
        client.__exit__(None, None, None)


# ===========================================================================
# 3. Same-room guard (bypass False vs True) & all-asleep notice + queue cleanup
# ===========================================================================


def test_same_room_guard_and_all_asleep_notice(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _settings, _stub_llm = _make_app_client(
        tmp_path,
        monkeypatch,
        llm_replies={"char_a": "虽然在一屋我也回你QQ啦"},
    )
    try:
        container = client.app.state.container
        headers = _login_admin(client)
        token = client.post("/api/qq-bridge/token/rotate", headers=headers).json()["access_token"]

        # Place user and char_a in the exact same room (home_living)
        async def _put_same_room() -> None:
            await container.db.set_config("user_room_id", "home_living")
            await container.db.execute_write(
                "UPDATE character_states SET room_id = 'home_living', sleep_state = 'awake' WHERE character_id = 'char_a'"
            )

        _run_on_app_loop(client, _put_same_room())

        client.put(
            "/api/qq-bridge/config",
            headers=headers,
            json={
                "enabled": True,
                "mode": "single_bot",
                "owner_qq_ids": ["10001"],
                "single_bot_qq": "20001",
                "single_default_char_id": "char_a",
                "bypass_same_room_guard": False,
            },
        )

        # Verify default TurnOrchestrator.start_send_turn still enforces same-room 409 (backward compat!)
        with pytest.raises(AppError) as exc_409:
            _run_on_app_loop(
                client,
                container.turn_orchestrator.start_send_turn(
                    channel="phone",
                    room_key="phone:dm:char_a",
                    visible_char_ids=["char_a"],
                    content="普通网页手机消息",
                ),
            )
        assert exc_409.value.status_code == 409
        assert exc_409.value.code == "ERR_CHARACTER_IN_SAME_ROOM"

        with client.websocket_connect(
            QQ_WS_ENDPOINT_PATH,
            headers={"Authorization": f"Bearer {token}", "X-Self-ID": "20001"},
        ) as ws:
            bot = MockOneBotWsClient(ws, bot_qq="20001")
            bot.wait_for_action("get_login_info")

            # A. bypass_same_room_guard=False -> polite notice in QQ, 0 persisted messages
            bot.send_event(
                {
                    "post_type": "message",
                    "message_type": "private",
                    "self_id": 20001,
                    "user_id": 10001,
                    "message_id": 80001,
                    "message": "就在旁边发QQ",
                }
            )
            sent1 = bot.wait_for_sent_count(1)
            assert "面对面" in _extract_first_text(sent1[0])
            msgs0 = _run_on_app_loop(
                client,
                container.timeline_service.list_messages(room_key="phone:dm:char_a"),
            )
            assert msgs0 == []

            # B. Flip bypass_same_room_guard=True -> succeeds in same room!
            client.put(
                "/api/qq-bridge/config",
                headers=headers,
                json={"bypass_same_room_guard": True},
            )
            bot.send_event(
                {
                    "post_type": "message",
                    "message_type": "private",
                    "self_id": 20001,
                    "user_id": 10001,
                    "message_id": 80002,
                    "message": "我在外面顺手给你发消息",
                }
            )
            sent2 = bot.wait_for_sent_count(2)
            assert "虽然在一屋我也回你QQ啦" in _extract_first_text(sent2[1])

            # C. All asleep -> gentle asleep notice in QQ and zero leaked subscribers
            _run_on_app_loop(
                client,
                container.db.execute_write(
                    "UPDATE character_states SET sleep_state = 'asleep' WHERE character_id = 'char_a'"
                ),
            )
            bot.send_event(
                {
                    "post_type": "message",
                    "message_type": "private",
                    "self_id": 20001,
                    "user_id": 10001,
                    "message_id": 80003,
                    "message": "晚安，明天见",
                }
            )
            sent3 = bot.wait_for_sent_count(3)
            asleep_text = _extract_first_text(sent3[2])
            assert "睡" in asleep_text and "醒来" in asleep_text

            # Verify no subscriber queues remain attached on any TurnOrchestrator run
            for runs in container.turn_orchestrator._room_runs.values():
                for run in runs:
                    assert len(run.subscribers) == 0

            # D. Wakeup catchup / later message.new in phone:dm:char_a mirrors cleanly to QQ
            _run_on_app_loop(
                client,
                container.ws_hub.broadcast(
                    "message.new",
                    {
                        "room_key": "phone:dm:char_a",
                        "channel": "phone",
                        "character_id": "char_a",
                        "message_id": 9901,
                        "message": {
                            "id": 9901,
                            "room_key": "phone:dm:char_a",
                            "sender_type": "character",
                            "sender_id": "char_a",
                            "sender_name": "测试甲",
                            "content": "刚醒来就看到你昨晚的消息啦！",
                            "metadata": {},
                        },
                    },
                ),
            )
            sent4 = bot.wait_for_sent_count(4)
            assert "刚醒来就看到你昨晚的消息啦！" in _extract_first_text(sent4[3])
            bot.stop()
    finally:
        client.__exit__(None, None, None)


# ===========================================================================
# 4. Multi-bot shared group dedupe (P1-5: message_seq + cross-bot fp + empty online),
#    P2-3 cross-bot quote reply restoration, and persona/fallback routing
# ===========================================================================


def test_multi_bot_group_dedupe_cross_bot_quote_and_fallback_routing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _settings, _stub_llm = _make_app_client(
        tmp_path,
        monkeypatch,
        llm_replies={
            "char_a": "测试甲来报到",
            "char_b": "测试乙也来报到",
        },
    )
    try:
        container = client.app.state.container
        headers = _login_admin(client)
        token = client.post("/api/qq-bridge/token/rotate", headers=headers).json()["access_token"]

        client.put(
            "/api/qq-bridge/config",
            headers=headers,
            json={
                "enabled": True,
                "mode": "multi_bot",
                "owner_qq_ids": ["10001"],
                "multi_bot_accounts": [
                    {"character_id": "char_a", "bot_qq": "20001", "enabled": True},
                    {"character_id": "char_b", "bot_qq": "20002", "enabled": True},
                ],
                "multi_group_id": "90010",
                "multi_fallback_bot_qq": "20099",
                "require_at_in_group": False,
            },
        )

        # P1-5: When 0 bots are online, multi_bot group event MUST be dropped (never bypass primary check!)
        _run_on_app_loop(
            client,
            container.qq_bridge_service.handle_onebot_event(
                "20001",
                {
                    "post_type": "message",
                    "message_type": "group",
                    "self_id": 20001,
                    "user_id": 10001,
                    "group_id": 90010,
                    "message_id": 87999,
                    "message_seq": 500001,
                    "message": "离线时不该入站",
                },
            ),
        )
        assert (
            _run_on_app_loop(client, container.timeline_service.list_messages(room_key="phone:group"))
            == []
        )

        with (
            client.websocket_connect(
                QQ_WS_ENDPOINT_PATH,
                headers={"Authorization": f"Bearer {token}", "X-Self-ID": "20001"},
            ) as ws_a,
            client.websocket_connect(
                QQ_WS_ENDPOINT_PATH,
                headers={"Authorization": f"Bearer {token}", "X-Self-ID": "20002"},
            ) as ws_b,
            client.websocket_connect(
                QQ_WS_ENDPOINT_PATH,
                headers={"Authorization": f"Bearer {token}", "X-Self-ID": "20099"},
            ) as ws_fb,
        ):
            bot_a = MockOneBotWsClient(ws_a, bot_qq="20001", nickname="甲号")
            bot_b = MockOneBotWsClient(ws_b, bot_qq="20002", nickname="乙号")
            bot_fb = MockOneBotWsClient(ws_fb, bot_qq="20099", nickname="兜底号")
            bot_a.wait_for_action("get_login_info")
            bot_b.wait_for_action("get_login_info")
            bot_fb.wait_for_action("get_login_info")

            # A. Both bot_a and bot_b receive the same group event simultaneously (with DIFFERENT local message_id, SAME message_seq!)
            bot_b.send_event(
                {
                    "post_type": "message",
                    "message_type": "group",
                    "self_id": 20002,
                    "user_id": 10001,
                    "group_id": 90010,
                    "message_id": 88002,  # local ID on bot_b
                    "message_seq": 500100,
                    "message": [
                        {"type": "at", "data": {"qq": "20002"}},
                        {"type": "text", "data": {"text": " 今晚吃什么？"}},
                    ],
                }
            )
            bot_a.send_event(
                {
                    "post_type": "message",
                    "message_type": "group",
                    "self_id": 20001,
                    "user_id": 10001,
                    "group_id": 90010,
                    "message_id": 88001,  # local ID on bot_a
                    "message_seq": 500100,
                    "message": [
                        {"type": "at", "data": {"qq": "20002"}},
                        {"type": "text", "data": {"text": " 今晚吃什么？"}},
                    ],
                }
            )

            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                if len(bot_a.sent_messages) + len(bot_b.sent_messages) >= 1:
                    break
                time.sleep(0.03)
            time.sleep(0.15)

            grp_msgs = _run_on_app_loop(
                client,
                container.timeline_service.list_messages(room_key="phone:group"),
            )
            user_msgs = [m for m in grp_msgs if m["sender_type"] == "user"]
            assert len(user_msgs) == 1
            assert user_msgs[0]["content"] == "@测试乙 今晚吃什么？"

            # B. P2-3 Cross-bot quote reply restoration:
            #    char_b speaks via bot_b (20002) -> bound to ("20002", char_b_qq_id).
            #    User quotes char_b's message -> primary receiver bot_a (20001) receives it and restores reply_to_message_id!
            char_b_timeline_msg = _run_on_app_loop(
                client,
                container.timeline_service.append_message(
                    channel="phone",
                    room_key="phone:group",
                    sender_type="character",
                    sender_id="char_b",
                    visible_char_ids=["char_a", "char_b"],
                    content="我想吃番茄牛腩面！",
                ),
            )
            char_b_tmid = int(char_b_timeline_msg["id"])
            before_b = len(bot_b.sent_messages)
            _run_on_app_loop(
                client,
                container.ws_hub.broadcast(
                    "message.new",
                    {
                        "room_key": "phone:group",
                        "channel": "phone",
                        "character_id": "char_b",
                        "message_id": char_b_tmid,
                        "message": {
                            "id": char_b_tmid,
                            "room_key": "phone:group",
                            "sender_type": "character",
                            "sender_id": "char_b",
                            "sender_name": "测试乙",
                            "content": "我想吃番茄牛腩面！",
                            "metadata": {},
                        },
                    },
                ),
            )
            b_sent_list = bot_b.wait_for_sent_count(before_b + 1)
            # char_b's own bot speaks WITHOUT prefix
            assert _extract_first_text(b_sent_list[before_b]) == "我想吃番茄牛腩面！"
            char_b_qq_msg_id = b_sent_list[before_b]["message_id"]

            # User quotes char_b's message -> received by primary bot_a (20001)
            bot_a.send_event(
                {
                    "post_type": "message",
                    "message_type": "group",
                    "self_id": 20001,
                    "user_id": 10001,
                    "group_id": 90010,
                    "message_id": 88010,
                    "message_seq": 500110,
                    "message": [
                        {"type": "reply", "data": {"id": char_b_qq_msg_id}},
                        {"type": "text", "data": {"text": "好呀那就吃牛腩面"}},
                    ],
                }
            )
            deadline = time.monotonic() + 5.0
            quoted_grp_msg = None
            while time.monotonic() < deadline:
                cur = _run_on_app_loop(
                    client,
                    container.timeline_service.list_messages(room_key="phone:group"),
                )
                hits = [m for m in cur if m["content"] == "好呀那就吃牛腩面"]
                if hits:
                    quoted_grp_msg = hits[0]
                    break
                time.sleep(0.03)
            assert quoted_grp_msg is not None
            assert quoted_grp_msg["reply_to_message_id"] == char_b_tmid

            # C. Send a message WITHOUT message_seq on bot_a so we can also test 5s cross-bot content fingerprint dedupe!
            bot_a.send_event(
                {
                    "post_type": "message",
                    "message_type": "group",
                    "self_id": 20001,
                    "user_id": 10001,
                    "group_id": 90010,
                    "message_id": 88020,
                    # Intentionally omit message_seq
                    "message": "没有seq的指纹去重测试",
                }
            )
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                cur = _run_on_app_loop(
                    client,
                    container.timeline_service.list_messages(room_key="phone:group"),
                )
                if any(m["content"] == "没有seq的指纹去重测试" for m in cur):
                    break
                time.sleep(0.03)

            user_count_before_failover = len(
                [
                    m
                    for m in _run_on_app_loop(
                        client,
                        container.timeline_service.list_messages(room_key="phone:group"),
                    )
                    if m["sender_type"] == "user"
                ]
            )
            assert user_count_before_failover == 3

            # D. Disconnect primary bot_a -> bot_b becomes primary!
            bot_a.stop()
            ws_a.close()
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                if "20001" not in container.qq_bridge_service.hub.online_bot_qqs:
                    break
                time.sleep(0.02)
            assert "20001" not in container.qq_bridge_service.hub.online_bot_qqs

            # P1-5 (layer 2a): Replay with DIFFERENT message_id (88999 != 88001) but SAME message_seq (500100) on bot_b -> BLOCKED!
            bot_b.send_event(
                {
                    "post_type": "message",
                    "message_type": "group",
                    "self_id": 20002,
                    "user_id": 10001,
                    "group_id": 90010,
                    "message_id": 88999,
                    "message_seq": 500100,
                    "message": [
                        {"type": "at", "data": {"qq": "20002"}},
                        {"type": "text", "data": {"text": " 今晚吃什么？"}},
                    ],
                }
            )
            # P1-5 (layer 2b): Replay WITHOUT message_seq and DIFFERENT message_id (88998 != 88020) within 5s -> BLOCKED by cross-bot fingerprint!
            bot_b.send_event(
                {
                    "post_type": "message",
                    "message_type": "group",
                    "self_id": 20002,
                    "user_id": 10001,
                    "group_id": 90010,
                    "message_id": 88998,
                    "message": "没有seq的指纹去重测试",
                }
            )
            time.sleep(0.15)

            user_count_after_failover = len(
                [
                    m
                    for m in _run_on_app_loop(
                        client,
                        container.timeline_service.list_messages(room_key="phone:group"),
                    )
                    if m["sender_type"] == "user"
                ]
            )
            assert user_count_after_failover == 3

            # E. Multi-bot fallback: char_a's bot 20001 is offline -> fallback 20099 speaks WITH prefix!
            _run_on_app_loop(
                client,
                container.ws_hub.broadcast(
                    "message.new",
                    {
                        "room_key": "phone:group",
                        "channel": "phone",
                        "character_id": "char_a",
                        "message_id": 9910,
                        "message": {
                            "id": 9910,
                            "room_key": "phone:group",
                            "sender_type": "character",
                            "sender_id": "char_a",
                            "sender_name": "测试甲",
                            "content": "我小号掉线啦先借兜底号说一声",
                            "metadata": {},
                        },
                    },
                ),
            )
            fb_sent = bot_fb.wait_for_sent_count(1)
            assert fb_sent[0]["params"]["group_id"] == 90010
            assert _extract_first_text(fb_sent[0]) == "【测试甲】我小号掉线啦先借兜底号说一声"

            bot_b.stop()
            bot_fb.stop()
    finally:
        client.__exit__(None, None, None)


# ===========================================================================
# 5. Channel isolation, proactive/tv_share dedupe & ntfy suppression/fallback
# ===========================================================================


def test_channel_isolation_and_proactive_tv_share_dedupe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _settings, _stub_llm = _make_app_client(tmp_path, monkeypatch)
    ntfy_requests: list[httpx.Request] = []
    mock_ntfy_client = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda req: (ntfy_requests.append(req), httpx.Response(200, json={"id": "n1"}))[1]
        )
    )
    try:
        container = client.app.state.container
        container.push_dispatcher.ntfy_channel._http_client = mock_ntfy_client
        headers = _login_admin(client)
        token = client.post("/api/qq-bridge/token/rotate", headers=headers).json()["access_token"]

        _run_on_app_loop(
            client,
            save_proactive_config(
                container.db,
                container.secrets,
                {
                    "enabled": True,
                    "ntfy_enabled": True,
                    "ntfy_url": "http://127.0.0.1:8415",
                    "ntfy_topic": "qq_e2e_topic",
                    "native_apk_push_enabled": False,
                },
            ),
        )
        client.put(
            "/api/qq-bridge/config",
            headers=headers,
            json={
                "enabled": True,
                "mode": "single_bot",
                "owner_qq_ids": ["10001"],
                "single_bot_qq": "20001",
                "single_default_char_id": "char_a",
                "suppress_ntfy_on_delivered": True,
            },
        )

        async def _make_proactive_record(dedupe_key: str, intent: str = "life") -> int:
            now = utc_now_iso()
            return await container.db.execute_write(
                """
                INSERT INTO proactive_records (
                  character_id, intent, dedupe_key, status,
                  judge_result_json, message_id, delivery_channel,
                  fallback_used, error_text, created_at, updated_at
                )
                VALUES ('char_a', ?, ?, 'pending', NULL, NULL, NULL, 0, NULL, ?, ?)
                """,
                (intent, dedupe_key, now, now),
            )

        # A. Bot offline -> proactive dispatch gracefully falls back to ntfy!
        rec_off = _run_on_app_loop(client, _make_proactive_record("rec_offline_1"))
        res_off = _run_on_app_loop(
            client,
            container.push_dispatcher.dispatch(
                record_id=rec_off,
                character_id="char_a",
                character_name="测试甲",
                message_id=5501,
                content="小号离线时走ntfy兜底",
                intent="life",
                room_key="phone:dm:char_a",
            ),
        )
        assert res_off.ok is True
        assert res_off.delivery_channel == "ntfy"
        assert len(ntfy_requests) == 1

        with client.websocket_connect(
            QQ_WS_ENDPOINT_PATH,
            headers={"Authorization": f"Bearer {token}", "X-Self-ID": "20001"},
        ) as ws:
            bot = MockOneBotWsClient(ws, bot_qq="20001")
            bot.wait_for_action("get_login_info")

            # B. Forbidden channels & user messages MUST NEVER leak to QQ
            async def _broadcast_forbidden() -> None:
                for rk in (
                    "room:home_living",
                    "phone:peer:char_a:char_b",
                    "backstage:42",
                    "directed_scene:99",
                ):
                    await container.ws_hub.broadcast(
                        "message.new",
                        {
                            "room_key": rk,
                            "character_id": "char_a",
                            "message_id": 6000 + len(rk),
                            "message": {
                                "id": 6000 + len(rk),
                                "room_key": rk,
                                "sender_type": "character",
                                "sender_id": "char_a",
                                "sender_name": "测试甲",
                                "content": f"绝不泄露的内部频道 {rk}",
                            },
                        },
                    )
                    await container.ws_hub.broadcast(
                        "message.image_ready",
                        {
                            "room_key": rk,
                            "message_id": 6100 + len(rk),
                            "character_id": "char_a",
                            "attachment": {"asset_id": "gen_leak_1", "filename": "gen_leak_1.png"},
                        },
                    )
                    await container.ws_hub.broadcast(
                        "message.audio_ready",
                        {
                            "room_key": rk,
                            "message_id": 6200 + len(rk),
                            "character_id": "char_a",
                            "audio_asset_id": "aud_leak_1",
                        },
                    )
                await container.ws_hub.broadcast(
                    "message.new",
                    {
                        "room_key": "phone:dm:char_a",
                        "message_id": 6300,
                        "message": {
                            "id": 6300,
                            "room_key": "phone:dm:char_a",
                            "sender_type": "user",
                            "sender_id": "user",
                            "content": "用户自己的消息不回显",
                        },
                    },
                )

            _run_on_app_loop(client, _broadcast_forbidden())
            time.sleep(0.1)
            assert len(bot.sent_messages) == 0

            # C. Online proactive message -> delivered via QQ and suppresses ntfy!
            rec_on = _run_on_app_loop(client, _make_proactive_record("rec_online_1"))
            res_on = _run_on_app_loop(
                client,
                container.push_dispatcher.dispatch(
                    record_id=rec_on,
                    character_id="char_a",
                    character_name="测试甲",
                    message_id=5502,
                    content="下午茶时间到啦！",
                    intent="care",
                    room_key="phone:dm:char_a",
                ),
            )
            assert res_on.ok is True
            assert res_on.delivery_channel == "qq_bridge"
            assert len(ntfy_requests) == 1
            sent1 = bot.wait_for_sent_count(1)
            # Both char_a and char_b share the single_bot private window -> 1B enforces 【角色名】 even on default char_a
            assert _extract_first_text(sent1[0]) == "【测试甲】下午茶时间到啦！"

            # D. tv_share dual-trigger (non-blocking message.new + PushDispatcher.dispatch on SAME message_id):
            #    MUST send to QQ exactly ONCE AND suppress ntfy!
            rec_tv = _run_on_app_loop(client, _make_proactive_record("rec_tv_1", intent="tv_share"))

            async def _fire_tv_share_sequential_and_coordinated() -> Any:
                msg_payload = {
                    "room_key": "phone:dm:char_a",
                    "channel": "phone",
                    "character_id": "char_a",
                    "message_id": 5503,
                    "message": {
                        "id": 5503,
                        "room_key": "phone:dm:char_a",
                        "sender_type": "character",
                        "sender_id": "char_a",
                        "sender_name": "测试甲",
                        "content": "刚看到一个超治愈的视频",
                        "metadata": {
                            "tv_share": {
                                "title": "海边日落延时摄影",
                                "bvid": "BV1xx411c7mD",
                            }
                        },
                    },
                }
                await container.ws_hub.broadcast("message.new", msg_payload)
                return await container.push_dispatcher.dispatch(
                    record_id=rec_tv,
                    character_id="char_a",
                    character_name="测试甲",
                    message_id=5503,
                    content="刚看到一个超治愈的视频",
                    intent="tv_share",
                    room_key="phone:dm:char_a",
                )

            res_tv = _run_on_app_loop(client, _fire_tv_share_sequential_and_coordinated())
            assert res_tv.ok is True
            assert res_tv.delivery_channel == "qq_bridge"
            assert len(ntfy_requests) == 1
            sent2 = bot.wait_for_sent_count(2)
            time.sleep(0.1)
            assert len(bot.sent_messages) == 2
            tv_text = _extract_first_text(sent2[1])
            assert tv_text.startswith("【测试甲】\n")
            assert "刚看到一个超治愈的视频" in tv_text
            assert "📺 海边日落延时摄影" in tv_text
            assert "https://www.bilibili.com/video/BV1xx411c7mD" in tv_text
            bot.stop()
    finally:
        _run_on_app_loop(client, mock_ntfy_client.aclose())
        client.__exit__(None, None, None)


# ===========================================================================
# 6. Outbound image, voice, voice_only fallbacks + P2-5 late audio anti-double-send
# ===========================================================================


def test_outbound_image_voice_and_voice_only_fallbacks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, settings, _stub_llm = _make_app_client(tmp_path, monkeypatch)
    try:
        container = client.app.state.container
        container.qq_bridge_service._voice_only_fallback_timeout_s = 0.2

        headers = _login_admin(client)
        token = client.post("/api/qq-bridge/token/rotate", headers=headers).json()["access_token"]
        client.put(
            "/api/qq-bridge/config",
            headers=headers,
            json={
                "enabled": True,
                "mode": "single_bot",
                "owner_qq_ids": ["10001"],
                "single_bot_qq": "20001",
                "single_default_char_id": "char_a",
                "send_images": True,
                "send_voice": True,
            },
        )

        # Prepare real generated image and real TTS audio asset on disk + DB
        gen_png = _make_png((250, 120, 40))
        (settings.generated_images_dir / "gen_e2e_1234.png").write_bytes(gen_png)

        mp3_bytes = b"ID3\x03\x00\x00\x00\x00\x00\x08e2e_voice_mp3_data"
        (settings.audio_dir / "aud_e2e_1234.mp3").write_bytes(mp3_bytes)
        _run_on_app_loop(
            client,
            container.db.execute_write(
                """
                INSERT INTO audio_assets (
                  id, content_hash, character_id, provider, model_id,
                  voice_id, format, file_path, byte_size, duration_ms, created_at
                )
                VALUES ('aud_e2e_1234', 'hash_e2e_1', 'char_a', 'fish_audio', 's1', NULL, 'mp3', 'aud_e2e_1234.mp3', ?, 1500, ?)
                """,
                (len(mp3_bytes), utc_now_iso()),
            ),
        )

        with client.websocket_connect(
            QQ_WS_ENDPOINT_PATH,
            headers={"Authorization": f"Bearer {token}", "X-Self-ID": "20001"},
        ) as ws:
            bot = MockOneBotWsClient(ws, bot_qq="20001")
            bot.wait_for_action("get_login_info")

            # A. Text message.new + message.image_ready (quotes text QQ msg_id + dedupes repeat)
            _run_on_app_loop(
                client,
                container.ws_hub.broadcast(
                    "message.new",
                    {
                        "room_key": "phone:dm:char_a",
                        "character_id": "char_a",
                        "message_id": 7101,
                        "message": {
                            "id": 7101,
                            "room_key": "phone:dm:char_a",
                            "sender_type": "character",
                            "sender_id": "char_a",
                            "sender_name": "测试甲",
                            "content": "给你拍了张海边照片",
                            "metadata": {},
                        },
                    },
                ),
            )
            sent1 = bot.wait_for_sent_count(1)
            text_qq_id = sent1[0]["message_id"]

            img_payload = {
                "room_key": "phone:dm:char_a",
                "message_id": 7101,
                "character_id": "char_a",
                "attachment": {
                    "id": "gen_e2e_1234",
                    "asset_id": "gen_e2e_1234",
                    "filename": "gen_e2e_1234.png",
                    "mime": "image/png",
                },
            }
            _run_on_app_loop(client, container.ws_hub.broadcast("message.image_ready", img_payload))
            _run_on_app_loop(client, container.ws_hub.broadcast("message.image_ready", img_payload))
            sent2 = bot.wait_for_sent_count(2)
            time.sleep(0.05)
            assert len(bot.sent_messages) == 2
            img_segs = sent2[1]["params"]["message"]
            assert img_segs[0] == {"type": "reply", "data": {"id": text_qq_id}}
            assert img_segs[1]["type"] == "image"
            assert base64.b64decode(img_segs[1]["data"]["file"].removeprefix("base64://")) == gen_png

            # B. voice_only=True SUCCESS path: message.new holds text, message.audio_ready sends record only
            _run_on_app_loop(
                client,
                container.ws_hub.broadcast(
                    "message.new",
                    {
                        "room_key": "phone:dm:char_a",
                        "character_id": "char_a",
                        "message_id": 7102,
                        "message": {
                            "id": 7102,
                            "room_key": "phone:dm:char_a",
                            "sender_type": "character",
                            "sender_id": "char_a",
                            "sender_name": "测试甲",
                            "content": "早安呀纯语音",
                            "metadata": {
                                "voice_only": True,
                                "voice_text": "早安呀纯语音",
                            },
                        },
                    },
                ),
            )
            time.sleep(0.05)
            assert len(bot.sent_messages) == 2

            audio_payload = {
                "room_key": "phone:dm:char_a",
                "message_id": 7102,
                "character_id": "char_a",
                "audio_asset_id": "aud_e2e_1234",
            }
            _run_on_app_loop(client, container.ws_hub.broadcast("message.audio_ready", audio_payload))
            _run_on_app_loop(client, container.ws_hub.broadcast("message.audio_ready", audio_payload))
            sent3 = bot.wait_for_sent_count(3)
            rec_segs = sent3[2]["params"]["message"]
            assert rec_segs[0]["type"] == "record"
            assert base64.b64decode(rec_segs[0]["data"]["file"].removeprefix("base64://")) == mp3_bytes
            time.sleep(0.28)
            assert len(bot.sent_messages) == 3

            # C. voice_only=True + message.audio_failed -> immediate fallback to text!
            _run_on_app_loop(
                client,
                container.ws_hub.broadcast(
                    "message.new",
                    {
                        "room_key": "phone:dm:char_a",
                        "character_id": "char_a",
                        "message_id": 7103,
                        "message": {
                            "id": 7103,
                            "room_key": "phone:dm:char_a",
                            "sender_type": "character",
                            "sender_id": "char_a",
                            "sender_name": "测试甲",
                            "content": "合成失败兜底文字",
                            "metadata": {
                                "voice_only": True,
                                "voice_text": "合成失败兜底文字",
                            },
                        },
                    },
                ),
            )
            _run_on_app_loop(
                client,
                container.ws_hub.broadcast(
                    "message.audio_failed",
                    {
                        "room_key": "phone:dm:char_a",
                        "message_id": 7103,
                        "character_id": "char_a",
                        "error": "TTS upstream 500",
                    },
                ),
            )
            sent4 = bot.wait_for_sent_count(4)
            assert _extract_first_text(sent4[3]) == "【测试甲】合成失败兜底文字"

            # D. voice_only=True + OneBot record failure (missing ffmpeg) -> immediate fallback to text!
            bot.fail_record = True
            _run_on_app_loop(
                client,
                container.ws_hub.broadcast(
                    "message.new",
                    {
                        "room_key": "phone:dm:char_a",
                        "character_id": "char_a",
                        "message_id": 7104,
                        "message": {
                            "id": 7104,
                            "room_key": "phone:dm:char_a",
                            "sender_type": "character",
                            "sender_id": "char_a",
                            "sender_name": "测试甲",
                            "content": "缺ffmpeg语音降级文字",
                            "metadata": {
                                "voice_only": True,
                                "voice_text": "缺ffmpeg语音降级文字",
                            },
                        },
                    },
                ),
            )
            _run_on_app_loop(
                client,
                container.ws_hub.broadcast(
                    "message.audio_ready",
                    {
                        "room_key": "phone:dm:char_a",
                        "message_id": 7104,
                        "character_id": "char_a",
                        "audio_asset_id": "aud_e2e_1234",
                    },
                ),
            )
            sent5 = bot.wait_for_sent_count(5)
            assert _extract_first_text(sent5[4]) == "【测试甲】缺ffmpeg语音降级文字"

            # E. voice_only=True + timeout -> fallback to text; P2-5 late audio_ready MUST NOT double-send!
            bot.fail_record = False
            _run_on_app_loop(
                client,
                container.ws_hub.broadcast(
                    "message.new",
                    {
                        "room_key": "phone:dm:char_a",
                        "character_id": "char_a",
                        "message_id": 7105,
                        "message": {
                            "id": 7105,
                            "room_key": "phone:dm:char_a",
                            "sender_type": "character",
                            "sender_id": "char_a",
                            "sender_name": "测试甲",
                            "content": "语音超时自动回退文字",
                            "metadata": {
                                "voice_only": True,
                                "voice_text": "语音超时自动回退文字",
                            },
                        },
                    },
                ),
            )
            sent6 = bot.wait_for_sent_count(6, timeout=2.0)
            assert _extract_first_text(sent6[5]) == "【测试甲】语音超时自动回退文字"

            # Late audio_ready after fallback already delivered -> skipped cleanly (still 6 messages)
            _run_on_app_loop(
                client,
                container.ws_hub.broadcast(
                    "message.audio_ready",
                    {
                        "room_key": "phone:dm:char_a",
                        "message_id": 7105,
                        "character_id": "char_a",
                        "audio_asset_id": "aud_e2e_1234",
                    },
                ),
            )
            time.sleep(0.1)
            assert len(bot.sent_messages) == 6

            # Verify runtime stats reflect text, image, and voice counts + last_error from record failure
            status_stats = client.get("/api/qq-bridge/status", headers=headers).json()["runtime"]["stats"]
            assert status_stats["outbound_messages"] == 4
            assert status_stats["outbound_images"] == 1
            assert status_stats["outbound_voices"] == 1
            assert status_stats["last_error"] is not None
            assert status_stats["last_error_at"] is not None
            bot.stop()
    finally:
        client.__exit__(None, None, None)

    # Verify clean lifespan teardown cancelled all tasks & closed all sessions
    qq_svc = client.app.state.container.qq_bridge_service
    assert qq_svc._closed is True
    assert len(qq_svc._bg_tasks) == 0
    assert len(qq_svc._pending_voice_only) == 0
    assert qq_svc.hub.online_bot_qqs == []


# ===========================================================================
# 7. P1-4 non-blocking ws_hub.broadcast & P1-3 CancelledError future + voice_only resilience
# ===========================================================================


def test_nonblocking_ws_broadcast_and_cancelled_error_resilience(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, settings, _stub_llm = _make_app_client(tmp_path, monkeypatch)
    try:
        container = client.app.state.container
        svc: QqBridgeService = container.qq_bridge_service
        headers = _login_admin(client)
        token = client.post("/api/qq-bridge/token/rotate", headers=headers).json()["access_token"]
        client.put(
            "/api/qq-bridge/config",
            headers=headers,
            json={
                "enabled": True,
                "mode": "single_bot",
                "owner_qq_ids": ["10001"],
                "single_bot_qq": "20001",
                "single_default_char_id": "char_a",
                "send_voice": True,
            },
        )

        # Seed a real TTS asset for voice cancellation test
        mp3_bytes = b"ID3\x03\x00\x00\x00\x00\x00\x08cancel_voice_mp3"
        (settings.audio_dir / "aud_cancel_1.mp3").write_bytes(mp3_bytes)
        _run_on_app_loop(
            client,
            container.db.execute_write(
                """
                INSERT INTO audio_assets (
                  id, content_hash, character_id, provider, model_id,
                  voice_id, format, file_path, byte_size, duration_ms, created_at
                )
                VALUES ('aud_cancel_1', 'hash_cancel_1', 'char_a', 'fish_audio', 's1', NULL, 'mp3', 'aud_cancel_1.mp3', ?, 1200, ?)
                """,
                (len(mp3_bytes), utc_now_iso()),
            ),
        )

        # A. P1-4: Slow OneBot bot (0.6s send delay) MUST NOT block ws_hub.broadcast!
        with client.websocket_connect(
            QQ_WS_ENDPOINT_PATH,
            headers={"Authorization": f"Bearer {token}", "X-Self-ID": "20001"},
        ) as ws:
            bot = MockOneBotWsClient(ws, bot_qq="20001", send_delay_s=0.6)
            bot.wait_for_action("get_login_info")

            t0 = time.monotonic()
            _run_on_app_loop(
                client,
                container.ws_hub.broadcast(
                    "message.new",
                    {
                        "room_key": "phone:dm:char_a",
                        "character_id": "char_a",
                        "message_id": 8201,
                        "message": {
                            "id": 8201,
                            "room_key": "phone:dm:char_a",
                            "sender_type": "character",
                            "sender_id": "char_a",
                            "sender_name": "测试甲",
                            "content": "慢连接不阻塞主链路",
                            "metadata": {},
                        },
                    },
                ),
            )
            elapsed = time.monotonic() - t0
            assert elapsed < 0.2, f"ws_hub.broadcast blocked for {elapsed:.3f}s instead of returning immediately!"

            # Message still delivers asynchronously in background
            sent_slow = bot.wait_for_sent_count(1, timeout=3.0)
            assert _extract_first_text(sent_slow[0]) == "【测试甲】慢连接不阻塞主链路"

            # B. P1-3: CancelledError on leader `_handle_ws_message_new` resolves Future to False (NO deadlock!)
            async def _test_leader_cancellation() -> dict[str, Any]:
                started = asyncio.Event()
                orig_send = svc.hub.send_message

                async def _blocking_send(*args: Any, **kwargs: Any) -> str | None:
                    started.set()
                    await asyncio.sleep(30.0)
                    return await orig_send(*args, **kwargs)

                svc.hub.send_message = _blocking_send  # type: ignore[method-assign]
                try:
                    leader_task = asyncio.create_task(
                        svc._handle_ws_message_new(
                            {
                                "room_key": "phone:dm:char_a",
                                "character_id": "char_a",
                                "message_id": 8202,
                                "message": {
                                    "id": 8202,
                                    "room_key": "phone:dm:char_a",
                                    "sender_type": "character",
                                    "sender_id": "char_a",
                                    "sender_name": "测试甲",
                                    "content": "将被取消的leader",
                                    "metadata": {},
                                },
                            }
                        )
                    )
                    await asyncio.wait_for(started.wait(), timeout=2.0)

                    # Start concurrent deliver_proactive waiting on the same message_id's Future
                    follower_task = asyncio.create_task(
                        svc.deliver_proactive(
                            record_id=901,
                            character_id="char_a",
                            character_name="测试甲",
                            message_id=8202,
                            content="将被取消的leader",
                            room_key="phone:dm:char_a",
                        )
                    )
                    await asyncio.sleep(0.02)

                    # Cancel the leader with CancelledError!
                    leader_task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await leader_task

                    # Follower MUST wake up immediately with delivered=False (NOT deadlock!)
                    return await asyncio.wait_for(follower_task, timeout=2.0)
                finally:
                    svc.hub.send_message = orig_send  # type: ignore[method-assign]

            follower_res = _run_on_app_loop(client, _test_leader_cancellation())
            assert follower_res["delivered"] is False
            assert follower_res["suppress_ntfy"] is False
            assert svc._outbound_delivery[8202] is False

            # C. P1-3: CancelledError mid-send on `voice_only` `_handle_ws_audio_ready` triggers text fallback!
            bot.send_delay_s = 0.0

            async def _test_voice_only_audio_cancellation() -> None:
                # Register pending voice_only message 8203
                svc._register_pending_voice_only(
                    message_id=8203,
                    room_key="phone:dm:char_a",
                    character_id="char_a",
                    character_name="测试甲",
                    voice_text="音频任务被取消也不丢文字",
                )
                audio_started = asyncio.Event()
                orig_send = svc.hub.send_message

                async def _hang_record_only(
                    bot_qq: str,
                    target_type: Any,
                    target_id: str,
                    message: Any,
                    **kwargs: Any,
                ) -> str | None:
                    is_rec = isinstance(message, list) and any(
                        isinstance(s, dict) and s.get("type") == "record" for s in message
                    )
                    if is_rec:
                        audio_started.set()
                        await asyncio.sleep(30.0)
                    return await orig_send(bot_qq, target_type, target_id, message, **kwargs)

                svc.hub.send_message = _hang_record_only  # type: ignore[method-assign]
                try:
                    audio_task = asyncio.create_task(
                        svc._handle_ws_audio_ready(
                            {
                                "room_key": "phone:dm:char_a",
                                "message_id": 8203,
                                "character_id": "char_a",
                                "audio_asset_id": "aud_cancel_1",
                            }
                        )
                    )
                    await asyncio.wait_for(audio_started.wait(), timeout=2.0)
                    audio_task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await audio_task
                finally:
                    svc.hub.send_message = orig_send  # type: ignore[method-assign]

            _run_on_app_loop(client, _test_voice_only_audio_cancellation())
            sent_fallback = bot.wait_for_sent_count(2, timeout=3.0)
            assert _extract_first_text(sent_fallback[1]) == "【测试甲】音频任务被取消也不丢文字"

            # D. Codex P2 race:
            #    D1: fallback text in-flight -> racing audio_ready awaits it, sees True, skips (no double-send).
            #    D2: fallback text in-flight -> racing audio_ready arrives DURING fallback, fallback then FAILS,
            #        and that SAME audio_ready seamlessly takes over and delivers voice (zero message loss!).
            async def _test_voice_fallback_inflight_race() -> None:
                svc._voice_only_fallback_timeout_s = 0.05
                fallback_entered = asyncio.Event()
                release_fallback = asyncio.Event()
                orig_send = svc.hub.send_message

                async def _gate_fallback_text(
                    bot_qq: str,
                    target_type: Any,
                    target_id: str,
                    message: Any,
                    **kwargs: Any,
                ) -> str | None:
                    is_text = isinstance(message, list) and any(
                        isinstance(s, dict)
                        and s.get("type") == "text"
                        and "竞态测试文本" in str((s.get("data") or {}).get("text") or "")
                        for s in message
                    )
                    if is_text:
                        fallback_entered.set()
                        await asyncio.wait_for(release_fallback.wait(), timeout=3.0)
                    return await orig_send(bot_qq, target_type, target_id, message, **kwargs)

                svc.hub.send_message = _gate_fallback_text  # type: ignore[method-assign]
                try:
                    svc._register_pending_voice_only(
                        message_id=8204,
                        room_key="phone:dm:char_a",
                        character_id="char_a",
                        character_name="测试甲",
                        voice_text="竞态测试文本",
                    )
                    await asyncio.wait_for(fallback_entered.wait(), timeout=2.0)
                    assert 8204 in svc._voice_fallback_inflight

                    # Inject racing audio_ready while fallback text is still in flight
                    audio_task = asyncio.create_task(
                        svc._handle_ws_audio_ready(
                            {
                                "room_key": "phone:dm:char_a",
                                "message_id": 8204,
                                "character_id": "char_a",
                                "audio_asset_id": "aud_cancel_1",
                            }
                        )
                    )
                    await asyncio.sleep(0.03)
                    assert not audio_task.done()

                    release_fallback.set()
                    await asyncio.wait_for(audio_task, timeout=2.0)
                finally:
                    svc.hub.send_message = orig_send  # type: ignore[method-assign]

            _run_on_app_loop(client, _test_voice_fallback_inflight_race())
            sent_d1 = bot.wait_for_sent_count(3, timeout=3.0)
            time.sleep(0.1)
            assert len(bot.sent_messages) == 3
            assert _extract_first_text(sent_d1[2]) == "【测试甲】竞态测试文本"
            assert 8204 not in svc._voice_fallback_inflight
            assert 8204 in svc._voice_fallback_sent

            async def _test_voice_fallback_failure_handoff_to_same_audio_ready() -> None:
                # D2: audio_ready arrives WHILE fallback text is in flight and waits beyond _inflight_wait_timeout_s;
                #     fallback then fails -> that SAME audio_ready MUST NOT drop the message and MUST take over & send voice.
                orig_wait_timeout = svc._inflight_wait_timeout_s
                svc._inflight_wait_timeout_s = 0.05
                fallback_entered = asyncio.Event()
                release_fail = asyncio.Event()
                orig_send = svc.hub.send_message

                async def _gated_fail_text_only(
                    bot_qq: str,
                    target_type: Any,
                    target_id: str,
                    message: Any,
                    **kwargs: Any,
                ) -> str | None:
                    is_text = isinstance(message, list) and any(
                        isinstance(s, dict) and s.get("type") == "text" for s in message
                    )
                    if is_text:
                        fallback_entered.set()
                        await asyncio.wait_for(release_fail.wait(), timeout=3.0)
                        raise RuntimeError("transient text send error")
                    return await orig_send(bot_qq, target_type, target_id, message, **kwargs)

                svc.hub.send_message = _gated_fail_text_only  # type: ignore[method-assign]
                try:
                    svc._register_pending_voice_only(
                        message_id=8205,
                        room_key="phone:dm:char_a",
                        character_id="char_a",
                        character_name="测试甲",
                        voice_text="降级发送失败交棒给同条音频",
                    )
                    await asyncio.wait_for(fallback_entered.wait(), timeout=2.0)
                    assert 8205 in svc._voice_fallback_inflight

                    # Single audio_ready arrives mid-flight while fallback is blocked longer than _inflight_wait_timeout_s
                    same_audio_task = asyncio.create_task(
                        svc._handle_ws_audio_ready(
                            {
                                "room_key": "phone:dm:char_a",
                                "message_id": 8205,
                                "character_id": "char_a",
                                "audio_asset_id": "aud_cancel_1",
                            }
                        )
                    )
                    await asyncio.sleep(0.12)
                    assert not same_audio_task.done()

                    # Now fail the slow in-flight fallback text -> same_audio_task MUST take over & send voice!
                    release_fail.set()
                    await asyncio.wait_for(same_audio_task, timeout=2.0)
                    assert 8205 not in svc._voice_fallback_inflight
                    assert 8205 not in svc._voice_fallback_sent
                finally:
                    svc.hub.send_message = orig_send  # type: ignore[method-assign]
                    svc._inflight_wait_timeout_s = orig_wait_timeout

            _run_on_app_loop(client, _test_voice_fallback_failure_handoff_to_same_audio_ready())
            sent_d2 = bot.wait_for_sent_count(4, timeout=3.0)
            assert sent_d2[3]["params"]["message"][0]["type"] == "record"
            bot.stop()
    finally:
        client.__exit__(None, None, None)


# ===========================================================================
# 8. 1A: Single-bot outbound auto-follow, quote-reply precise routing, & disabled quote guard
# ===========================================================================


def test_single_bot_auto_follow_quote_routing_and_disabled_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    client, settings, _stub_llm = _make_app_client(
        tmp_path,
        monkeypatch,
        llm_replies={
            "char_a": "测试甲收到你的回复啦",
            "char_b": "测试乙收到你的回复啦",
        },
    )
    try:
        container = client.app.state.container
        svc: QqBridgeService = container.qq_bridge_service
        headers = _login_admin(client)
        token = client.post("/api/qq-bridge/token/rotate", headers=headers).json()["access_token"]

        client.put(
            "/api/qq-bridge/config",
            headers=headers,
            json={
                "enabled": True,
                "mode": "single_bot",
                "owner_qq_ids": ["10001"],
                "single_bot_qq": "20001",
                "single_group_id": "90001",
                "single_default_char_id": "char_a",
                "single_allow_private_switch": True,
                "send_voice": True,
                "prefix_in_dm": False,
            },
        )

        # Seed a real TTS audio asset for voice_only auto-follow verification
        mp3_bytes = b"ID3\x03\x00\x00\x00\x00\x00\x08focus_voice_mp3"
        (settings.audio_dir / "aud_focus_1.mp3").write_bytes(mp3_bytes)
        _run_on_app_loop(
            client,
            container.db.execute_write(
                """
                INSERT INTO audio_assets (
                  id, content_hash, character_id, provider, model_id,
                  voice_id, format, file_path, byte_size, duration_ms, created_at
                )
                VALUES ('aud_focus_1', 'hash_focus_1', 'char_a', 'fish_audio', 's1', NULL, 'mp3', 'aud_focus_1.mp3', ?, 1000, ?)
                """,
                (len(mp3_bytes), utc_now_iso()),
            ),
        )

        with client.websocket_connect(
            QQ_WS_ENDPOINT_PATH,
            headers={"Authorization": f"Bearer {token}", "X-Self-ID": "20001"},
        ) as ws:
            bot = MockOneBotWsClient(ws, bot_qq="20001")
            bot.wait_for_action("get_login_info")

            # A. Proactive message from non-default char_b auto-switches focus to char_b -> immediate unquoted reply goes to char_b!
            char_b_pro_row = _run_on_app_loop(
                client,
                container.timeline_service.append_message(
                    channel="phone",
                    room_key="phone:dm:char_b",
                    sender_type="character",
                    sender_id="char_b",
                    visible_char_ids=["char_b"],
                    content="晚上要不要一起散步？",
                ),
            )
            char_b_pro_mid = int(char_b_pro_row["id"])
            res_pro_b = _run_on_app_loop(
                client,
                svc.deliver_proactive(
                    record_id=101,
                    character_id="char_b",
                    character_name="测试乙",
                    message_id=char_b_pro_mid,
                    content="晚上要不要一起散步？",
                    intent="life",
                    room_key="phone:dm:char_b",
                ),
            )
            assert res_pro_b["delivered"] is True
            sent_a = bot.wait_for_sent_count(1)
            assert _extract_first_text(sent_a[0]) == "【测试乙】晚上要不要一起散步？"
            char_b_pro_qq_id = sent_a[0]["message_id"]
            assert svc._active_single_dm_char_id == "char_b"
            persisted_state = _run_on_app_loop(
                client,
                container.db.get_config(QQ_BRIDGE_RUNTIME_STATE_KEY),
            )
            assert persisted_state["active_single_dm_char_id"] == "char_b"

            # User replies immediately WITHOUT /切 and WITHOUT quote -> routes to char_b, NOT default char_a!
            bot.send_event(
                {
                    "post_type": "message",
                    "message_type": "private",
                    "self_id": 20001,
                    "user_id": 10001,
                    "message_id": 91001,
                    "message": "好呀，八点出发！",
                }
            )
            sent_b = bot.wait_for_sent_count(2)
            assert _extract_first_text(sent_b[1]) == "【测试乙】测试乙收到你的回复啦"
            dm_a_msgs = _run_on_app_loop(
                client,
                container.timeline_service.list_messages(room_key="phone:dm:char_a"),
            )
            dm_b_msgs = _run_on_app_loop(
                client,
                container.timeline_service.list_messages(room_key="phone:dm:char_b"),
            )
            assert dm_a_msgs == []
            assert any(m["sender_type"] == "user" and m["content"] == "好呀，八点出发！" for m in dm_b_msgs)

            # B. TV share from char_a auto-switches focus to char_a (with forced 【测试甲】 prefix) -> immediate reply goes to char_a!
            char_a_tv_row = _run_on_app_loop(
                client,
                container.timeline_service.append_message(
                    channel="phone",
                    room_key="phone:dm:char_a",
                    sender_type="character",
                    sender_id="char_a",
                    visible_char_ids=["char_a"],
                    content="这个灯塔夜景视频超美",
                    metadata={
                        "tv_share": {
                            "title": "灯塔夜景延时",
                            "bvid": "BV1aa411c7mD",
                        }
                    },
                ),
            )
            char_a_tv_mid = int(char_a_tv_row["id"])
            before_tv = len(bot.sent_messages)
            _run_on_app_loop(
                client,
                container.ws_hub.broadcast(
                    "message.new",
                    {
                        "room_key": "phone:dm:char_a",
                        "channel": "phone",
                        "character_id": "char_a",
                        "message_id": char_a_tv_mid,
                        "message": {
                            "id": char_a_tv_mid,
                            "room_key": "phone:dm:char_a",
                            "sender_type": "character",
                            "sender_id": "char_a",
                            "sender_name": "测试甲",
                            "content": "这个灯塔夜景视频超美",
                            "metadata": {
                                "tv_share": {
                                    "title": "灯塔夜景延时",
                                    "bvid": "BV1aa411c7mD",
                                }
                            },
                        },
                    },
                ),
            )
            sent_tv = bot.wait_for_sent_count(before_tv + 1)
            tv_msg_text = _extract_first_text(sent_tv[before_tv])
            assert tv_msg_text.startswith("【测试甲】\n")
            assert "📺 灯塔夜景延时" in tv_msg_text
            char_a_tv_qq_id = sent_tv[before_tv]["message_id"]
            deadline = time.monotonic() + 2.0
            while svc._active_single_dm_char_id != "char_a" and time.monotonic() < deadline:
                time.sleep(0.02)
            assert svc._active_single_dm_char_id == "char_a"

            # Immediate unquoted reply goes to char_a!
            before_rep_a = len(bot.sent_messages)
            bot.send_event(
                {
                    "post_type": "message",
                    "message_type": "private",
                    "self_id": 20001,
                    "user_id": 10001,
                    "message_id": 91002,
                    "message": "我也超喜欢海边灯塔！",
                }
            )
            sent_rep_a = bot.wait_for_sent_count(before_rep_a + 1)
            assert _extract_first_text(sent_rep_a[before_rep_a]) == "【测试甲】测试甲收到你的回复啦"

            # C. Proactive message WITHOUT message_id from char_b updates focus + LRU char_id map!
            before_nomid = len(bot.sent_messages)
            res_nomid = _run_on_app_loop(
                client,
                svc.deliver_proactive(
                    record_id=102,
                    character_id="char_b",
                    character_name="测试乙",
                    message_id=None,
                    content="无ID兜底主动消息",
                    intent="life",
                    room_key="phone:dm:char_b",
                ),
            )
            assert res_nomid["delivered"] is True
            sent_nomid = bot.wait_for_sent_count(before_nomid + 1)
            assert _extract_first_text(sent_nomid[before_nomid]) == "【测试乙】无ID兜底主动消息"
            char_b_nomid_qq_id = sent_nomid[before_nomid]["message_id"]
            assert svc._active_single_dm_char_id == "char_b"
            assert svc.id_bridge.get_character_id("20001", char_b_nomid_qq_id) == "char_b"

            # D. voice_only audio bar from char_a updates focus to char_a!
            before_vo = len(bot.sent_messages)
            _run_on_app_loop(
                client,
                container.ws_hub.broadcast(
                    "message.new",
                    {
                        "room_key": "phone:dm:char_a",
                        "character_id": "char_a",
                        "message_id": 9201,
                        "message": {
                            "id": 9201,
                            "room_key": "phone:dm:char_a",
                            "sender_type": "character",
                            "sender_id": "char_a",
                            "sender_name": "测试甲",
                            "content": "纯语音条切焦测试",
                            "metadata": {"voice_only": True, "voice_text": "纯语音条切焦测试"},
                        },
                    },
                ),
            )
            time.sleep(0.05)
            # Pending voice_only has not delivered yet -> focus remains char_b
            assert svc._active_single_dm_char_id == "char_b"
            _run_on_app_loop(
                client,
                container.ws_hub.broadcast(
                    "message.audio_ready",
                    {
                        "room_key": "phone:dm:char_a",
                        "message_id": 9201,
                        "character_id": "char_a",
                        "audio_asset_id": "aud_focus_1",
                    },
                ),
            )
            sent_vo = bot.wait_for_sent_count(before_vo + 1)
            assert sent_vo[before_vo]["params"]["message"][0]["type"] == "record"
            deadline = time.monotonic() + 2.0
            while svc._active_single_dm_char_id != "char_a" and time.monotonic() < deadline:
                time.sleep(0.02)
            assert svc._active_single_dm_char_id == "char_a"

            # E. voice_only text fallback from char_b updates focus to char_b AND binds char_id!
            before_vfb = len(bot.sent_messages)
            _run_on_app_loop(
                client,
                container.ws_hub.broadcast(
                    "message.new",
                    {
                        "room_key": "phone:dm:char_b",
                        "character_id": "char_b",
                        "message_id": 9202,
                        "message": {
                            "id": 9202,
                            "room_key": "phone:dm:char_b",
                            "sender_type": "character",
                            "sender_id": "char_b",
                            "sender_name": "测试乙",
                            "content": "语音降级切焦测试",
                            "metadata": {"voice_only": True, "voice_text": "语音降级切焦测试"},
                        },
                    },
                ),
            )
            _run_on_app_loop(
                client,
                container.ws_hub.broadcast(
                    "message.audio_failed",
                    {
                        "room_key": "phone:dm:char_b",
                        "message_id": 9202,
                        "character_id": "char_b",
                        "error": "tts_down",
                    },
                ),
            )
            sent_vfb = bot.wait_for_sent_count(before_vfb + 1)
            assert _extract_first_text(sent_vfb[before_vfb]) == "【测试乙】语音降级切焦测试"
            char_b_vfb_qq_id = sent_vfb[before_vfb]["message_id"]
            deadline = time.monotonic() + 2.0
            while svc._active_single_dm_char_id != "char_b" and time.monotonic() < deadline:
                time.sleep(0.02)
            assert svc._active_single_dm_char_id == "char_b"

            # F. Big group (phone:group) messages MUST NOT hijack focus, MUST NOT write _qq_to_char,
            #    and quoting a phone:group message in private chat MUST NOT hijack focus or pass cross-room reply_to_message_id!
            grp_a_row = _run_on_app_loop(
                client,
                container.timeline_service.append_message(
                    channel="phone",
                    room_key="phone:group",
                    sender_type="character",
                    sender_id="char_a",
                    visible_char_ids=["char_a", "char_b"],
                    content="群里喊一声",
                ),
            )
            grp_a_mid = int(grp_a_row["id"])
            before_grp = len(bot.sent_messages)
            _run_on_app_loop(
                client,
                container.ws_hub.broadcast(
                    "message.new",
                    {
                        "room_key": "phone:group",
                        "character_id": "char_a",
                        "message_id": grp_a_mid,
                        "message": {
                            "id": grp_a_mid,
                            "room_key": "phone:group",
                            "sender_type": "character",
                            "sender_id": "char_a",
                            "sender_name": "测试甲",
                            "content": "群里喊一声",
                            "metadata": {},
                        },
                    },
                ),
            )
            sent_grp = bot.wait_for_sent_count(before_grp + 1)
            grp_a_qq_id = sent_grp[before_grp]["message_id"]
            deadline = time.monotonic() + 2.0
            while svc._bg_tasks and time.monotonic() < deadline:
                time.sleep(0.02)
            assert svc._active_single_dm_char_id == "char_b"
            assert svc.id_bridge.get_timeline_id("20001", grp_a_qq_id) == grp_a_mid
            assert svc.id_bridge.get_character_id("20001", grp_a_qq_id) is None
            assert _run_on_app_loop(
                client,
                svc._resolve_single_dm_quoted_character(bot_qq="20001", reply_qq_msg_id=grp_a_qq_id),
            ) == (None, None)

            # Also verify no-message_id phone:group proactive never writes _qq_to_char
            before_grp_nomid = len(bot.sent_messages)
            res_grp_nomid = _run_on_app_loop(
                client,
                svc.deliver_proactive(
                    record_id=103,
                    character_id="char_a",
                    character_name="测试甲",
                    message_id=None,
                    content="群里无ID广播",
                    room_key="phone:group",
                ),
            )
            assert res_grp_nomid["delivered"] is True
            sent_grp_nomid = bot.wait_for_sent_count(before_grp_nomid + 1)
            grp_nomid_qq_id = sent_grp_nomid[before_grp_nomid]["message_id"]
            assert svc._active_single_dm_char_id == "char_b"
            assert svc.id_bridge.get_character_id("20001", grp_nomid_qq_id) is None
            assert _run_on_app_loop(
                client,
                svc._resolve_single_dm_quoted_character(bot_qq="20001", reply_qq_msg_id=grp_nomid_qq_id),
            ) == (None, None)

            # Quoting a phone:group message in private chat keeps focus on char_b & strips cross-room reply_to_message_id!
            caplog.clear()
            before_q_grp = len(bot.sent_messages)
            with caplog.at_level("WARNING"):
                bot.send_event(
                    {
                        "post_type": "message",
                        "message_type": "private",
                        "self_id": 20001,
                        "user_id": 10001,
                        "message_id": 91008,
                        "message": [
                            {"type": "reply", "data": {"id": grp_a_qq_id}},
                            {"type": "text", "data": {"text": "私聊误引大群消息不该串人"}},
                        ],
                    }
                )
                sent_q_grp = bot.wait_for_sent_count(before_q_grp + 1)
            assert _extract_first_text(sent_q_grp[before_q_grp]) == "【测试乙】测试乙收到你的回复啦"
            assert svc._active_single_dm_char_id == "char_b"
            dm_b_after_qgrp = _run_on_app_loop(
                client,
                container.timeline_service.list_messages(room_key="phone:dm:char_b"),
            )
            qgrp_user_msg = [m for m in dm_b_after_qgrp if m["content"] == "私聊误引大群消息不该串人"][0]
            assert qgrp_user_msg["reply_to_message_id"] is None
            assert not any("retrying without reply target" in r.getMessage() for r in caplog.records)
            deadline = time.monotonic() + 2.0
            while svc._bg_tasks and time.monotonic() < deadline:
                time.sleep(0.02)

            # F2. Pure-image-only message (linked_qq_id is None) delivered to shared private window auto-follows focus!
            pure_img_png = _make_png((200, 90, 140))
            (settings.generated_images_dir / "gen_focus_only_1.png").write_bytes(pure_img_png)
            before_pure_img = len(bot.sent_messages)
            _run_on_app_loop(
                client,
                container.ws_hub.broadcast(
                    "message.image_ready",
                    {
                        "room_key": "phone:dm:char_a",
                        "message_id": 9208,
                        "character_id": "char_a",
                        "attachment": {
                            "id": "gen_focus_only_1",
                            "asset_id": "gen_focus_only_1",
                            "filename": "gen_focus_only_1.png",
                            "mime": "image/png",
                        },
                    },
                ),
            )
            sent_pure_img = bot.wait_for_sent_count(before_pure_img + 1)
            assert sent_pure_img[before_pure_img]["params"]["message"][0]["type"] == "image"
            pure_img_qq_id = sent_pure_img[before_pure_img]["message_id"]
            deadline = time.monotonic() + 2.0
            while svc._active_single_dm_char_id != "char_a" and time.monotonic() < deadline:
                time.sleep(0.02)
            assert svc._active_single_dm_char_id == "char_a"
            assert svc.id_bridge.get_character_id("20001", pure_img_qq_id) == "char_a"
            persisted_after_img = _run_on_app_loop(
                client,
                container.db.get_config(QQ_BRIDGE_RUNTIME_STATE_KEY),
            )
            assert persisted_after_img["active_single_dm_char_id"] == "char_a"

            # Reset focus back to char_b so Section G tests quoting char_a from focus=char_b
            _run_on_app_loop(client, svc._set_active_single_dm_char_id("char_b", reason="test_before_g"))
            assert svc._active_single_dm_char_id == "char_b"

            # G. Quote-reply precise routing (highest priority):
            #    Focus is currently char_b; user quotes char_a's TV share -> routes to phone:dm:char_a,
            #    preserves reply_to_message_id, AND switches & persists focus to char_a!
            before_qa = len(bot.sent_messages)
            bot.send_event(
                {
                    "post_type": "message",
                    "message_type": "private",
                    "self_id": 20001,
                    "user_id": 10001,
                    "message_id": 91010,
                    "message": [
                        {"type": "reply", "data": {"id": char_a_tv_qq_id}},
                        {"type": "text", "data": {"text": "引用回复灯塔视频"}},
                    ],
                }
            )
            sent_qa = bot.wait_for_sent_count(before_qa + 1)
            assert _extract_first_text(sent_qa[before_qa]) == "【测试甲】测试甲收到你的回复啦"
            assert svc._active_single_dm_char_id == "char_a"
            dm_a_after_q = _run_on_app_loop(
                client,
                container.timeline_service.list_messages(room_key="phone:dm:char_a"),
            )
            quoted_a_user = [m for m in dm_a_after_q if m["content"] == "引用回复灯塔视频"][0]
            assert quoted_a_user["reply_to_message_id"] == char_a_tv_mid

            # Quote-reply to char_b's NO-message_id proactive message -> routes to phone:dm:char_b via LRU char map!
            before_qb_nomid = len(bot.sent_messages)
            bot.send_event(
                {
                    "post_type": "message",
                    "message_type": "private",
                    "self_id": 20001,
                    "user_id": 10001,
                    "message_id": 91011,
                    "message": [
                        {"type": "reply", "data": {"id": char_b_nomid_qq_id}},
                        {"type": "text", "data": {"text": "引用无ID主动消息"}},
                    ],
                }
            )
            sent_qb_nomid = bot.wait_for_sent_count(before_qb_nomid + 1)
            assert _extract_first_text(sent_qb_nomid[before_qb_nomid]) == "【测试乙】测试乙收到你的回复啦"
            assert svc._active_single_dm_char_id == "char_b"

            # Wait for char_b's outbound WS task to finish before resetting focus to char_a
            deadline = time.monotonic() + 2.0
            while svc._bg_tasks and time.monotonic() < deadline:
                time.sleep(0.02)

            # Switch focus back to char_a, then quote char_b's voice_only fallback -> routes to char_b!
            _run_on_app_loop(client, svc._set_active_single_dm_char_id("char_a", reason="test_reset"))
            assert svc._active_single_dm_char_id == "char_a"
            before_qb_vfb = len(bot.sent_messages)
            bot.send_event(
                {
                    "post_type": "message",
                    "message_type": "private",
                    "self_id": 20001,
                    "user_id": 10001,
                    "message_id": 91012,
                    "message": [
                        {"type": "reply", "data": {"id": char_b_vfb_qq_id}},
                        {"type": "text", "data": {"text": "引用语音降级消息"}},
                    ],
                }
            )
            sent_qb_vfb = bot.wait_for_sent_count(before_qb_vfb + 1)
            assert _extract_first_text(sent_qb_vfb[before_qb_vfb]) == "【测试乙】测试乙收到你的回复啦"
            assert svc._active_single_dm_char_id == "char_b"
            deadline = time.monotonic() + 2.0
            while svc._bg_tasks and time.monotonic() < deadline:
                time.sleep(0.02)

            # H. Quote-reply to a DISABLED character MUST NEVER silently route to another character!
            _run_on_app_loop(
                client,
                container.db.execute_write("UPDATE characters SET enabled = 0 WHERE id = 'char_b'"),
            )
            _run_on_app_loop(client, svc.on_character_disabled("char_b"))
            dm_a_count_before = len(
                _run_on_app_loop(client, container.timeline_service.list_messages(room_key="phone:dm:char_a"))
            )
            dm_b_count_before = len(
                _run_on_app_loop(client, container.timeline_service.list_messages(room_key="phone:dm:char_b"))
            )

            caplog.clear()
            before_dis_q = len(bot.sent_messages)
            with caplog.at_level("INFO"):
                bot.send_event(
                    {
                        "post_type": "message",
                        "message_type": "private",
                        "self_id": 20001,
                        "user_id": 10001,
                        "message_id": 91020,
                        "message": [
                            {"type": "reply", "data": {"id": char_b_pro_qq_id}},
                            {"type": "text", "data": {"text": "小乙你还在吗？"}},
                        ],
                    }
                )
                sent_dis_q = bot.wait_for_sent_count(before_dis_q + 1)
            notice_text = _extract_first_text(sent_dis_q[before_dis_q])
            assert "测试乙" in notice_text
            assert "已停用封存" in notice_text
            assert "/列表" in notice_text
            assert any("is disabled" in r.getMessage() for r in caplog.records)

            # Neither char_a nor char_b received the blocked quote message
            assert (
                len(_run_on_app_loop(client, container.timeline_service.list_messages(room_key="phone:dm:char_a")))
                == dm_a_count_before
            )
            assert (
                len(_run_on_app_loop(client, container.timeline_service.list_messages(room_key="phone:dm:char_b")))
                == dm_b_count_before
            )

            # Even when ALL characters are disabled, quoting char_b still replies politely instead of silence!
            _run_on_app_loop(
                client,
                container.db.execute_write("UPDATE characters SET enabled = 0 WHERE id = 'char_a'"),
            )
            before_all_dis = len(bot.sent_messages)
            bot.send_event(
                {
                    "post_type": "message",
                    "message_type": "private",
                    "self_id": 20001,
                    "user_id": 10001,
                    "message_id": 91021,
                    "message": [
                        {"type": "reply", "data": {"id": char_b_pro_qq_id}},
                        {"type": "text", "data": {"text": "全员停用时引用测试乙"}},
                    ],
                }
            )
            sent_all_dis = bot.wait_for_sent_count(before_all_dis + 1)
            assert "测试乙" in _extract_first_text(sent_all_dis[before_all_dis])
            assert "已停用封存" in _extract_first_text(sent_all_dis[before_all_dis])
            bot.stop()
    finally:
        client.__exit__(None, None, None)


# ===========================================================================
# 9. 1A: Focus persistence across restart, on_character_disabled, & outbound disabled guard
# ===========================================================================


def test_single_bot_focus_persistence_on_character_disabled_and_outbound_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    client, settings, _stub_llm = _make_app_client(
        tmp_path,
        monkeypatch,
        llm_replies={
            "char_a": "测试甲回复",
            "char_b": "测试乙重启后收到啦",
        },
    )
    try:
        container = client.app.state.container
        svc: QqBridgeService = container.qq_bridge_service
        headers = _login_admin(client)
        token = client.post("/api/qq-bridge/token/rotate", headers=headers).json()["access_token"]
        client.put(
            "/api/qq-bridge/config",
            headers=headers,
            json={
                "enabled": True,
                "mode": "single_bot",
                "owner_qq_ids": ["10001"],
                "single_bot_qq": "20001",
                "single_default_char_id": "char_a",
                "single_allow_private_switch": True,
                "prefix_in_dm": False,
            },
        )
        raw_cfg_before = _run_on_app_loop(client, container.db.get_config(QQ_BRIDGE_CONFIG_KEY))
        assert raw_cfg_before["access_token_enc"]

        with client.websocket_connect(
            QQ_WS_ENDPOINT_PATH,
            headers={"Authorization": f"Bearer {token}", "X-Self-ID": "20001"},
        ) as ws:
            bot = MockOneBotWsClient(ws, bot_qq="20001")
            bot.wait_for_action("get_login_info")

            # A. /切 2 persists active_single_dm_char_id to independent qq_bridge_runtime_state key
            bot.send_event(
                {
                    "post_type": "message",
                    "message_type": "private",
                    "self_id": 20001,
                    "user_id": 10001,
                    "message_id": 93001,
                    "message": "/切 2",
                }
            )
            bot.wait_for_sent_count(1)
            runtime_state = _run_on_app_loop(
                client,
                container.db.get_config(QQ_BRIDGE_RUNTIME_STATE_KEY),
            )
            assert runtime_state["active_single_dm_char_id"] == "char_b"

            # Verify qq_bridge_config (and encrypted access_token_enc) was NOT rewritten/corrupted
            raw_cfg_after = _run_on_app_loop(client, container.db.get_config(QQ_BRIDGE_CONFIG_KEY))
            assert raw_cfg_after == raw_cfg_before

            # B. Simulate server restart: brand-new QqBridgeService lazily loads focus on status & inbound!
            async def _verify_restart_lazy_load() -> None:
                restarted_status_svc = QqBridgeService(
                    db=container.db,
                    settings=settings,
                    secrets=container.secrets,
                    turn_orchestrator=container.turn_orchestrator,
                    tts_service=container.tts_service,
                    ws_hub=container.ws_hub,
                )
                try:
                    assert restarted_status_svc._active_single_dm_char_id == ""
                    status_resp = await restarted_status_svc.get_status_response()
                    assert status_resp["runtime"]["active_single_dm_char_id"] == "char_b"
                finally:
                    await restarted_status_svc.aclose()

                restarted_inbound_svc = QqBridgeService(
                    db=container.db,
                    settings=settings,
                    secrets=container.secrets,
                    turn_orchestrator=container.turn_orchestrator,
                    tts_service=container.tts_service,
                    ws_hub=container.ws_hub,
                )
                try:
                    assert restarted_inbound_svc._active_single_dm_char_id == ""
                    await restarted_inbound_svc.handle_onebot_event(
                        "20001",
                        {
                            "post_type": "message",
                            "message_type": "private",
                            "self_id": 20001,
                            "user_id": 10001,
                            "message_id": 93002,
                            "message": "重启后直接发消息给上次角色",
                        },
                    )
                    assert restarted_inbound_svc._active_single_dm_char_id == "char_b"
                    deadline = time.monotonic() + 3.0
                    while time.monotonic() < deadline:
                        msgs = await container.timeline_service.list_messages(room_key="phone:dm:char_b")
                        if any(m["content"] == "重启后直接发消息给上次角色" for m in msgs):
                            break
                        await asyncio.sleep(0.02)
                    msgs_b = await container.timeline_service.list_messages(room_key="phone:dm:char_b")
                    msgs_a = await container.timeline_service.list_messages(room_key="phone:dm:char_a")
                    assert any(m["content"] == "重启后直接发消息给上次角色" for m in msgs_b)
                    assert msgs_a == []
                finally:
                    await restarted_inbound_svc.aclose()

            _run_on_app_loop(client, _verify_restart_lazy_load())

            # C. on_character_disabled: non-matching char keeps focus; matching char clears memory + DB!
            _run_on_app_loop(client, svc.on_character_disabled("char_a"))
            assert svc._active_single_dm_char_id == "char_b"

            caplog.clear()
            with caplog.at_level("INFO"):
                _run_on_app_loop(client, svc.on_character_disabled("char_b"))
            assert svc._active_single_dm_char_id == ""
            cleared_state = _run_on_app_loop(
                client,
                container.db.get_config(QQ_BRIDGE_RUNTIME_STATE_KEY),
            )
            assert cleared_state["active_single_dm_char_id"] == ""
            assert any("cleared active_single_dm_char_id=char_b" in r.getMessage() for r in caplog.records)

            # Also verify on_character_disabled works right after restart BEFORE lazy load!
            async def _verify_on_disabled_after_restart() -> None:
                await container.db.set_config(
                    QQ_BRIDGE_RUNTIME_STATE_KEY,
                    {"active_single_dm_char_id": "char_b", "updated_at": utc_now_iso()},
                )
                fresh_svc = QqBridgeService(
                    db=container.db,
                    settings=settings,
                    secrets=container.secrets,
                    turn_orchestrator=container.turn_orchestrator,
                    tts_service=container.tts_service,
                    ws_hub=container.ws_hub,
                )
                try:
                    assert fresh_svc._active_single_dm_char_id == ""
                    await fresh_svc.on_character_disabled("char_b")
                    assert fresh_svc._active_single_dm_char_id == ""
                    st = await container.db.get_config(QQ_BRIDGE_RUNTIME_STATE_KEY)
                    assert st["active_single_dm_char_id"] == ""
                finally:
                    await fresh_svc.aclose()

            _run_on_app_loop(client, _verify_on_disabled_after_restart())

            # D. Outbound disabled-character guard skips _handle_ws_message_new & deliver_proactive with INFO logs!
            _run_on_app_loop(
                client,
                container.db.execute_write("UPDATE characters SET enabled = 0 WHERE id = 'char_b'"),
            )
            sent_before_dis = len(bot.sent_messages)
            caplog.clear()
            with caplog.at_level("INFO"):
                _run_on_app_loop(
                    client,
                    container.ws_hub.broadcast(
                        "message.new",
                        {
                            "room_key": "phone:dm:char_b",
                            "character_id": "char_b",
                            "message_id": 9401,
                            "message": {
                                "id": 9401,
                                "room_key": "phone:dm:char_b",
                                "sender_type": "character",
                                "sender_id": "char_b",
                                "sender_name": "测试乙",
                                "content": "已停用角色绝不该发到QQ",
                                "metadata": {},
                            },
                        },
                    ),
                )
                res_dis_mid = _run_on_app_loop(
                    client,
                    svc.deliver_proactive(
                        record_id=201,
                        character_id="char_b",
                        character_name="测试乙",
                        message_id=9402,
                        content="已停用主动消息(有ID)",
                        room_key="phone:dm:char_b",
                    ),
                )
                res_dis_nomid = _run_on_app_loop(
                    client,
                    svc.deliver_proactive(
                        record_id=202,
                        character_id="char_b",
                        character_name="测试乙",
                        message_id=None,
                        content="已停用主动消息(无ID)",
                        room_key="phone:dm:char_b",
                    ),
                )
                deadline = time.monotonic() + 2.0
                while svc._outbound_delivery.get(9401) is not False and time.monotonic() < deadline:
                    time.sleep(0.02)
                assert svc._outbound_delivery.get(9401) is False

            assert res_dis_mid == {
                "delivered": False,
                "suppress_ntfy": False,
                "error": "character_disabled",
            }
            assert res_dis_nomid == {
                "delivered": False,
                "suppress_ntfy": False,
                "error": "character_disabled",
            }
            assert len(bot.sent_messages) == sent_before_dis
            assert any("character char_b is disabled" in r.getMessage() for r in caplog.records)
            bot.stop()
    finally:
        client.__exit__(None, None, None)


# ===========================================================================
# 10. 1B: Single-bot shared private window forced prefix vs single-char / dedicated DM group
# ===========================================================================


def test_single_bot_shared_private_prefix_enforcement_and_single_char_respect(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _settings, _stub_llm = _make_app_client(tmp_path, monkeypatch)
    try:
        container = client.app.state.container
        svc: QqBridgeService = container.qq_bridge_service
        headers = _login_admin(client)
        token = client.post("/api/qq-bridge/token/rotate", headers=headers).json()["access_token"]

        # Seed a third character char_c bound to a dedicated 2-person DM group 90003
        now = utc_now_iso()

        async def _seed_char_c() -> None:
            await container.db.execute_write(
                """
                INSERT INTO characters (
                  id, name, aliases_json, avatar_url, short_bio, persona_text,
                  default_routine_json, tts_provider, tts_voice_id, tts_config_json,
                  sort_order, enabled, created_at, updated_at
                )
                VALUES ('char_c', '测试丙', '[]', NULL, '测试简介', '测试人设', '{}', 'fish_audio', NULL, '{}', 3, 1, ?, ?)
                """,
                (now, now),
            )
            await container.db.execute_write(
                """
                INSERT OR REPLACE INTO character_states (
                  character_id, room_id, activity_text, mood_updated_at,
                  sleep_state, updated_at
                )
                VALUES ('char_c', 'home_kitchen', '看书', ?, 'awake', ?)
                """,
                (now, now),
            )

        _run_on_app_loop(client, _seed_char_c())

        client.put(
            "/api/qq-bridge/config",
            headers=headers,
            json={
                "enabled": True,
                "mode": "single_bot",
                "owner_qq_ids": ["10001"],
                "single_bot_qq": "20001",
                "single_default_char_id": "char_a",
                "single_dm_group_map": {"char_c": "90003"},
                "prefix_in_dm": False,
            },
        )

        with client.websocket_connect(
            QQ_WS_ENDPOINT_PATH,
            headers={"Authorization": f"Bearer {token}", "X-Self-ID": "20001"},
        ) as ws:
            bot = MockOneBotWsClient(ws, bot_qq="20001")
            bot.wait_for_action("get_login_info")

            # A. 2 unbound shared chars (char_a default + char_b) with prefix_in_dm=False:
            #    BOTH char_a and char_b MUST carry 【角色名】, while dedicated-group char_c respects prefix_in_dm=False!
            _run_on_app_loop(
                client,
                svc.deliver_proactive(
                    record_id=301,
                    character_id="char_a",
                    character_name="测试甲",
                    message_id=9501,
                    content="默认角色在多角色共享窗也带前缀",
                    room_key="phone:dm:char_a",
                ),
            )
            _run_on_app_loop(
                client,
                svc.deliver_proactive(
                    record_id=302,
                    character_id="char_c",
                    character_name="测试丙",
                    message_id=9502,
                    content="专属小群不强制带前缀",
                    room_key="phone:dm:char_c",
                ),
            )
            sent_a = bot.wait_for_sent_count(2)
            assert _extract_first_text(sent_a[0]) == "【测试甲】默认角色在多角色共享窗也带前缀"
            assert sent_a[1]["params"]["group_id"] == 90003
            assert _extract_first_text(sent_a[1]) == "专属小群不强制带前缀"
            # Dedicated 2-person DM group message MUST NOT hijack shared private window focus!
            assert svc._active_single_dm_char_id == "char_a"
            char_c_grp_qq_id = sent_a[1]["message_id"]

            # Quoting a char bound to single_dm_group_map in the shared private window does NOT hijack private route
            before_qc = len(bot.sent_messages)
            bot.send_event(
                {
                    "post_type": "message",
                    "message_type": "private",
                    "self_id": 20001,
                    "user_id": 10001,
                    "message_id": 95010,
                    "message": [
                        {"type": "reply", "data": {"id": char_c_grp_qq_id}},
                        {"type": "text", "data": {"text": "在私聊窗误引专属小群角色"}},
                    ],
                }
            )
            bot.wait_for_sent_count(before_qc + 1)
            assert svc._active_single_dm_char_id == "char_a"
            dm_c_msgs = _run_on_app_loop(
                client,
                container.timeline_service.list_messages(room_key="phone:dm:char_c"),
            )
            assert dm_c_msgs == []

            # B. Disable char_b -> only 1 unbound char (char_a) remains in shared private window!
            #    Now char_a respects prefix_in_dm=False (no prefix), and prefix_in_dm=True (with prefix)!
            _run_on_app_loop(
                client,
                container.db.execute_write("UPDATE characters SET enabled = 0 WHERE id = 'char_b'"),
            )
            before_single = len(bot.sent_messages)
            _run_on_app_loop(
                client,
                svc.deliver_proactive(
                    record_id=303,
                    character_id="char_a",
                    character_name="测试甲",
                    message_id=9503,
                    content="仅剩1位共享角色时不带前缀",
                    room_key="phone:dm:char_a",
                ),
            )
            sent_b = bot.wait_for_sent_count(before_single + 1)
            assert _extract_first_text(sent_b[before_single]) == "仅剩1位共享角色时不带前缀"

            client.put("/api/qq-bridge/config", headers=headers, json={"prefix_in_dm": True})
            before_pref_on = len(bot.sent_messages)
            _run_on_app_loop(
                client,
                svc.deliver_proactive(
                    record_id=304,
                    character_id="char_a",
                    character_name="测试甲",
                    message_id=9504,
                    content="开启prefix_in_dm后单角色也带前缀",
                    room_key="phone:dm:char_a",
                ),
            )
            _run_on_app_loop(
                client,
                svc.deliver_proactive(
                    record_id=305,
                    character_id="char_c",
                    character_name="测试丙",
                    message_id=9505,
                    content="开启prefix_in_dm后专属小群也带前缀",
                    room_key="phone:dm:char_c",
                ),
            )
            sent_c = bot.wait_for_sent_count(before_pref_on + 2)
            assert _extract_first_text(sent_c[before_pref_on]) == "【测试甲】开启prefix_in_dm后单角色也带前缀"
            assert _extract_first_text(sent_c[before_pref_on + 1]) == "【测试丙】开启prefix_in_dm后专属小群也带前缀"
            bot.stop()
    finally:
        client.__exit__(None, None, None)
