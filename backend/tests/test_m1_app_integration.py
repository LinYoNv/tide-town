from __future__ import annotations

import json
import struct
import zlib
from pathlib import Path

import httpx
import pytest
import respx
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


def _make_minimal_png() -> bytes:
    def _chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    idat = zlib.compress(b"\x00\xff\x00\x00")
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def _parse_sse_events(text: str) -> list[dict]:
    events: list[dict] = []
    for block in text.split("\n\n"):
        for line in block.splitlines():
            if line.startswith("data: "):
                raw = line[6:].strip()
                if raw:
                    events.append(json.loads(raw))
    return events


def _sse_openai_body(content: str, thought: str = "") -> bytes:
    chunks = []
    if thought:
        chunks.append(
            "data: "
            + json.dumps(
                {"choices": [{"delta": {"reasoning_content": thought}, "finish_reason": None}]},
                ensure_ascii=False,
            )
            + "\n\n"
        )
    chunks.append(
        "data: "
        + json.dumps(
            {"choices": [{"delta": {"content": content}, "finish_reason": None}]},
            ensure_ascii=False,
        )
        + "\n\n"
    )
    chunks.append(
        "data: "
        + json.dumps(
            {
                "choices": [{"delta": {}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 24, "total_tokens": 144},
            },
            ensure_ascii=False,
        )
        + "\n\n"
    )
    chunks.append("data: [DONE]\n\n")
    return "".join(chunks).encode("utf-8")


@pytest.mark.asyncio
async def test_full_m1_app_assembly_end_to_end(tmp_path: Path) -> None:
    dist_dir = tmp_path / "dist"
    dist_dir.mkdir()
    (dist_dir / "index.html").write_text("<!doctype html><html><body>RP_TOWN_SPA</body></html>", encoding="utf-8")

    settings = Settings(
        data_dir=tmp_path / "data",
        admin_password="LeadTestPassword!1",
        frontend_dist_dir=dist_dir,
    )
    app = create_app(settings)

    with TestClient(app) as client:
        # 1. Public health + SPA fallback + unauthenticated 401 across all protected routes
        assert client.get("/api/health").status_code == 200
        for spa_path in ("/", "/prompt", "/town/home", "/phone/char_a", "/characters", "/wardrobe", "/settings"):
            r = client.get(spa_path)
            assert r.status_code == 200
            assert "RP_TOWN_SPA" in r.text

        assert client.get("/api/does-not-exist").status_code == 404

        protected_gets = [
            "/api/auth/me",
            "/api/system/config",
            "/api/places",
            "/api/providers",
            "/api/model-routes",
            "/api/characters",
            "/api/traces/latest-chat",
            "/api/prompt-slots",
            "/api/chat/timeline",
        ]
        for path in protected_gets:
            resp = client.get(path)
            assert resp.status_code == 401, f"Expected 401 for unauthenticated GET {path}, got {resp.status_code}"

        # 2. Login & 30-day HttpOnly cookie + base64url token
        login_res = client.post(
            "/api/auth/login",
            json={"password": "LeadTestPassword!1", "device_name": "lead-test", "issue_token": True},
        )
        assert login_res.status_code == 200
        login_data = login_res.json()
        assert login_data["authenticated"] is True
        assert login_data["token"] is not None
        assert "rp_town_session" in client.cookies

        me_res = client.get("/api/auth/me")
        assert me_res.status_code == 200
        assert me_res.json()["authenticated"] is True

        # 3. Create provider (encrypted key, never returned) + set chat_main
        prov_res = client.post(
            "/api/providers",
            json={
                "id": "prov_mock_tunnel",
                "name": "Mock Relay Tunnel",
                "protocol": "openai_chat",
                "base_url": "http://mock-relay.local:8080/v1",
                "api_key": "sk-test-secret-9988",
                "is_aether_tunnel": True,
                "models": ["gemini-rp-pro"],
            },
        )
        assert prov_res.status_code == 201
        prov_json = prov_res.json()
        assert prov_json["has_key"] is True
        assert prov_json["key_hint"] == "****9988"
        assert "sk-test-secret-9988" not in json.dumps(prov_json)
        assert b"sk-test-secret-9988" not in settings.db_path.read_bytes()

        route_res = client.put(
            "/api/model-routes",
            json={"routes": [{"purpose": "chat_main", "provider_id": "prov_mock_tunnel", "model_id": "gemini-rp-pro"}]},
        )
        assert route_res.status_code == 200

        # 4. Create 2 characters: char_a in home_living (same as user), char_b in cafe_window
        raw_persona = "\n  你是林小雨，温柔细心。不要删掉前导换行与尾随空格！  "
        c_a = client.post(
            "/api/characters",
            json={
                "id": "char_a",
                "name": "林小雨",
                "persona_text": raw_persona,
                "room_id": "home_living",
            },
        )
        assert c_a.status_code == 201
        assert c_a.json()["persona_text"] == raw_persona

        c_b = client.post(
            "/api/characters",
            json={
                "id": "char_b",
                "name": "苏晚晴",
                "persona_text": "你是苏晚晴，安静爱看书。",
                "room_id": "cafe_window",
            },
        )
        assert c_b.status_code == 201

        # 5. Same-room phone guard blocks phone DM to char_a (both in home_living)
        blocked_phone = client.post(
            "/api/chat/send",
            json={
                "channel": "phone",
                "room_key": "phone:dm:char_a",
                "content": "喂，在干嘛",
                "visible_char_ids": ["char_a"],
            },
        )
        assert blocked_phone.status_code == 409
        assert blocked_phone.json()["error"]["code"] == "ERR_CHARACTER_IN_SAME_ROOM"

        # 6. Upload real PNG & chat in_person with char_a; verify multimodal + trace sanitization + isolation
        up_res = client.post(
            "/api/chat/uploads",
            files={"file": ("candy.png", _make_minimal_png(), "image/png")},
        )
        assert up_res.status_code == 200
        upload_id = up_res.json()["id"]

        captured_bodies: list[dict] = []

        with respx.mock(assert_all_called=False) as mock:
            def _handler(request: httpx.Request) -> httpx.Response:
                body = json.loads(request.content.decode("utf-8"))
                captured_bodies.append(body)
                return httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=_sse_openai_body("我记住啦，你藏了一颗蓝草莓糖。", "心里暗暗记下这颗蓝草莓糖。"),
                )

            mock.post("http://mock-relay.local:8080/v1/chat/completions").mock(side_effect=_handler)

            in_person_res = client.post(
                "/api/chat/send",
                json={
                    "channel": "in_person",
                    "room_key": "room:home_living",
                    "room_id": "home_living",
                    "content": "我藏了一颗蓝草莓糖，看这张图",
                    "attachment_ids": [upload_id],
                    "visible_char_ids": ["char_a"],
                },
            )
            assert in_person_res.status_code == 200
            events = _parse_sse_events(in_person_res.text)
            assert any(e.get("type") == "character_done" for e in events)

            # Verify latest-chat trace has redacted headers + omitted base64 + verbatim persona at index 0
            latest_resp = client.get("/api/traces/latest-chat").json()
            latest = latest_resp["trace"] if isinstance(latest_resp, dict) and "trace" in latest_resp else latest_resp
            assert latest is not None
            assert latest["purpose"] == "chat_main"
            wire_str = json.dumps(latest["wire_request"], ensure_ascii=False)
            assert "IMAGE_BASE64_OMITTED" in wire_str
            assert "sk-test-secret-9988" not in wire_str
            sys_msg = latest["wire_request"]["body"]["messages"][0]["content"]
            assert sys_msg.startswith(raw_persona)

            # Move user to home_my_bedroom -> phone DM to char_a now allowed & sees "蓝草莓糖"
            move_res = client.post("/api/map/move-user", json={"room_id": "home_my_bedroom"})
            assert move_res.status_code == 200

            phone_a = client.post(
                "/api/chat/send",
                json={
                    "channel": "phone",
                    "room_key": "phone:dm:char_a",
                    "content": "我刚才藏了什么糖？",
                    "visible_char_ids": ["char_a"],
                },
            )
            assert phone_a.status_code == 200
            assert "蓝草莓糖" in json.dumps(captured_bodies[-1], ensure_ascii=False)

            # Phone DM to char_b MUST NOT see "蓝草莓糖"
            phone_b = client.post(
                "/api/chat/send",
                json={
                    "channel": "phone",
                    "room_key": "phone:dm:char_b",
                    "content": "我藏了什么糖？",
                    "visible_char_ids": ["char_b"],
                },
            )
            assert phone_b.status_code == 200
            assert "蓝草莓糖" not in json.dumps(captured_bodies[-1], ensure_ascii=False)
