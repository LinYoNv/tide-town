"""Targeted UX-fix integration tests for Fig 3 (parallel/serial multi-char replies)
and Fig 4 (decoupled background generation surviving REAL TCP/SSE disconnect, live active drafts, WS resume, explicit stop).
"""

from __future__ import annotations

import asyncio
import json
import socket
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

import httpx
import pytest
import respx
import uvicorn
from httpx import ASGITransport, AsyncClient

from app.config import Settings
from app.main import create_app


def _parse_sse_events(text: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for block in text.split("\n\n"):
        for line in block.splitlines():
            if line.startswith("data: "):
                raw = line[6:].strip()
                if raw:
                    events.append(json.loads(raw))
    return events


def _openai_sse_chunk(
    *,
    content: str | None = None,
    thought: str | None = None,
    finish_reason: str | None = None,
) -> bytes:
    delta: dict[str, Any] = {}
    if thought is not None:
        delta["reasoning_content"] = thought
    if content is not None:
        delta["content"] = content
    payload: dict[str, Any] = {
        "choices": [{"delta": delta, "finish_reason": finish_reason}],
    }
    if finish_reason == "stop":
        payload["usage"] = {
            "prompt_tokens": 90,
            "completion_tokens": 20,
            "total_tokens": 110,
        }
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")


class _DelayedAsyncSSEStream(httpx.AsyncByteStream):
    """Real async streaming body supporting timed delays or deterministic asyncio.Event gates."""

    def __init__(
        self,
        steps: list[tuple[float, asyncio.Event | None, bytes]],
        on_start: Any = None,
        on_end: Any = None,
    ) -> None:
        self._steps = steps
        self._on_start = on_start
        self._on_end = on_end

    async def __aiter__(self) -> AsyncIterator[bytes]:
        if callable(self._on_start):
            self._on_start()
        try:
            for delay_s, gate, chunk in self._steps:
                if delay_s > 0:
                    await asyncio.sleep(delay_s)
                if gate is not None:
                    await gate.wait()
                yield chunk
        finally:
            if callable(self._on_end):
                self._on_end()

    async def aclose(self) -> None:
        return


async def _bootstrap_auth_and_provider(client: AsyncClient) -> dict[str, str]:
    login_res = await client.post(
        "/api/auth/login",
        json={
            "password": "UxFixTestPassword!9",
            "device_name": "ux-test",
            "issue_token": True,
        },
    )
    assert login_res.status_code == 200
    token = login_res.json()["token"]
    headers = {"Authorization": f"Bearer {token}"}

    p_main = await client.post(
        "/api/providers",
        headers=headers,
        json={
            "id": "prov_main",
            "name": "Mock Main",
            "protocol": "openai_chat",
            "base_url": "http://mock-ux-main.local:8080/v1",
            "api_key": "sk-ux-main-1111",
            "is_aether_tunnel": True,
            "models": ["rp-ux-pro"],
        },
    )
    assert p_main.status_code == 201

    routes_res = await client.put(
        "/api/model-routes",
        headers=headers,
        json={
            "routes": [
                {"purpose": "chat_main", "provider_id": "prov_main", "model_id": "rp-ux-pro"},
            ]
        },
    )
    assert routes_res.status_code == 200
    return headers


@asynccontextmanager
async def _running_ux_app(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> AsyncIterator[tuple[Any, Any, AsyncClient, dict[str, str]]]:
    monkeypatch.setenv("RP_TOWN_DISABLE_SCHEDULER", "1")
    dist_dir = tmp_path / "dist"
    dist_dir.mkdir(exist_ok=True)
    (dist_dir / "index.html").write_text("<!doctype html><html><body>RP_TOWN</body></html>", encoding="utf-8")

    settings = Settings(
        data_dir=tmp_path / "data",
        admin_password="UxFixTestPassword!9",
        frontend_dist_dir=dist_dir,
    )
    app = create_app(settings)

    async with app.router.lifespan_context(app):
        container = app.state.container
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            headers = await _bootstrap_auth_and_provider(client)
            yield app, container, client, headers


@asynccontextmanager
async def _running_live_uvicorn_app(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> AsyncIterator[tuple[Any, Any, str, AsyncClient, dict[str, str]]]:
    """Run real uvicorn HTTP server on an ephemeral 127.0.0.1:0 port so SSE disconnect tests
    exercise the genuine TCP socket close -> uvicorn http.disconnect -> Starlette StreamingResponse path.
    """
    monkeypatch.setenv("RP_TOWN_DISABLE_SCHEDULER", "1")
    dist_dir = tmp_path / "dist"
    dist_dir.mkdir(exist_ok=True)
    (dist_dir / "index.html").write_text("<!doctype html><html><body>RP_TOWN</body></html>", encoding="utf-8")

    settings = Settings(
        data_dir=tmp_path / "data",
        admin_password="UxFixTestPassword!9",
        frontend_dist_dir=dist_dir,
    )
    app = create_app(settings)

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    sock.listen(16)
    port = int(sock.getsockname()[1])

    config = uvicorn.Config(
        app=app,
        host="127.0.0.1",
        port=port,
        log_level="warning",
        access_log=False,
    )
    server = uvicorn.Server(config)
    server.install_signal_handlers = lambda: None  # type: ignore[method-assign]
    serve_task = asyncio.create_task(server.serve(sockets=[sock]))

    try:
        deadline = time.monotonic() + 5.0
        while not server.started:
            if serve_task.done():
                raise RuntimeError(f"Live uvicorn server exited early: {serve_task.exception()}")
            if time.monotonic() > deadline:
                raise TimeoutError("Timed out waiting for live uvicorn server startup")
            await asyncio.sleep(0.02)

        base_url = f"http://127.0.0.1:{port}"
        container = app.state.container
        async with AsyncClient(base_url=base_url, timeout=10.0, trust_env=False) as client:
            headers = await _bootstrap_auth_and_provider(client)
            yield app, container, base_url, client, headers
    finally:
        server.should_exit = True
        try:
            await asyncio.wait_for(serve_task, timeout=5.0)
        except asyncio.TimeoutError:
            serve_task.cancel()
            await asyncio.gather(serve_task, return_exceptions=True)
        try:
            sock.close()
        except OSError:
            pass


async def _seed_pair(
    client: AsyncClient,
    headers: dict[str, str],
    *,
    room_a: str = "home_living",
    room_b: str = "home_living",
) -> None:
    r_a = await client.post(
        "/api/characters",
        headers=headers,
        json={
            "id": "char_a",
            "name": "林小雨",
            "aliases": ["小雨"],
            "short_bio": "温柔细心，爱喝热可可",
            "persona_text": "你是林小雨，温柔细心，和{{user}}住在小镇里。",
            "room_id": room_a,
        },
    )
    assert r_a.status_code == 201

    r_b = await client.post(
        "/api/characters",
        headers=headers,
        json={
            "id": "char_b",
            "name": "苏晚晴",
            "aliases": ["晚晴"],
            "short_bio": "冷静幽默，喜欢阅读与手冲咖啡",
            "persona_text": "你是苏晚晴，冷静幽默，喜欢阅读与手冲咖啡。",
            "room_id": room_b,
        },
    )
    assert r_b.status_code == 201


# ---------------------------------------------------------------------------
# 1. Config default, strict validation, and auth guards for new chat endpoints
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_multi_char_reply_mode_config_and_new_chat_endpoint_auth(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with _running_ux_app(tmp_path, monkeypatch) as (_app, container, client, headers):
        # Unauthenticated calls to new endpoints MUST return 401
        client.cookies.clear()
        unauth_active = await client.get("/api/chat/active?room_key=phone:dm:char_a")
        assert unauth_active.status_code == 401
        unauth_stop = await client.post("/api/chat/stop", json={"room_key": "phone:dm:char_a"})
        assert unauth_stop.status_code == 401

        # Default config must expose multi_char_reply_mode == "serial"
        cfg_resp = await client.get("/api/system/config", headers=headers)
        assert cfg_resp.status_code == 200
        assert cfg_resp.json()["multi_char_reply_mode"] == "serial"
        assert await container.db.get_config("multi_char_reply_mode") == "serial"

        # Valid transitions: serial -> parallel -> serial
        to_parallel = await client.put(
            "/api/system/config",
            headers=headers,
            json={"multi_char_reply_mode": "parallel"},
        )
        assert to_parallel.status_code == 200
        assert to_parallel.json()["multi_char_reply_mode"] == "parallel"
        assert await container.db.get_config("multi_char_reply_mode") == "parallel"

        to_serial = await client.put(
            "/api/system/config",
            headers=headers,
            json={"multi_char_reply_mode": "serial"},
        )
        assert to_serial.status_code == 200
        assert to_serial.json()["multi_char_reply_mode"] == "serial"
        assert await container.db.get_config("multi_char_reply_mode") == "serial"

        # Invalid values MUST be rejected atomically with 400 ERR_INVALID_CONFIG
        for bad_val in ("auto", "PARALLEL", "serial ", "", 123, True, None):
            bad = await client.put(
                "/api/system/config",
                headers=headers,
                json={"multi_char_reply_mode": bad_val},
            )
            assert bad.status_code == 400, f"Expected 400 for invalid value {bad_val!r}"
            assert bad.json()["error"]["code"] == "ERR_INVALID_CONFIG"
        assert await container.db.get_config("multi_char_reply_mode") == "serial"

        # Missing config row MUST fall back cleanly to "serial" across API & TurnOrchestrator
        await container.db.execute_write(
            "DELETE FROM system_config WHERE key = ?",
            ("multi_char_reply_mode",),
        )
        fallback_cfg = await client.get("/api/system/config", headers=headers)
        assert fallback_cfg.status_code == 200
        assert fallback_cfg.json()["multi_char_reply_mode"] == "serial"
        assert await container.turn_orchestrator._get_multi_char_reply_mode() == "serial"

        # Blank room_key validation & idle active/stop responses
        assert (await client.get("/api/chat/active?room_key=%20%20", headers=headers)).status_code == 400
        assert (await client.post("/api/chat/stop", headers=headers, json={"room_key": "   "})).status_code == 400

        idle_active = await client.get("/api/chat/active?room_key=phone:dm:char_a", headers=headers)
        assert idle_active.status_code == 200
        assert idle_active.json() == {
            "active": False,
            "room_key": "phone:dm:char_a",
            "run_id": None,
            "drafts": [],
        }

        idle_stop = await client.post("/api/chat/stop", headers=headers, json={"room_key": "phone:dm:char_a"})
        assert idle_stop.status_code == 200
        assert idle_stop.json() == {
            "ok": True,
            "stopped": False,
            "room_key": "phone:dm:char_a",
            "stopped_count": 0,
        }


# ---------------------------------------------------------------------------
# 2. Fig 3: Dual-character true concurrent upstream requests + isolation + serial toggle
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_fig3_dual_room_parallel_concurrent_upstream_isolation_and_serial_toggle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with _running_ux_app(tmp_path, monkeypatch) as (_app, container, client, headers):
        await _seed_pair(client, headers, room_a="home_living", room_b="home_living")

        # Seed strictly isolated core cards so we verify zero cross-leak during parallel prompt composition
        assert (
            await client.post(
                "/api/memories/core-cards",
                headers=headers,
                json={
                    "character_id": "char_a",
                    "label": "小雨私密卡片",
                    "kind": "profile",
                    "content": "只有小雨知道的秘密_ALPHA_8801",
                    "priority": 90,
                },
            )
        ).status_code == 201
        assert (
            await client.post(
                "/api/memories/core-cards",
                headers=headers,
                json={
                    "character_id": "char_b",
                    "label": "晚晴私密卡片",
                    "kind": "profile",
                    "content": "只有晚晴知道的秘密_BETA_9902",
                    "priority": 90,
                },
            )
        ).status_code == 201

        ws_frames: list[dict[str, Any]] = []

        class _CaptureWS:
            async def send_json(self, data: dict[str, Any]) -> None:
                ws_frames.append(data)

        ws_client = container.ws_hub.register(_CaptureWS(), client_type="web")

        try:
            # --- Part A: Default "serial" mode (NO config set!) -> speaker #2 MUST see speaker #1's persisted reply! ---
            default_cfg = await client.get("/api/system/config", headers=headers)
            assert default_cfg.status_code == 200
            assert default_cfg.json()["multi_char_reply_mode"] == "serial"

            serial_records: list[dict[str, Any]] = []

            def _serial_handler(request: httpx.Request) -> httpx.Response:
                body = json.loads(request.content.decode("utf-8"))
                sys_prompt = str(body["messages"][0]["content"])
                cid = "char_a" if sys_prompt.startswith("你是林小雨") else "char_b"
                rec: dict[str, Any] = {"char_id": cid, "body": body, "start": None, "end": None}
                serial_records.append(rec)
                reply_txt = (
                    "晚晴先说：暗号_SERIAL_42！"
                    if cid == "char_b"
                    else "小雨接梗：听见暗号_SERIAL_42啦！"
                )
                stream = _DelayedAsyncSSEStream(
                    steps=[
                        (0.08, None, _openai_sse_chunk(content=reply_txt)),
                        (0.0, None, _openai_sse_chunk(finish_reason="stop")),
                        (0.0, None, b"data: [DONE]\n\n"),
                    ],
                    on_start=lambda: rec.__setitem__("start", time.monotonic()),
                    on_end=lambda: rec.__setitem__("end", time.monotonic()),
                )
                return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=stream)

            with respx.mock(assert_all_called=False) as mock:
                mock.post("http://mock-ux-main.local:8080/v1/chat/completions").mock(
                    side_effect=_serial_handler
                )
                ser_resp = await client.post(
                    "/api/chat/send",
                    headers=headers,
                    json={
                        "channel": "in_person",
                        "room_key": "room:home_living",
                        "room_id": "home_living",
                        "content": "苏晚晴 和 林小雨 轮流说一句",
                        "visible_char_ids": ["char_a", "char_b"],
                    },
                )

            assert ser_resp.status_code == 200
            ser_evts = _parse_sse_events(ser_resp.text)
            ser_air_evt = next(e for e in ser_evts if e["type"] == "air_decision")
            assert ser_air_evt["reply_mode"] == "serial"
            assert len(serial_records) == 2
            assert [r["char_id"] for r in serial_records] == ["char_b", "char_a"]
            assert serial_records[1]["start"] >= serial_records[0]["end"]
            assert "暗号_SERIAL_42" in json.dumps(serial_records[1]["body"], ensure_ascii=False)

            # --- Part B: Explicitly opt in to "parallel" mode (0.35s per upstream -> total < 0.60s, overlapping!) ---
            assert (
                await client.put(
                    "/api/system/config",
                    headers=headers,
                    json={"multi_char_reply_mode": "parallel"},
                )
            ).status_code == 200
            ws_frames.clear()

            parallel_records: list[dict[str, Any]] = []

            def _parallel_handler(request: httpx.Request) -> httpx.Response:
                body = json.loads(request.content.decode("utf-8"))
                sys_prompt = str(body["messages"][0]["content"])
                cid = "char_a" if sys_prompt.startswith("你是林小雨") else "char_b"
                rec: dict[str, Any] = {
                    "char_id": cid,
                    "body": body,
                    "start": None,
                    "end": None,
                }
                parallel_records.append(rec)

                thought_txt = "小雨心想先泡可可" if cid == "char_a" else "晚晴心想整理书签"
                part1 = "小雨在泡热可可，" if cid == "char_a" else "晚晴在看小说，"
                part2 = "马上就来！" if cid == "char_a" else "顺便煮咖啡！"

                stream = _DelayedAsyncSSEStream(
                    steps=[
                        (0.17, None, _openai_sse_chunk(thought=thought_txt)),
                        (0.01, None, _openai_sse_chunk(content=part1)),
                        (0.17, None, _openai_sse_chunk(content=part2)),
                        (0.0, None, _openai_sse_chunk(finish_reason="stop")),
                        (0.0, None, b"data: [DONE]\n\n"),
                    ],
                    on_start=lambda: rec.__setitem__("start", time.monotonic()),
                    on_end=lambda: rec.__setitem__("end", time.monotonic()),
                )
                return httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    stream=stream,
                )

            with respx.mock(assert_all_called=False) as mock:
                mock.post("http://mock-ux-main.local:8080/v1/chat/completions").mock(
                    side_effect=_parallel_handler
                )

                t0 = time.monotonic()
                resp = await client.post(
                    "/api/chat/send",
                    headers=headers,
                    json={
                        "channel": "in_person",
                        "room_key": "room:home_living",
                        "room_id": "home_living",
                        "content": "你俩在干啥呢",
                        "visible_char_ids": ["char_a", "char_b"],
                    },
                )
                elapsed = time.monotonic() - t0

            assert resp.status_code == 200
            assert len(parallel_records) == 2
            assert elapsed < 0.60, (
                f"Expected true concurrent execution (<0.60s for two 0.35s streams), got {elapsed:.3f}s"
            )
            # Proof of true upstream overlap: 2nd upstream request started BEFORE 1st finished!
            first_end = min(r["end"] for r in parallel_records)
            second_start = max(r["start"] for r in parallel_records)
            assert second_start < first_end, (
                f"Expected 2nd upstream request to start ({second_start:.4f}) before 1st ended ({first_end:.4f})"
            )

            # Strict isolation check across concurrent prompt builds
            rec_a = next(r for r in parallel_records if r["char_id"] == "char_a")
            rec_b = next(r for r in parallel_records if r["char_id"] == "char_b")
            dump_a = json.dumps(rec_a["body"], ensure_ascii=False)
            dump_b = json.dumps(rec_b["body"], ensure_ascii=False)
            assert "秘密_ALPHA_8801" in dump_a and "秘密_BETA_9902" not in dump_a
            assert "秘密_BETA_9902" in dump_b and "秘密_ALPHA_8801" not in dump_b

            # Verify SSE events carry accurate character_id & zero cross-talk
            evts = _parse_sse_events(resp.text)
            air_evt = next(e for e in evts if e["type"] == "air_decision")
            assert air_evt["targets"] == ["char_a", "char_b"]
            assert air_evt["reply_mode"] == "parallel"

            done_by_char = {
                e["character_id"]: e
                for e in evts
                if e["type"] == "character_done" and not e.get("silent")
            }
            assert set(done_by_char.keys()) == {"char_a", "char_b"}
            assert done_by_char["char_a"]["content"] == "小雨在泡热可可，马上就来！"
            assert done_by_char["char_b"]["content"] == "晚晴在看小说，顺便煮咖啡！"

            # Verify both persisted in DB & both read cursors advanced
            tl = (await client.get("/api/chat/timeline?room_key=room:home_living", headers=headers)).json()["messages"]
            char_msgs = {m["sender_id"]: m for m in tl if m["sender_type"] == "character"}
            assert char_msgs["char_a"]["content"] == "小雨在泡热可可，马上就来！"
            assert char_msgs["char_b"]["content"] == "晚晴在看小说，顺便煮咖啡！"

            for cid in ("char_a", "char_b"):
                cur = await container.db.fetchone(
                    "SELECT last_seen_seq FROM character_read_cursors WHERE character_id = ? AND scope_key = 'room:home_living'",
                    (cid,),
                )
                assert cur is not None and int(cur["last_seen_seq"]) >= int(char_msgs[cid]["seq"])

            # Verify WS frames mirrored parallel stream cleanly
            ws_types = [f["type"] for f in ws_frames]
            assert ws_types.count("chat.character_start") == 2
            assert ws_types.count("chat.character_done") == 2
            assert ws_types.count("message.new") == 2
            assert ws_types.count("chat.done") == 1
            assert any(f["type"] == "chat.delta" and f["character_id"] == "char_a" and f["kind"] == "content" for f in ws_frames)
            assert any(f["type"] == "chat.delta" and f["character_id"] == "char_b" and f["kind"] == "content" for f in ws_frames)

            # --- Part C: Partial failure isolation in explicit parallel mode (char_a fails, char_b still persists!) ---
            def _partial_error_handler(request: httpx.Request) -> httpx.Response:
                body = json.loads(request.content.decode("utf-8"))
                sys_prompt = str(body["messages"][0]["content"])
                if sys_prompt.startswith("你是林小雨"):
                    return httpx.Response(502, json={"error": {"message": "upstream boom"}})
                stream = _DelayedAsyncSSEStream(
                    steps=[
                        (0.05, None, _openai_sse_chunk(content="晚晴依然稳稳回复成功！")),
                        (0.0, None, _openai_sse_chunk(finish_reason="stop")),
                        (0.0, None, b"data: [DONE]\n\n"),
                    ]
                )
                return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=stream)

            ws_frames.clear()
            with respx.mock(assert_all_called=False) as mock:
                mock.post("http://mock-ux-main.local:8080/v1/chat/completions").mock(
                    side_effect=_partial_error_handler
                )
                err_resp = await client.post(
                    "/api/chat/send",
                    headers=headers,
                    json={
                        "channel": "in_person",
                        "room_key": "room:home_living",
                        "room_id": "home_living",
                        "content": "你们俩再回应一句",
                        "visible_char_ids": ["char_a", "char_b"],
                    },
                )

            assert err_resp.status_code == 200
            err_evts = _parse_sse_events(err_resp.text)
            assert any(e["type"] == "error" and e.get("character_id") == "char_a" for e in err_evts)
            assert any(
                e["type"] == "character_done"
                and e.get("character_id") == "char_b"
                and e.get("content") == "晚晴依然稳稳回复成功！"
                for e in err_evts
            )
            assert any(f["type"] == "chat.error" and f["character_id"] == "char_a" for f in ws_frames)
            assert any(f["type"] == "chat.done" for f in ws_frames)

            await container.turn_orchestrator.flush_post_turn_tasks()
        finally:
            container.ws_hub.unregister(ws_client)


# ---------------------------------------------------------------------------
# 3. Fig 4: REAL TCP SSE disconnect keeps background generation alive -> active drafts -> WS -> full DB write
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_fig4_sse_disconnect_preserves_background_generation_active_drafts_and_ws(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with _running_live_uvicorn_app(tmp_path, monkeypatch) as (_app, container, _base_url, client, headers):
        await _seed_pair(client, headers, room_a="cafe_window", room_b="bookstore_reading")
        # User is in home_living, char_a is in cafe_window -> phone DM allowed
        await container.db.set_config("user_room_id", "home_living")

        ws_frames: list[dict[str, Any]] = []

        class _CaptureWS:
            async def send_json(self, data: dict[str, Any]) -> None:
                ws_frames.append(data)

        ws_client = container.ws_hub.register(_CaptureWS(), client_type="web")
        release_tail = asyncio.Event()

        def _gated_handler(_request: httpx.Request) -> httpx.Response:
            stream = _DelayedAsyncSSEStream(
                steps=[
                    (0.0, None, _openai_sse_chunk(thought="先整理下思路")),
                    (0.0, None, _openai_sse_chunk(content="第一段：")),
                    (0.0, release_tail, _openai_sse_chunk(content="切页不断流_完整落库_9527！")),
                    (0.0, None, _openai_sse_chunk(finish_reason="stop")),
                    (0.0, None, b"data: [DONE]\n\n"),
                ]
            )
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=stream)

        try:
            with respx.mock(assert_all_called=False) as mock:
                mock.route(host="127.0.0.1").pass_through()
                mock.post("http://mock-ux-main.local:8080/v1/chat/completions").mock(
                    side_effect=_gated_handler
                )

                saw_user_saved = False
                saw_first_content = False

                # Open REAL HTTP/1.1 SSE stream, then deliberately CLOSE TCP stream mid-generation!
                async with client.stream(
                    "POST",
                    "/api/chat/send",
                    headers=headers,
                    json={
                        "channel": "phone",
                        "room_key": "phone:dm:char_a",
                        "content": "讲个睡前小故事吧",
                        "visible_char_ids": ["char_a"],
                    },
                ) as resp:
                    assert resp.status_code == 200
                    async for line in resp.aiter_lines():
                        if not line.startswith("data: "):
                            continue
                        evt = json.loads(line[6:])
                        if evt.get("type") == "user_saved":
                            saw_user_saved = True
                        elif evt.get("type") == "content_delta" and evt.get("delta") == "第一段：":
                            saw_first_content = True
                            break  # Simulate user switching pages -> real TCP SSE connection closed!

                assert saw_user_saved and saw_first_content
                await asyncio.sleep(0.05)  # Give uvicorn loop time to process real TCP FIN disconnect

                # Even after SSE client closed, GET /api/chat/active MUST show live streaming draft!
                active_resp = await client.get(
                    "/api/chat/active?room_key=phone:dm:char_a",
                    headers=headers,
                )
                assert active_resp.status_code == 200
                active_data = active_resp.json()
                assert active_data["active"] is True
                assert active_data["room_key"] == "phone:dm:char_a"
                assert active_data["run_id"]
                assert len(active_data["drafts"]) == 1
                draft = active_data["drafts"][0]
                assert draft["character_id"] == "char_a"
                assert draft["character_name"] == "林小雨"
                assert draft["content"] == "第一段："
                assert draft["thought_content"] == "先整理下思路"
                assert draft["started_at"]
                assert draft["status"] == "streaming"
                assert draft["delta_seq"] >= 2

                # Release remaining upstream chunks AFTER SSE client is already gone
                release_tail.set()
                await container.turn_orchestrator.wait_active_runs("phone:dm:char_a", timeout=3.0)

            # Active endpoint must now cleanly report idle
            after_active = (
                await client.get("/api/chat/active?room_key=phone:dm:char_a", headers=headers)
            ).json()
            assert after_active["active"] is False
            assert after_active["drafts"] == []

            # Full assistant reply MUST be 100% persisted in timeline_messages!
            tl = (
                await client.get("/api/chat/timeline?room_key=phone:dm:char_a", headers=headers)
            ).json()["messages"]
            assistant_msgs = [m for m in tl if m["sender_type"] == "character"]
            assert len(assistant_msgs) == 1
            assert assistant_msgs[0]["content"] == "第一段：切页不断流_完整落库_9527！"
            assert assistant_msgs[0]["thought_content"] == "先整理下思路"
            persisted_id = assistant_msgs[0]["id"]

            # Verify WS broadcast delivered full lifecycle including post-disconnect tail delta
            room_ws = [f for f in ws_frames if f.get("room_key") == "phone:dm:char_a"]
            assert any(f["type"] == "chat.character_start" and f["character_id"] == "char_a" for f in room_ws)
            deltas = [f for f in room_ws if f["type"] == "chat.delta"]
            assert any(f["kind"] == "thought" and f["delta"] == "先整理下思路" for f in deltas)
            assert any(f["kind"] == "content" and f["delta"] == "第一段：" for f in deltas)
            assert any(f["kind"] == "content" and f["delta"] == "切页不断流_完整落库_9527！" for f in deltas)
            delta_seqs = [int(f["delta_seq"]) for f in deltas]
            assert delta_seqs == sorted(delta_seqs) and len(set(delta_seqs)) == len(delta_seqs)

            done_char_ws = next(f for f in room_ws if f["type"] == "chat.character_done")
            assert done_char_ws["message_id"] == persisted_id
            assert done_char_ws["message"]["content"] == "第一段：切页不断流_完整落库_9527！"

            msg_new_ws = next(f for f in room_ws if f["type"] == "message.new")
            assert msg_new_ws["message_id"] == persisted_id
            assert msg_new_ws["message"]["content"] == "第一段：切页不断流_完整落库_9527！"

            chat_done_ws = next(f for f in room_ws if f["type"] == "chat.done")
            assert chat_done_ws["stopped"] is False

            # --- Also verify /regenerate survives REAL TCP SSE disconnect ---
            release_regen = asyncio.Event()

            def _gated_regen_handler(_request: httpx.Request) -> httpx.Response:
                stream = _DelayedAsyncSSEStream(
                    steps=[
                        (0.0, None, _openai_sse_chunk(content="重说前半段_")),
                        (0.0, release_regen, _openai_sse_chunk(content="重说完整收尾V2！")),
                        (0.0, None, _openai_sse_chunk(finish_reason="stop")),
                        (0.0, None, b"data: [DONE]\n\n"),
                    ]
                )
                return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=stream)

            with respx.mock(assert_all_called=False) as mock:
                mock.route(host="127.0.0.1").pass_through()
                mock.post("http://mock-ux-main.local:8080/v1/chat/completions").mock(
                    side_effect=_gated_regen_handler
                )
                async with client.stream(
                    "POST",
                    f"/api/chat/messages/{persisted_id}/regenerate",
                    headers=headers,
                ) as regen_resp:
                    assert regen_resp.status_code == 200
                    async for line in regen_resp.aiter_lines():
                        if line.startswith("data: "):
                            evt = json.loads(line[6:])
                            if evt.get("type") == "content_delta":
                                break  # Disconnect regenerate SSE mid-stream!

                await asyncio.sleep(0.05)
                regen_active = (
                    await client.get("/api/chat/active?room_key=phone:dm:char_a", headers=headers)
                ).json()
                assert regen_active["active"] is True
                assert regen_active["drafts"][0]["content"] == "重说前半段_"

                release_regen.set()
                await container.turn_orchestrator.wait_active_runs("phone:dm:char_a", timeout=3.0)

            tl_after_regen = (
                await client.get("/api/chat/timeline?room_key=phone:dm:char_a", headers=headers)
            ).json()["messages"]
            regen_assistants = [m for m in tl_after_regen if m["sender_type"] == "character"]
            assert len(regen_assistants) == 1
            assert regen_assistants[0]["content"] == "重说前半段_重说完整收尾V2！"

            await container.turn_orchestrator.flush_post_turn_tasks()
        finally:
            release_tail.set()
            container.ws_hub.unregister(ws_client)


# ---------------------------------------------------------------------------
# 4. Fig 4: Explicit POST /api/chat/stop cancels background generation cleanly without dirty write
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_fig4_explicit_stop_cancels_background_generation_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with _running_live_uvicorn_app(tmp_path, monkeypatch) as (_app, container, _base_url, client, headers):
        await _seed_pair(client, headers, room_a="cafe_window", room_b="bookstore_reading")
        await container.db.set_config("user_room_id", "home_living")

        ws_frames: list[dict[str, Any]] = []

        class _CaptureWS:
            async def send_json(self, data: dict[str, Any]) -> None:
                ws_frames.append(data)

        ws_client = container.ws_hub.register(_CaptureWS(), client_type="web")
        never_release = asyncio.Event()

        def _stuck_handler(_request: httpx.Request) -> httpx.Response:
            stream = _DelayedAsyncSSEStream(
                steps=[
                    (0.0, None, _openai_sse_chunk(content="半截不该落库的文本")),
                    (0.0, never_release, _openai_sse_chunk(content="永远不该到达")),
                    (0.0, None, _openai_sse_chunk(finish_reason="stop")),
                    (0.0, None, b"data: [DONE]\n\n"),
                ]
            )
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=stream)

        try:
            with respx.mock(assert_all_called=False) as mock:
                mock.route(host="127.0.0.1").pass_through()
                mock.post("http://mock-ux-main.local:8080/v1/chat/completions").mock(
                    side_effect=_stuck_handler
                )

                async with client.stream(
                    "POST",
                    "/api/chat/send",
                    headers=headers,
                    json={
                        "channel": "phone",
                        "room_key": "phone:dm:char_a",
                        "content": "写一段很长很长的文字",
                        "visible_char_ids": ["char_a"],
                    },
                ) as resp:
                    assert resp.status_code == 200
                    async for line in resp.aiter_lines():
                        if line.startswith("data: "):
                            evt = json.loads(line[6:])
                            if evt.get("type") == "content_delta":
                                break

                await asyncio.sleep(0.05)

                # Background run is still alive after real TCP SSE disconnect
                pre_stop = (
                    await client.get("/api/chat/active?room_key=phone:dm:char_a", headers=headers)
                ).json()
                assert pre_stop["active"] is True
                assert pre_stop["drafts"][0]["content"] == "半截不该落库的文本"

                # User explicitly clicks Stop -> POST /api/chat/stop
                stop_resp = await client.post(
                    "/api/chat/stop",
                    headers=headers,
                    json={"room_key": "phone:dm:char_a"},
                )
                assert stop_resp.status_code == 200
                assert stop_resp.json() == {
                    "ok": True,
                    "stopped": True,
                    "room_key": "phone:dm:char_a",
                    "stopped_count": 1,
                }

            # Immediately inactive after stop
            post_stop = (
                await client.get("/api/chat/active?room_key=phone:dm:char_a", headers=headers)
            ).json()
            assert post_stop["active"] is False
            assert post_stop["drafts"] == []

            # Dirty partial assistant output MUST NOT be persisted in timeline_messages
            tl = (
                await client.get("/api/chat/timeline?room_key=phone:dm:char_a", headers=headers)
            ).json()["messages"]
            assert [m for m in tl if m["sender_type"] == "character"] == []

            # WS MUST broadcast chat.done with stopped=True so all views reset sending state
            done_frames = [
                f for f in ws_frames if f.get("type") == "chat.done" and f.get("room_key") == "phone:dm:char_a"
            ]
            assert len(done_frames) == 1
            assert done_frames[0]["stopped"] is True
            assert done_frames[0]["reason"] == "stopped_by_user"

            await container.turn_orchestrator.flush_post_turn_tasks()
        finally:
            never_release.set()
            container.ws_hub.unregister(ws_client)
