"""Unit & end-to-end integration tests for chat image generation (button + auto-trigger).

Covers:
1. 0ms ``detect_chat_image_intent`` precision & anti-false-positive exclusions.
2. 2A ``resolve_chat_image_target`` (solo unaddressed selfie, explicit mention by name/alias,
   dual-character shared-frame scene).
3. ``POST /api/chat/messages/{id}/generate-image``:
   - Engine disabled -> 400 with ZERO ``chat_main`` calls;
   - Engine enabled -> injects ``<Role_Profile>``, today's outfit ``visual_tags``, and room/weather
     into stateless ``chat_main`` WITHOUT polluting ``/api/traces/latest-chat`` (Prompt Inspector)
     -> generates image via real ``ImageGenService`` -> writes ``attachments_json``
     -> broadcasts ``message.image_generating`` & ``message.image_ready``.
4. Auto-trigger E2E via ``TurnOrchestrator`` (selfie + dual-character scene + non-image skip +
   disabled skip + recall/epoch fence) and verification that subsequent ``PromptComposer.build()``
   NEVER re-ingests bot-generated images as base64 into the LLM payload.
5. ``TimelineService.recall_message`` safely unbinds ``generated_images.message_id = NULL``.

All external LLM calls and external sta1n HTTP calls use explicit ``[STUB]`` transports/clients.
"""

from __future__ import annotations

import asyncio
import json
import struct
import zlib
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator
from zoneinfo import ZoneInfo

import httpx
import pytest

try:
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse
    from fastapi.testclient import TestClient

    from app.api import auth as auth_api
    from app.api import chat as chat_api
    from app.api import image_gen as image_gen_api
    from app.api import prompt as prompt_api

    _HAS_FASTAPI = True
except ImportError:  # pragma: no cover - optional in minimal local Python
    FastAPI = None  # type: ignore[misc, assignment]
    Request = None  # type: ignore[misc, assignment]
    JSONResponse = None  # type: ignore[misc, assignment]
    TestClient = None  # type: ignore[misc, assignment]
    auth_api = None  # type: ignore[assignment]
    chat_api = None  # type: ignore[assignment]
    image_gen_api = None  # type: ignore[assignment]
    prompt_api = None  # type: ignore[assignment]
    _HAS_FASTAPI = False

_SKIP_WITHOUT_FASTAPI = pytest.mark.skipif(not _HAS_FASTAPI, reason="fastapi not installed in local environment")

from app.auth.service import AuthService
from app.chat.timeline_service import TimelineService, validate_and_save_upload
from app.chat.turn_orchestrator import TurnOrchestrator
from app.config import AppError, Settings
from app.db.crypto import SecretManager
from app.db.database import Database, utc_now_iso
from app.db.migrations import run_migrations
from app.image_gen.chat_image import (
    detect_chat_image_intent,
    generate_image_for_message,
    resolve_chat_image_target,
)
from app.image_gen.service import ImageGenService
from app.llm.client import LLMResult, LLMStreamChunk
from app.llm.wire_inspector import WireInspector
from app.prompt.composer import PromptComposer
from app.runtime import AppContainer
from app.world.wardrobe_store import update_town_weather, wear_outfit

TEST_PASSWORD = "ChatImageGenTest!2026"
TZ = ZoneInfo("Asia/Shanghai")


# ---------------------------------------------------------------------------
# Deterministic PNG & [STUB] transport / LLM / WS helpers
# ---------------------------------------------------------------------------


def _make_png(width: int = 16, height: int = 24, rgb: tuple[int, int, int] = (212, 132, 98)) -> bytes:
    """Build a valid minimal RGB PNG with controllable dimensions."""

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    row = bytes([0]) + bytes(rgb) * width
    idat = zlib.compress(row * height, level=0)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def _make_sta1n_stub_transport(
    *,
    png_bytes: bytes | None = None,
    recorded_jobs: list[dict[str, Any]] | None = None,
) -> httpx.MockTransport:
    """[STUB] Deterministic sta1n HTTP transport supporting submit -> poll -> download."""
    img = png_bytes or _make_png(24, 32)
    counter = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal counter
        if request.method == "POST" and request.url.path == "/api/web/jobs":
            counter += 1
            job_id = f"stub_job_{counter}"
            payload = json.loads(request.content.decode("utf-8"))
            if recorded_jobs is not None:
                recorded_jobs.append(payload)
            return httpx.Response(202, json={"id": job_id, "status": "queued", "cost": 1})
        if request.method == "GET" and request.url.path.startswith("/api/jobs/"):
            job_id = request.url.path.rsplit("/", 1)[-1]
            return httpx.Response(
                200,
                json={"id": job_id, "status": "done", "imageUrl": f"/files/{job_id}.png"},
            )
        if request.method == "GET" and request.url.path.startswith("/files/"):
            return httpx.Response(200, content=img, headers={"Content-Type": "image/png"})
        return httpx.Response(404, json={"error": f"unexpected path {request.url.path}"})

    return httpx.MockTransport(_handler)


class RecordingWSHub:
    """In-memory WebSocket hub recording broadcast events in order."""

    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    async def broadcast(self, event_type: str, payload: dict[str, Any]) -> None:
        self.events.append((event_type, dict(payload)))


class StubLLMClient:
    """[STUB] Async LLM client recording stream_chat() & complete() calls and persisting real WireInspector traces."""

    def __init__(
        self,
        *,
        wire_inspector: WireInspector | None = None,
        stream_replies: dict[str, str] | None = None,
        complete_outputs: list[str] | None = None,
    ) -> None:
        self.wire_inspector = wire_inspector
        self.stream_replies = dict(stream_replies or {})
        self._complete_outputs = list(complete_outputs or [])
        self.stream_calls: list[dict[str, Any]] = []
        self.complete_calls: list[dict[str, Any]] = []

    async def stream_chat(
        self,
        *,
        purpose: str,
        system_prompt: str,
        messages: list[dict[str, Any]],
        manifest: dict[str, Any] | Any = None,
        character_id: str | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[LLMStreamChunk]:
        self.stream_calls.append(
            {
                "purpose": purpose,
                "system_prompt": system_prompt,
                "messages": messages,
                "manifest": manifest,
                "character_id": character_id,
            }
        )
        reply_text = self.stream_replies.get(character_id or "", "好呀，这就给你看～")
        trace_id = f"tr_chat_{len(self.stream_calls)}"
        if self.wire_inspector is not None:
            trace_id = await self.wire_inspector.record_trace(
                trace_id=trace_id,
                purpose=purpose,
                character_id=character_id,
                provider_id="stub_provider",
                model_id="stub-chat-main",
                manifest=manifest or {},
                wire_request={"system_prompt": system_prompt, "messages": messages},
                response_meta={"status": "ok"},
                status="ok",
            )

        async def _gen() -> AsyncIterator[LLMStreamChunk]:
            yield LLMStreamChunk(kind="content", delta=reply_text)
            yield LLMStreamChunk(
                kind="done",
                result=LLMResult(
                    content=reply_text,
                    thought_content="",
                    raw_reasoning="",
                    trace_id=trace_id,
                    provider_id="stub_provider",
                    model_id="stub-chat-main",
                    latency_ms=8,
                ),
            )

        return _gen()

    async def complete(
        self,
        *,
        purpose: str,
        system_prompt: str,
        messages: list[dict[str, Any]],
        manifest: dict[str, Any] | Any = None,
        character_id: str | None = None,
        params: dict[str, Any] | None = None,
    ) -> LLMResult:
        self.complete_calls.append(
            {
                "purpose": purpose,
                "system_prompt": system_prompt,
                "messages": messages,
                "manifest": manifest,
                "character_id": character_id,
                "params": params,
            }
        )
        if self._complete_outputs:
            output = self._complete_outputs.pop(0)
        else:
            mode = (manifest or {}).get("mode") if isinstance(manifest, dict) else "scene"
            if mode == "selfie":
                output = "1girl, solo, selfie, looking at viewer, holding phone, upper body, warm living room"
            else:
                output = "1girl, solo, upper body, cozy living room, soft afternoon light, smiling"

        trace_id = f"tr_complete_{len(self.complete_calls)}"
        if self.wire_inspector is not None:
            trace_id = await self.wire_inspector.record_trace(
                trace_id=trace_id,
                purpose=purpose,
                character_id=character_id,
                provider_id="stub_provider",
                model_id="stub-chat-main",
                manifest=manifest or {},
                wire_request={"system_prompt": system_prompt, "messages": messages},
                response_meta={"status": "ok"},
                status="ok",
            )
        return LLMResult(
            content=output,
            thought_content="",
            raw_reasoning="",
            trace_id=trace_id,
            provider_id="stub_provider",
            model_id="stub-chat-main",
            latency_ms=12,
        )


async def _seed_two_characters(db: Database) -> None:
    now = utc_now_iso()
    persona_a = (
        "<Role_Profile>\n"
        "姓名：林晚\n"
        "外貌：银白长发及腰，琥珀色眼眸，气质温婉安静。\n"
        "性格：温柔细腻，喜欢手冲咖啡与旧书店。\n"
        "</Role_Profile>"
    )
    persona_b = (
        "<Role_Profile>\n"
        "姓名：苏晴\n"
        "外貌：栗色短发微卷，碧绿明亮的眼睛，笑容元气。\n"
        "性格：开朗活泼，爱画水彩插画。\n"
        "</Role_Profile>"
    )
    async with db.write_transaction() as conn:
        await conn.execute(
            """
            INSERT INTO characters
              (id, name, aliases_json, short_bio, persona_text, default_routine_json, sort_order, enabled, created_at, updated_at)
            VALUES ('char_a', '林晚', '["晚晚"]', '温柔的手冲咖啡爱好者', ?, '{}', 0, 1, ?, ?)
            """,
            (persona_a, now, now),
        )
        await conn.execute(
            """
            INSERT INTO characters
              (id, name, aliases_json, short_bio, persona_text, default_routine_json, sort_order, enabled, created_at, updated_at)
            VALUES ('char_b', '苏晴', '["晴晴"]', '元气水彩插画师', ?, '{}', 1, 1, ?, ?)
            """,
            (persona_b, now, now),
        )
        await conn.execute(
            """
            INSERT INTO character_states
              (character_id, room_id, activity_text, sleep_state, energy, mood_joy, input_epoch, mood_updated_at, updated_at)
            VALUES ('char_a', 'home_living', '在客厅沙发泡红茶', 'awake', 80, 7.8, 1, ?, ?)
            """,
            (now, now),
        )
        await conn.execute(
            """
            INSERT INTO character_states
              (character_id, room_id, activity_text, sleep_state, energy, mood_joy, input_epoch, mood_updated_at, updated_at)
            VALUES ('char_b', 'home_living', '在茶几旁画水彩', 'awake', 84, 8.1, 1, ?, ?)
            """,
            (now, now),
        )


def _login(client: TestClient) -> dict[str, str]:
    resp = client.post(
        "/api/auth/login",
        json={"password": TEST_PASSWORD, "device_name": "pytest-chat-img", "issue_token": True},
    )
    assert resp.status_code == 200, resp.text
    token = resp.json()["token"]
    return {"Authorization": f"Bearer {token}"}


def _collect_all_image_urls(messages: list[dict[str, Any]]) -> list[str]:
    """Recursively collect every image_url / data:image payload inside LLM messages."""
    found: list[str] = []
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    url = (part.get("image_url") or {}).get("url")
                    if isinstance(url, str):
                        found.append(url)
        elif isinstance(content, str) and "data:image/" in content:
            found.append(content)
    return found


# ---------------------------------------------------------------------------
# ① detect_chat_image_intent: 0ms precision & anti-false-positive checks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "自拍",
        "发张自拍",
        "生成一张自拍",
        "拍张自拍看看嘛",
        "来张自拍",
        "拍个自拍给我",
        "发个自拍",
        "给我自拍",
        "send a selfie please",
    ],
)
def test_detect_chat_image_intent_selfie_hits(text: str) -> None:
    mode, reason = detect_chat_image_intent(text)
    assert mode == "selfie", f"expected selfie for {text!r}, got {(mode, reason)!r}"
    assert reason.startswith("selfie:")


@pytest.mark.parametrize(
    "text",
    [
        "画一张",
        "帮我画",
        "生成图片",
        "生成",
        "画一张现在客厅里的画面",
        "帮我画一下她喝茶的样子",
        "生成一张窗边下午茶的画面",
        "来张图看看",
        "快生图",
        "出图吧",
    ],
)
def test_detect_chat_image_intent_scene_hits(text: str) -> None:
    mode, reason = detect_chat_image_intent(text)
    assert mode == "scene", f"expected scene for {text!r}, got {(mode, reason)!r}"
    assert reason.startswith("scene:")


@pytest.mark.parametrize(
    "text",
    [
        "生成日程",
        "重新生成",
        "生成衣橱",
        "今天天气真好",
        "帮我重生成记忆",
        "生成今日总结",
        "生成语音给我听",
        "生成音频",
        "日程生成失败了",
        "衣橱生成好了吗",
        "",
        "   ",
    ],
)
def test_detect_chat_image_intent_blocks_false_positives(text: str) -> None:
    mode, reason = detect_chat_image_intent(text)
    assert mode is None, f"expected None for {text!r}, got {(mode, reason)!r}"
    assert reason == "no_match"


# ---------------------------------------------------------------------------
# ② resolve_chat_image_target: strict 2A policy
# ---------------------------------------------------------------------------


def test_resolve_chat_image_target_2a_policy() -> None:
    room_chars = [
        {"id": "char_a", "name": "林晚", "aliases": ["晚晚"]},
        {"id": "char_b", "name": "苏晴", "aliases": ["晴晴"]},
    ]
    reply_items = [
        {"message_id": 101, "character_id": "char_a", "character_name": "林晚", "content": "刚泡好红茶呢。"},
        {"message_id": 102, "character_id": "char_b", "character_name": "苏晴", "content": "我在旁边涂水彩！"},
    ]

    # Empty reply_items -> None
    assert resolve_chat_image_target("scene", "画一张", [], room_chars) is None

    # 2A-1: dual-char room, unaddressed selfie -> latest responder solo (companion_char_ids == [])
    t_selfie_auto = resolve_chat_image_target("selfie", "发张自拍看看", reply_items, room_chars)
    assert t_selfie_auto == {
        "message_id": 102,
        "character_id": "char_b",
        "companion_char_ids": [],
        "mode": "selfie",
    }

    # 2A-2: explicit mention by full name -> targets named character solo
    t_selfie_named = resolve_chat_image_target("selfie", "林晚发张自拍给我", reply_items, room_chars)
    assert t_selfie_named == {
        "message_id": 101,
        "character_id": "char_a",
        "companion_char_ids": [],
        "mode": "selfie",
    }

    # 2A-3: explicit mention by alias -> targets named character solo
    t_selfie_alias = resolve_chat_image_target("selfie", "晚晚来张自拍吧", reply_items, room_chars)
    assert t_selfie_alias == {
        "message_id": 101,
        "character_id": "char_a",
        "companion_char_ids": [],
        "mode": "selfie",
    }

    # 2A-4: dual-char room, both replied, unaddressed scene -> latest reply anchor + companion_char_ids
    t_scene_duo = resolve_chat_image_target("scene", "画一张现在客厅里的画面", reply_items, room_chars)
    assert t_scene_duo == {
        "message_id": 102,
        "character_id": "char_b",
        "companion_char_ids": ["char_a"],
        "mode": "scene",
    }

    # 2A-5: explicit single mention in scene mode -> solo scene for named character
    t_scene_named = resolve_chat_image_target("scene", "帮我画一张林晚泡茶的样子", reply_items, room_chars)
    assert t_scene_named == {
        "message_id": 101,
        "character_id": "char_a",
        "companion_char_ids": [],
        "mode": "scene",
    }

    # 2A-6: single responder in dual-char room -> no companion
    t_scene_solo = resolve_chat_image_target("scene", "画一张现在的画面", [reply_items[0]], room_chars)
    assert t_scene_solo == {
        "message_id": 101,
        "character_id": "char_a",
        "companion_char_ids": [],
        "mode": "scene",
    }


# ---------------------------------------------------------------------------
# ③ REST POST /api/chat/messages/{id}/generate-image
#    (disabled guard + enabled prompt injection + Prompt Inspector clean + WS)
# ---------------------------------------------------------------------------


@_SKIP_WITHOUT_FASTAPI
def test_rest_generate_message_image_disabled_enabled_and_inspector_clean(tmp_path: Path) -> None:
    """[STUB] Full REST integration for message image generation, disabled guard, and trace isolation."""
    recorded_sta1n_jobs: list[dict[str, Any]] = []
    sta1n_transport = _make_sta1n_stub_transport(
        png_bytes=_make_png(32, 48),
        recorded_jobs=recorded_sta1n_jobs,
    )
    ws_hub = RecordingWSHub()
    holder: dict[str, Any] = {}

    cfg = Settings(data_dir=tmp_path / "data", admin_password=TEST_PASSWORD)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        cfg.ensure_data_dirs()
        db = Database(cfg.db_path)
        await db.connect()
        await run_migrations(db)
        await _seed_two_characters(db)

        today_str = datetime.now(timezone.utc).astimezone(TZ).strftime("%Y-%m-%d")
        await update_town_weather(db, "微雨微凉 16°C", local_date=today_str)
        await wear_outfit(
            db,
            "char_a",
            name="奶油针织格裙套装",
            category="homewear",
            description="米白色绞花针织开衫搭配棕红格纹百褶裙",
            visual_tags="cream knit cardigan, plaid pleated skirt, silk ribbon",
            accessories_text="琥珀色发夹",
            source="daily_gen",
            local_date=today_str,
        )

        secrets = SecretManager(cfg.secret_path)
        auth_service = AuthService(db=db, settings=cfg)
        await auth_service.ensure_password_initialized()
        wire_inspector = WireInspector(db=db, settings=cfg)
        llm_client = StubLLMClient(
            wire_inspector=wire_inspector,
            complete_outputs=[
                "```text\n1girl, solo, silver long hair, amber eyes, cream knit cardigan, plaid pleated skirt, cozy living room, rainy window\n```",
                "1girl, solo, selfie, looking at viewer, holding phone, silver long hair, amber eyes, cream knit cardigan, warm living room",
            ],
        )
        timeline_service = TimelineService(db=db, settings=cfg)
        image_gen_service = ImageGenService(
            db=db,
            settings=cfg,
            secrets=secrets,
            transport=sta1n_transport,
        )

        # Seed a real normal chat trace in WireInspector BEFORE any image prompt call
        normal_trace_id = await wire_inspector.record_trace(
            trace_id="tr_normal_chat_001",
            purpose="chat_main",
            character_id="char_a",
            provider_id="stub_provider",
            model_id="stub-chat-main",
            manifest={"channel": "in_person", "character_id": "char_a", "room_key": "room:home_living"},
            wire_request={"messages": [{"role": "user", "content": "泡好红茶了吗？"}]},
            response_meta={"status": "ok"},
            status="ok",
        )
        # Seed user + character message pair in home_living
        await timeline_service.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="窗外下雨了，红茶泡好了吗？",
        )
        char_msg = await timeline_service.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="刚泡好呢，我端着热红茶坐在客厅落地窗边听雨。",
            trace_id=normal_trace_id,
        )

        holder.update(
            {
                "db": db,
                "llm_client": llm_client,
                "wire_inspector": wire_inspector,
                "timeline_service": timeline_service,
                "image_gen_service": image_gen_service,
                "normal_trace_id": normal_trace_id,
                "char_msg_id": int(char_msg["id"]),
            }
        )

        app.state.container = AppContainer(
            settings=cfg,
            db=db,
            secrets=secrets,
            auth_service=auth_service,
            wire_inspector=wire_inspector,
            llm_client=llm_client,
            timeline_service=timeline_service,
            ws_hub=ws_hub,
            image_gen_service=image_gen_service,
        )
        try:
            yield
        finally:
            await db.close()

    app = FastAPI(lifespan=lifespan)

    @app.exception_handler(AppError)
    async def _handle_app_error(_request: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content=exc.to_dict())

    app.include_router(auth_api.router)
    app.include_router(chat_api.router)
    app.include_router(prompt_api.router)
    app.include_router(image_gen_api.router)

    with TestClient(app) as client:
        msg_id = holder["char_msg_id"]
        llm_client: StubLLMClient = holder["llm_client"]

        # Unauthenticated request rejected with 401
        unauth = client.post(f"/api/chat/messages/{msg_id}/generate-image", json={"mode": "scene"})
        assert unauth.status_code == 401

        headers = _login(client)

        # A. Engine disabled -> 400 and ZERO chat_main calls / ZERO sta1n jobs / ZERO WS events
        disabled_resp = client.post(
            f"/api/chat/messages/{msg_id}/generate-image",
            json={"mode": "scene"},
            headers=headers,
        )
        assert disabled_resp.status_code == 400, disabled_resp.text
        assert disabled_resp.json()["error"]["code"] == "ERR_IMAGE_GEN_DISABLED"
        assert len(llm_client.complete_calls) == 0, "disabled engine MUST NOT invoke chat_main"
        assert len(recorded_sta1n_jobs) == 0
        assert ws_hub.events == []

        # Enable image_gen engine (sta1n with stub token)
        cfg_resp = client.put(
            "/api/image-gen/config",
            json={
                "enabled": True,
                "active_backend": "sta1n",
                "sta1n": {"base_url": "https://nai-relay.example.com", "token": "sta1n-test-tok-123456"},
            },
            headers=headers,
        )
        assert cfg_resp.status_code == 200, cfg_resp.text

        # B. Enabled scene generation via REST
        gen_resp = client.post(
            f"/api/chat/messages/{msg_id}/generate-image",
            json={"mode": "scene"},
            headers=headers,
        )
        assert gen_resp.status_code == 200, gen_resp.text
        body = gen_resp.json()
        assert body["ok"] is True
        assert body["message_id"] == msg_id
        assert body["mode"] == "scene"
        assert isinstance(body["elapsed_ms"], int) and body["elapsed_ms"] >= 0
        assert "cream knit cardigan" in body["final_prompt"]
        assert "```" not in body["final_prompt"]

        att = body["attachment"]
        assert att["source"] == "generated"
        assert att["mode"] == "scene"
        assert att["id"].startswith("gen_")
        assert att["url"] == f"/api/image-gen/assets/{att['id']}"
        assert att["width"] == 32 and att["height"] == 48
        assert att["image_prompt"] == body["final_prompt"]

        # Verify chat_main received Role_Profile + outfit visual_tags + room + weather + isolated manifest.task
        assert len(llm_client.complete_calls) == 1
        call = llm_client.complete_calls[0]
        assert call["purpose"] == "chat_main"
        assert call["manifest"]["task"] == "chat_image_prompt"
        assert call["manifest"]["mode"] == "scene"
        assert call["manifest"]["message_id"] == msg_id
        user_prompt_text = call["messages"][0]["content"]
        assert "银白长发及腰" in user_prompt_text
        assert "琥珀色眼眸" in user_prompt_text
        assert "cream knit cardigan, plaid pleated skirt, silk ribbon" in user_prompt_text
        assert "微雨微凉 16°C" in user_prompt_text
        assert "客厅" in user_prompt_text

        # Verify Prompt Inspector (/api/traces/latest-chat) is NOT polluted by chat_image_prompt!
        latest_trace_resp = client.get("/api/traces/latest-chat", headers=headers)
        assert latest_trace_resp.status_code == 200, latest_trace_resp.text
        latest_trace = latest_trace_resp.json()["trace"]
        assert latest_trace is not None
        assert latest_trace["id"] == holder["normal_trace_id"]
        assert latest_trace["manifest"].get("task") in (None, "")

        # Also verify the chat_image_prompt trace WAS persisted in llm_call_traces (proving filter worked)
        all_traces_resp = client.get("/api/traces?purpose=chat_main", headers=headers)
        assert all_traces_resp.status_code == 200
        trace_tasks = [t["manifest"].get("task") for t in all_traces_resp.json()["traces"]]
        assert "chat_image_prompt" in trace_tasks

        # Verify attachments_json persisted on timeline message & generated asset downloadable
        tl_resp = client.get("/api/chat/timeline?room_key=room:home_living", headers=headers)
        assert tl_resp.status_code == 200
        target_tl = next(m for m in tl_resp.json()["messages"] if m["id"] == msg_id)
        assert any(a["id"] == att["id"] and a["source"] == "generated" for a in target_tl["attachments"])

        asset_resp = client.get(att["url"], headers=headers)
        assert asset_resp.status_code == 200
        assert asset_resp.headers["content-type"].startswith("image/png")

        # Verify WS broadcast sequence: message.image_generating -> message.image_ready
        ws_types = [ev_type for ev_type, _ in ws_hub.events]
        assert ws_types == ["message.image_generating", "message.image_ready"]
        gen_ev_payload = ws_hub.events[0][1]
        ready_ev_payload = ws_hub.events[1][1]
        assert gen_ev_payload == {
            "room_key": "room:home_living",
            "message_id": msg_id,
            "character_id": "char_a",
            "mode": "scene",
        }
        assert ready_ev_payload["message_id"] == msg_id
        assert ready_ev_payload["mode"] == "scene"
        assert ready_ev_payload["attachment"]["id"] == att["id"]
        assert ready_ev_payload["final_prompt"] == body["final_prompt"]

        # C. Selfie mode via REST uses selfie system instructions and appends cleanly
        selfie_resp = client.post(
            f"/api/chat/messages/{msg_id}/generate-image",
            json={"mode": "selfie"},
            headers=headers,
        )
        assert selfie_resp.status_code == 200, selfie_resp.text
        selfie_body = selfie_resp.json()
        assert selfie_body["mode"] == "selfie"
        assert selfie_body["attachment"]["mode"] == "selfie"
        assert "selfie" in llm_client.complete_calls[1]["system_prompt"]


# ---------------------------------------------------------------------------
# ④ Auto-trigger E2E (selfie + scene + skip + recall fence + NO base64 re-ingestion)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_auto_trigger_selfie_scene_and_no_base64_reingestion(tmp_path: Path) -> None:
    """[STUB] Verify TurnOrchestrator auto-triggers selfie/scene non-blockingly and PromptComposer
    never feeds robot-generated images back to LLM as base64."""
    cfg = Settings(data_dir=tmp_path / "data", admin_password=TEST_PASSWORD)
    cfg.ensure_data_dirs()
    db = Database(cfg.db_path)
    await db.connect()
    try:
        await run_migrations(db)
        await _seed_two_characters(db)

        secrets = SecretManager(cfg.secret_path)
        ws_hub = RecordingWSHub()
        wire_inspector = WireInspector(db=db, settings=cfg)
        recorded_jobs: list[dict[str, Any]] = []
        image_gen_service = ImageGenService(
            db=db,
            settings=cfg,
            secrets=secrets,
            transport=_make_sta1n_stub_transport(png_bytes=_make_png(20, 28), recorded_jobs=recorded_jobs),
        )
        await image_gen_service.update_config(
            {
                "enabled": True,
                "active_backend": "sta1n",
                "sta1n": {"base_url": "https://nai-relay.example.com", "token": "sta1n-auto-tok-8888"},
            }
        )

        llm_client = StubLLMClient(
            wire_inspector=wire_inspector,
            stream_replies={
                "char_a": "好呀，我这边光线正好呢。",
                "char_b": "哈哈我也来凑个热闹，咔嚓！",
            },
            complete_outputs=[
                "1girl, solo, selfie, looking at viewer, holding phone, short brown hair, green eyes, living room",
                "2girls, cozy living room, silver long hair girl holding teacup, short brown hair girl painting watercolor",
            ],
        )
        timeline_service = TimelineService(db=db, settings=cfg)
        prompt_composer = PromptComposer(db=db, settings=cfg, timeline_service=timeline_service)
        orchestrator = TurnOrchestrator(
            db=db,
            settings=cfg,
            llm_client=llm_client,
            prompt_composer=prompt_composer,
            timeline_service=timeline_service,
            ws_hub=ws_hub,
            image_gen_service=image_gen_service,
        )

        # 4a. Auto-trigger SELFIE in 2-character room (2A: unaddressed selfie -> latest responder char_b solo)
        selfie_events: list[dict[str, Any]] = []
        async for evt in orchestrator.send_turn(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            visible_char_ids=["char_a", "char_b"],
            content="发张自拍看看",
        ):
            selfie_events.append(evt)

        char_done_evts = [e for e in selfie_events if e.get("type") == "character_done"]
        assert len(char_done_evts) == 2
        char_a_msg_id = int(char_done_evts[0]["message_id"])
        char_b_msg_id = int(char_done_evts[1]["message_id"])

        await orchestrator.flush_post_turn_tasks(timeout=5.0)

        assert len(llm_client.complete_calls) == 1
        assert llm_client.complete_calls[0]["manifest"]["mode"] == "selfie"
        assert llm_client.complete_calls[0]["manifest"]["character_id"] == "char_b"
        assert llm_client.complete_calls[0]["manifest"]["companion_char_ids"] == []
        assert len(recorded_jobs) == 1

        msg_a = await timeline_service.get_message(char_a_msg_id)
        msg_b = await timeline_service.get_message(char_b_msg_id)
        assert msg_a is not None and msg_a["attachments"] == []
        assert msg_b is not None and len(msg_b["attachments"]) == 1
        assert msg_b["attachments"][0]["source"] == "generated"
        assert msg_b["attachments"][0]["mode"] == "selfie"

        # 4b. Auto-trigger SCENE in 2-character room (2A: both replied -> dual-character frame on char_b)
        scene_events: list[dict[str, Any]] = []
        async for evt in orchestrator.send_turn(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            visible_char_ids=["char_a", "char_b"],
            content="画一张现在客厅里的画面",
        ):
            scene_events.append(evt)

        scene_done_evts = [e for e in scene_events if e.get("type") == "character_done"]
        assert len(scene_done_evts) == 2
        scene_target_msg_id = int(scene_done_evts[1]["message_id"])

        await orchestrator.flush_post_turn_tasks(timeout=5.0)

        assert len(llm_client.complete_calls) == 2
        scene_call = llm_client.complete_calls[1]
        assert scene_call["manifest"]["mode"] == "scene"
        assert scene_call["manifest"]["character_id"] == "char_b"
        assert scene_call["manifest"]["companion_char_ids"] == ["char_a"]
        assert "同框同伴" in scene_call["messages"][0]["content"]
        assert "林晚" in scene_call["messages"][0]["content"]
        assert len(recorded_jobs) == 2

        scene_msg = await timeline_service.get_message(scene_target_msg_id)
        assert scene_msg is not None and len(scene_msg["attachments"]) == 1
        assert scene_msg["attachments"][0]["source"] == "generated"
        assert scene_msg["attachments"][0]["mode"] == "scene"

        # Prompt Inspector MUST NOT be polluted even right after chat_image_prompt is the newest row!
        latest_after_img = await wire_inspector.get_latest_chat_trace()
        assert latest_after_img is not None
        assert latest_after_img["id"].startswith("tr_chat_")
        assert latest_after_img["manifest"].get("task") in (None, "")

        # Followup outcomes (is_followup=True) MUST be skipped by _schedule_room_image_turn
        pre_followup_complete = len(llm_client.complete_calls)
        orchestrator._schedule_room_image_turn(
            room_key="room:home_living",
            room_char_ids=["char_a", "char_b"],
            outcomes=[
                {
                    "character_id": "char_a",
                    "character_name": "林晚",
                    "is_followup": True,
                    "aborted": False,
                    "silent": False,
                    "content": "我也来搭句话。",
                    "saved_msg": scene_msg,
                    "expected_epoch": 3,
                    "trigger_message_id": None,
                    "user_text": "发张自拍看看",
                }
            ],
        )
        await orchestrator.flush_post_turn_tasks(timeout=5.0)
        assert len(llm_client.complete_calls) == pre_followup_complete

        # 4c. Subsequent turn: PromptComposer MUST NEVER convert bot-generated images into base64!
        # Also verify ordinary non-image turn ("今天天气真好，记得重新生成日程") triggers ZERO image calls!
        pre_complete_count = len(llm_client.complete_calls)
        pre_job_count = len(recorded_jobs)

        followup_events: list[dict[str, Any]] = []
        async for evt in orchestrator.send_turn(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            visible_char_ids=["char_a", "char_b"],
            content="今天天气真好，顺便记得重新生成日程哦",
        ):
            followup_events.append(evt)
        await orchestrator.flush_post_turn_tasks(timeout=5.0)

        assert len(llm_client.complete_calls) == pre_complete_count, "non-image message must not call chat_main for image"
        assert len(recorded_jobs) == pre_job_count

        # Inspect both PromptComposer.build() directly AND the exact messages passed to stream_chat
        for cid in ("char_a", "char_b"):
            composed = await prompt_composer.build(
                character_id=cid,
                channel="in_person",
                room_id="home_living",
                room_key="room:home_living",
            )
            assert composed.manifest["vision"]["attached_image_count"] == 0
            assert _collect_all_image_urls(composed.messages) == []

        # Also inspect the messages sent to stream_chat on the 3rd turn
        for stream_call in llm_client.stream_calls[-2:]:
            assert _collect_all_image_urls(stream_call["messages"]) == []

        # Sanity check: a genuine USER uploaded image IS still attached by PromptComposer (no regression)
        user_upload_meta = validate_and_save_upload(cfg, "coffee.png", _make_png(8, 8))
        await timeline_service.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="看我拍的咖啡",
            attachments=[user_upload_meta],
        )
        composed_with_user_img = await prompt_composer.build(
            character_id="char_a",
            channel="in_person",
            room_id="home_living",
            room_key="room:home_living",
        )
        assert composed_with_user_img.manifest["vision"]["attached_image_count"] == 1
        assert len(_collect_all_image_urls(composed_with_user_img.messages)) == 1

        # 4d. Prompt Inspector stays clean even after auto-triggered image prompts!
        latest_via_inspector = await wire_inspector.get_latest_chat_trace()
        assert latest_via_inspector is not None
        assert latest_via_inspector["manifest"].get("task") in (None, "")

        # 4e. Disabling image_gen skips auto-trigger with 0 chat_main image prompt calls
        await image_gen_service.update_config({"enabled": False})
        pre_complete_disabled = len(llm_client.complete_calls)
        pre_jobs_disabled = len(recorded_jobs)
        async for _ in orchestrator.send_turn(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            visible_char_ids=["char_a"],
            content="再发张自拍吧",
        ):
            pass
        await orchestrator.flush_post_turn_tasks(timeout=5.0)
        assert len(llm_client.complete_calls) == pre_complete_disabled
        assert len(recorded_jobs) == pre_jobs_disabled

        # 4f. Stale input_epoch race fence cancels auto-trigger before invoking chat_main
        await image_gen_service.update_config({"enabled": True})
        stale_msg = await timeline_service.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="我刚整理好头发。",
        )
        await timeline_service.bump_input_epoch(["char_a"])
        pre_complete_stale = len(llm_client.complete_calls)
        orchestrator._schedule_room_image_turn(
            room_key="room:home_living",
            room_char_ids=["char_a"],
            outcomes=[
                {
                    "character_id": "char_a",
                    "character_name": "林晚",
                    "is_followup": False,
                    "aborted": False,
                    "silent": False,
                    "content": "我刚整理好头发。",
                    "saved_msg": stale_msg,
                    "expected_epoch": 0,  # deliberately stale
                    "trigger_message_id": None,
                    "user_text": "发张自拍看看",
                }
            ],
        )
        await orchestrator.flush_post_turn_tasks(timeout=5.0)
        assert len(llm_client.complete_calls) == pre_complete_stale
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# ⑤ recall_message safely unbinds generated_images.message_id = NULL
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_recall_message_unbinds_generated_images_message_id(tmp_path: Path) -> None:
    """[STUB] Recalling a character message or user+reply pair sets generated_images.message_id = NULL
    without affecting unrelated messages' generated images."""
    cfg = Settings(data_dir=tmp_path / "data", admin_password=TEST_PASSWORD)
    cfg.ensure_data_dirs()
    db = Database(cfg.db_path)
    await db.connect()
    try:
        await run_migrations(db)
        await _seed_two_characters(db)

        secrets = SecretManager(cfg.secret_path)
        ws_hub = RecordingWSHub()
        timeline_service = TimelineService(db=db, settings=cfg)
        llm_client = StubLLMClient(
            complete_outputs=[
                "1girl, solo, silver long hair, amber eyes, living room, teacup",
                "1girl, solo, short brown hair, green eyes, living room, sketchbook",
            ]
        )
        image_gen_service = ImageGenService(
            db=db,
            settings=cfg,
            secrets=secrets,
            transport=_make_sta1n_stub_transport(png_bytes=_make_png(16, 16)),
        )
        await image_gen_service.update_config(
            {
                "enabled": True,
                "active_backend": "sta1n",
                "sta1n": {"base_url": "https://nai-relay.example.com", "token": "sta1n-recall-tok-7777"},
            }
        )

        # Pair 1: user message + char_a reply (will be pair-recalled)
        user_msg_1 = await timeline_service.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="画一张客厅红茶",
        )
        char_msg_1 = await timeline_service.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="我端着红茶坐在窗边。",
        )

        # Pair 2: unrelated char_b reply (must remain bound!)
        user_msg_2 = await timeline_service.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_b"],
            content="苏晴你在画什么？",
        )
        char_msg_2 = await timeline_service.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="character",
            sender_id="char_b",
            visible_char_ids=["char_b"],
            content="在画窗外的梧桐树！",
        )

        res1 = await generate_image_for_message(
            db=db,
            llm_client=llm_client,
            image_gen_service=image_gen_service,
            timeline_service=timeline_service,
            ws_hub=ws_hub,
            message_id=int(char_msg_1["id"]),
            mode="scene",
        )
        res2 = await generate_image_for_message(
            db=db,
            llm_client=llm_client,
            image_gen_service=image_gen_service,
            timeline_service=timeline_service,
            ws_hub=ws_hub,
            message_id=int(char_msg_2["id"]),
            mode="scene",
        )
        asset_1 = res1["attachment"]["id"]
        asset_2 = res2["attachment"]["id"]

        row1_before = await db.fetchone("SELECT message_id FROM generated_images WHERE id = ?", (asset_1,))
        row2_before = await db.fetchone("SELECT message_id FROM generated_images WHERE id = ?", (asset_2,))
        assert row1_before is not None and int(row1_before["message_id"]) == int(char_msg_1["id"])
        assert row2_before is not None and int(row2_before["message_id"]) == int(char_msg_2["id"])

        # Pair-recall user_msg_1 -> recalls user_msg_1 + char_msg_1 and unbinds asset_1 ONLY
        recall_res = await timeline_service.recall_message(int(user_msg_1["id"]), recall_pair=True)
        assert set(recall_res["recalled_ids"]) == {int(user_msg_1["id"]), int(char_msg_1["id"])}

        row1_after = await db.fetchone("SELECT id, message_id FROM generated_images WHERE id = ?", (asset_1,))
        row2_after = await db.fetchone("SELECT id, message_id FROM generated_images WHERE id = ?", (asset_2,))
        assert row1_after is not None and row1_after["message_id"] is None
        assert row2_after is not None and int(row2_after["message_id"]) == int(char_msg_2["id"])

        # Direct recall of char_msg_2 -> unbinds asset_2 as well
        recall_res_2 = await timeline_service.recall_message(int(char_msg_2["id"]), recall_pair=False)
        assert recall_res_2["recalled_ids"] == [int(char_msg_2["id"])]
        row2_final = await db.fetchone("SELECT id, message_id FROM generated_images WHERE id = ?", (asset_2,))
        assert row2_final is not None and row2_final["message_id"] is None
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_chat_image_precheck_blocks_missing_base_url_and_creds_before_llm(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[STUB] Verify generate_image_for_message rejects unconfigured base_url/credentials with HTTP 400
    BEFORE invoking LLM or broadcasting image_generating, while remaining compatible with provider_factory mocks."""
    monkeypatch.delenv("RP_TOWN_STA1N_BASE_URL", raising=False)
    cfg = Settings(data_dir=tmp_path / "data", admin_password=TEST_PASSWORD)
    cfg.ensure_data_dirs()
    db = Database(cfg.db_path)
    await db.connect()
    try:
        await run_migrations(db)
        await _seed_two_characters(db)

        secrets = SecretManager(cfg.secret_path)
        ws_hub = RecordingWSHub()
        timeline_service = TimelineService(db=db, settings=cfg)
        llm_client = StubLLMClient()
        image_gen_service = ImageGenService(
            db=db,
            settings=cfg,
            secrets=secrets,
            transport=_make_sta1n_stub_transport(png_bytes=_make_png(16, 16)),
        )

        char_msg = await timeline_service.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="我刚泡好红茶坐在客厅窗边。",
        )
        msg_id = int(char_msg["id"])

        # 1. sta1n enabled with token set, but empty base_url -> 400 with Base URL guidance, 0 LLM calls, 0 WS events
        await image_gen_service.update_config(
            {
                "enabled": True,
                "active_backend": "sta1n",
                "sta1n": {"base_url": "", "token": "sta1n-tok-no-base-url"},
            }
        )
        with pytest.raises(AppError) as exc_no_url:
            await generate_image_for_message(
                db=db,
                llm_client=llm_client,
                image_gen_service=image_gen_service,
                timeline_service=timeline_service,
                ws_hub=ws_hub,
                message_id=msg_id,
                mode="scene",
            )
        assert exc_no_url.value.status_code == 400
        assert exc_no_url.value.code == "ERR_IMAGE_GEN_NOT_CONFIGURED"
        assert "请先在生图设置中填写中转接口地址 (Base URL)" in exc_no_url.value.message
        assert len(llm_client.complete_calls) == 0, "Missing base_url must fail BEFORE invoking LLM"
        assert ws_hub.events == []

        # 2. sta1n enabled with base_url set, but missing token -> 400, 0 LLM calls
        await image_gen_service.update_config(
            {
                "enabled": True,
                "active_backend": "sta1n",
                "sta1n": {"base_url": "https://nai-relay.example.com", "clear_token": True},
            }
        )
        with pytest.raises(AppError) as exc_no_tok:
            await generate_image_for_message(
                db=db,
                llm_client=llm_client,
                image_gen_service=image_gen_service,
                timeline_service=timeline_service,
                ws_hub=ws_hub,
                message_id=msg_id,
                mode="scene",
            )
        assert exc_no_tok.value.status_code == 400
        assert exc_no_tok.value.code == "ERR_IMAGE_GEN_NOT_CONFIGURED"
        assert len(llm_client.complete_calls) == 0
        assert ws_hub.events == []

        # 3. nai_native active without api_key -> 400, 0 LLM calls
        await image_gen_service.update_config(
            {
                "enabled": True,
                "active_backend": "nai_native",
                "nai_native": {"clear_api_key": True},
            }
        )
        with pytest.raises(AppError) as exc_nai:
            await generate_image_for_message(
                db=db,
                llm_client=llm_client,
                image_gen_service=image_gen_service,
                timeline_service=timeline_service,
                ws_hub=ws_hub,
                message_id=msg_id,
                mode="scene",
            )
        assert exc_nai.value.status_code == 400
        assert exc_nai.value.code == "ERR_IMAGE_GEN_NOT_CONFIGURED"
        assert len(llm_client.complete_calls) == 0
        assert ws_hub.events == []

        # 4. provider_factory mock bypasses stored key requirement (preserves unit-test mock compatibility)
        from app.image_gen.base import ImageGenProvider
        from app.image_gen.types import GeneratedImageBytes, ImageGenRequest, ImageGenResult

        class _MockFactoryProvider(ImageGenProvider):
            backend_name = "nai_native"

            async def generate(self, req: ImageGenRequest) -> ImageGenResult:
                png = _make_png(16, 16)
                return ImageGenResult(
                    backend="nai_native",
                    model="mock-model",
                    final_prompt=req.prompt,
                    negative_prompt=req.negative_prompt,
                    seed=1,
                    elapsed_ms=5,
                    images=[GeneratedImageBytes(data=png, mime="image/png", ext="png", width=16, height=16)],
                )

        mock_factory_svc = ImageGenService(
            db=db,
            settings=cfg,
            secrets=secrets,
            provider_factory=lambda _backend, _ctx: _MockFactoryProvider(),
        )
        res_mock = await generate_image_for_message(
            db=db,
            llm_client=llm_client,
            image_gen_service=mock_factory_svc,
            timeline_service=timeline_service,
            ws_hub=ws_hub,
            message_id=msg_id,
            mode="scene",
        )
        assert res_mock["ok"] is True
        assert len(llm_client.complete_calls) == 1
    finally:
        await db.close()
