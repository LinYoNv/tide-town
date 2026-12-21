"""Comprehensive tests for Wave 1B: reply-quote backend chain, WS message.recalled,
Tunnel KV-cache-safe prompt injection, AirCoordinator quote priority, and Bug #4 wiring.

Covers:
1. Same-room reply-quote send (`POST /api/chat/send`), SSE `user_saved`, `GET /api/chat/timeline`,
   and `TimelineService` join summary shape (`id, seq, sender_type, sender_id, sender_name,
   excerpt, has_attachments, attachment_count, recalled, created_at`).
2. Strict validation & privacy isolation:
   - Cross-room quote (e.g. private DM -> group chat) rejected with `ValueError` / HTTP 400.
   - Quoting a recalled message or nonexistent message rejected with `ValueError` / HTTP 400.
   - Recalling the quoted original causes `reply_to.recalled=True`, `excerpt=""`,
     `has_attachments=False`, `attachment_count=0` (zero content leak).
   - `POST /api/chat/messages/{id}/recall` broadcasts WS `message.recalled` with
     `{room_key, recalled_ids, recalled_at}`.
3. LLM context injection & tunnel KV Cache static_prefix stability:
   - `PromptComposer` injects deterministic `[回复 {sender_name}「{excerpt<=80}」]` (and `[含图片]`
     when quoted message had attachments) inline in history without touching `static_prefix`
     byte-for-byte.
   - Visibility boundary: if M1 in the same physical room was only visible to `char_a` and M2
     (visible to `char_a` + `char_b`) quotes M1, `char_a` sees `[回复 ...]` while `char_b` NEVER
     sees M1's excerpt; recalled quoted messages inject nothing.
4. `AirCoordinator.decide_speakers` prioritizes a directly quoted in-room character
   (`level3_reply_quote`, reason explicitly notes `用户本轮直接引用了 {name} 的消息`), while still
   respecting explicit `@mention` and ignoring recalled quotes.
5. Bug #4 orchestration & API wiring:
   - `POST /api/chat/messages/{id}/generate-image` supports and defaults to `mode="auto"`.
   - `TurnOrchestrator._schedule_room_image_turn` loads recent 2~4 visible room messages,
     passes `channel`, `recent_messages`, and `reply_to` to `chat_image` helpers, logs `INFO`
     for both hits and skips (no silent drops), and handles single DM, 3-person group,
     in-person multi-char, and `followup_outcomes` sole-speaker fallback.

External LLM / image-gen backends are explicitly marked `[STUB]`.
"""

from __future__ import annotations

import asyncio
import json
import logging
import struct
import zlib
from pathlib import Path
from typing import Any, AsyncIterator

import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from httpx import ASGITransport, AsyncClient

from app.api import chat as chat_api
from app.auth.service import AuthService
from app.chat.air_coordinator import AirCoordinator
from app.chat.timeline_service import TimelineService, validate_and_save_upload
from app.chat.turn_orchestrator import TurnOrchestrator
from app.config import AppError, Settings
from app.db.crypto import SecretManager
from app.db.database import Database, utc_now_iso
from app.db.migrations import run_migrations
from app.prompt.composer import PromptComposer
from app.prompt.templates import split_system_like_aether_8320
from app.runtime import AppContainer


def _make_png(width: int = 8, height: int = 8) -> bytes:
    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    raw_row = b"\x00" + b"\xcc\x66\x44" * width
    idat = zlib.compress(raw_row * height, level=0)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def _parse_sse(body: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for block in body.split("\n\n"):
        block = block.strip()
        if not block:
            continue
        for line in block.splitlines():
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))
    return events


class _RecordingWSHub:
    """In-memory WS hub capturing `(event_type, payload)` broadcasts."""

    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    async def broadcast(self, event_type: str, payload: dict[str, Any]) -> None:
        self.events.append((event_type, dict(payload)))


class _StubLLMClient:
    """[STUB] Controllable async LLM client recording prompts & returning deterministic replies."""

    def __init__(self, replies_by_char: dict[str, str] | None = None) -> None:
        self.replies_by_char = dict(replies_by_char or {})
        self.stream_calls: list[dict[str, Any]] = []
        self.complete_calls: list[dict[str, Any]] = []

    async def stream_chat(
        self,
        *,
        purpose: str,
        system_prompt: str,
        messages: list[dict[str, Any]],
        manifest: dict[str, Any],
        character_id: str | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        self.stream_calls.append(
            {
                "purpose": purpose,
                "system_prompt": system_prompt,
                "messages": messages,
                "manifest": manifest,
                "character_id": character_id,
            }
        )
        reply = self.replies_by_char.get(character_id or "", "收到啦～")
        trace_id = f"tr_stub_{len(self.stream_calls)}"
        yield {"type": "content_delta", "delta": reply, "trace_id": trace_id}
        yield {"type": "done", "content": reply, "trace_id": trace_id}

    async def complete(
        self,
        *,
        purpose: str,
        system_prompt: str,
        messages: list[dict[str, Any]],
        manifest: dict[str, Any] | None = None,
        character_id: str | None = None,
        params: dict[str, Any] | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> dict[str, Any]:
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
        return {"content": '{"targets": ["char_a"], "followup": false, "reason": "stub"}'}


class _StubImageGenService:
    """[STUB] Minimal ImageGenService stub exposing `get_raw_config()`."""

    def __init__(self, *, enabled: bool = True) -> None:
        self.enabled = enabled

    async def get_raw_config(self) -> dict[str, Any]:
        return {"enabled": self.enabled, "active_backend": "nai_native"}


async def _seed_chars(db: Database) -> None:
    now = utc_now_iso()
    async with db.write_transaction() as conn:
        await conn.execute(
            """
            INSERT INTO characters
              (id, name, aliases_json, short_bio, persona_text, sort_order, enabled, created_at, updated_at)
            VALUES
              ('char_a', '林汐', '["小汐"]', '温柔慵懒的银发室友', '你是{{char}}，陪着{{user}}住在潮汐小镇。', 0, 1, ?, ?),
              ('char_b', '白桃', '["桃桃"]', '元气粘人的白毛室友', '你是{{char}}，爱分享今日穿搭给{{user}}看。', 1, 1, ?, ?)
            """,
            (now, now, now, now),
        )
        await conn.execute(
            """
            INSERT INTO character_states
              (character_id, room_id, activity_text, sleep_state, energy, input_epoch, mood_updated_at, updated_at)
            VALUES
              ('char_a', 'cafe_window', '在咖啡馆窗边看书', 'awake', 80, 1, ?, ?),
              ('char_b', 'bookstore_reading', '在书店挑明信片', 'awake', 85, 1, ?, ?)
            """,
            (now, now, now, now),
        )


async def _build_app(
    tmp_path: Path,
    *,
    image_gen_service: Any = None,
    replies_by_char: dict[str, str] | None = None,
) -> tuple[FastAPI, AppContainer, _StubLLMClient, _RecordingWSHub, str]:
    settings = Settings(data_dir=tmp_path / "data", admin_password="ReplyQuoteTest!2026")
    settings.ensure_data_dirs()

    db = Database(settings.db_path)
    await db.connect()
    await run_migrations(db)
    await _seed_chars(db)
    await db.set_config("user_persona", {"name": "阿明", "description": "小镇房东"})
    await db.set_config("user_room_id", "home_living")
    await db.set_config("phone_debounce_enabled", False)

    secrets = SecretManager(settings.secret_path)
    auth_service = AuthService(db, settings)
    await auth_service.ensure_password_initialized()
    token, _ = await auth_service.login(
        "127.0.0.1",
        "ReplyQuoteTest!2026",
        device_name="pytest-reply",
        device_type="web",
    )

    ws_hub = _RecordingWSHub()
    llm_client = _StubLLMClient(replies_by_char=replies_by_char)
    timeline = TimelineService(db, settings)
    composer = PromptComposer(db, settings, timeline)
    air = AirCoordinator(db, settings, llm_client=llm_client, timeline_service=timeline)
    orchestrator = TurnOrchestrator(
        db=db,
        settings=settings,
        llm_client=llm_client,
        prompt_composer=composer,
        timeline_service=timeline,
        air_coordinator=air,
        ws_hub=ws_hub,
        image_gen_service=image_gen_service,
    )

    container = AppContainer(
        settings=settings,
        db=db,
        secrets=secrets,
        auth_service=auth_service,
        llm_client=llm_client,
        prompt_composer=composer,
        timeline_service=timeline,
        turn_orchestrator=orchestrator,
        air_coordinator=air,
        ws_hub=ws_hub,
        image_gen_service=image_gen_service,
    )

    app = FastAPI()
    app.state.container = container

    @app.exception_handler(AppError)
    async def _handle_app_error(_request: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content=exc.to_dict())

    app.include_router(chat_api.router)
    return app, container, llm_client, ws_hub, token


# ---------------------------------------------------------------------------
# 1. Same-room reply quote, cross-room/recalled 400 guards, recall redaction & WS broadcast
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_reply_quote_send_list_validation_recall_redaction_and_ws_broadcast(
    tmp_path: Path,
) -> None:
    """[STUB] End-to-end REST & TimelineService verification for item 2 reply quotes & WS recall."""
    app, container, llm_client, ws_hub, token = await _build_app(
        tmp_path,
        replies_by_char={
            "char_a": "记得呢，那件米色风衣超显气质。",
            "char_b": "我刚换好白色针织裙啦！",
        },
    )
    headers = {"Authorization": f"Bearer {token}"}

    try:
        timeline = container.timeline_service
        assert timeline is not None

        # Seed a private DM message in phone:dm:char_a (MUST NEVER be quotable in phone:group!)
        dm_secret = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="私聊秘密：偷偷给阿明准备了生日蛋糕",
        )

        # Seed a group message with image attachment in phone:group from char_b
        upload_meta = validate_and_save_upload(container.settings, "outfit.png", _make_png())
        long_text = "今天穿了米白色绞花针织裙配百褶裙摆" * 6  # > 120 chars to verify excerpt truncation
        group_char_b_msg = await timeline.append_message(
            channel="phone",
            room_key="phone:group",
            sender_type="character",
            sender_id="char_b",
            visible_char_ids=["char_a", "char_b"],
            content=long_text,
            attachments=[upload_meta],
        )

        # Seed a group message that will be recalled before quoting
        recalled_target = await timeline.append_message(
            channel="phone",
            room_key="phone:group",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a", "char_b"],
            content="即将被撤回的私密草稿",
        )
        await timeline.recall_message(recalled_target["id"], recall_pair=False)

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            # A. Cross-room quote (private DM -> group chat) MUST fail with HTTP 400!
            cross_resp = await client.post(
                "/api/chat/send",
                headers=headers,
                json={
                    "channel": "phone",
                    "room_key": "phone:group",
                    "visible_char_ids": ["char_a", "char_b"],
                    "content": "你看她私聊说什么了",
                    "reply_to_message_id": dm_secret["id"],
                },
            )
            assert cross_resp.status_code == 400, cross_resp.text
            assert cross_resp.json()["error"]["code"] == "ERR_INVALID_REPLY_TARGET"

            # Direct TimelineService call also raises ValueError on cross-room quote
            with pytest.raises(ValueError):
                await timeline.append_message(
                    channel="phone",
                    room_key="phone:group",
                    sender_type="user",
                    sender_id="user",
                    visible_char_ids=["char_a", "char_b"],
                    content="跨房偷渡",
                    reply_to_message_id=dm_secret["id"],
                )

            # B. Quoting a recalled message MUST fail with HTTP 400!
            rec_quote_resp = await client.post(
                "/api/chat/send",
                headers=headers,
                json={
                    "channel": "phone",
                    "room_key": "phone:group",
                    "visible_char_ids": ["char_a", "char_b"],
                    "content": "引用已撤回消息",
                    "reply_to_message_id": recalled_target["id"],
                },
            )
            assert rec_quote_resp.status_code == 400, rec_quote_resp.text
            assert rec_quote_resp.json()["error"]["code"] == "ERR_INVALID_REPLY_TARGET"

            # C. Quoting a nonexistent message MUST fail with HTTP 400!
            missing_quote_resp = await client.post(
                "/api/chat/send",
                headers=headers,
                json={
                    "channel": "phone",
                    "room_key": "phone:group",
                    "visible_char_ids": ["char_a", "char_b"],
                    "content": "引用不存在消息",
                    "reply_to_message_id": 999999,
                },
            )
            assert missing_quote_resp.status_code == 400, missing_quote_resp.text
            assert missing_quote_resp.json()["error"]["code"] == "ERR_INVALID_REPLY_TARGET"

            # D. Valid same-room quote succeeds -> SSE user_saved carries reply_to + AirCoordinator prioritizes char_b!
            send_resp = await client.post(
                "/api/chat/send",
                headers=headers,
                json={
                    "channel": "phone",
                    "room_key": "phone:group",
                    "visible_char_ids": ["char_a", "char_b"],
                    "content": "这条裙子真好看呀",
                    "reply_to_message_id": group_char_b_msg["id"],
                },
            )
            assert send_resp.status_code == 200, send_resp.text
            events = _parse_sse(send_resp.text)

            user_saved = next(e for e in events if e.get("type") == "user_saved")
            quoted_user_msg_id = int(user_saved["message_id"])
            assert user_saved["reply_to_message_id"] == group_char_b_msg["id"]
            assert user_saved["reply_to"]["id"] == group_char_b_msg["id"]
            assert user_saved["reply_to"]["sender_type"] == "character"
            assert user_saved["reply_to"]["sender_id"] == "char_b"
            assert user_saved["reply_to"]["sender_name"] == "白桃"
            assert user_saved["reply_to"]["has_attachments"] is True
            assert user_saved["reply_to"]["attachment_count"] == 1
            assert user_saved["reply_to"]["recalled"] is False
            assert len(user_saved["reply_to"]["excerpt"]) <= 120
            assert user_saved["message"]["reply_to"] == user_saved["reply_to"]

            # AirCoordinator prioritized directly quoted char_b in 3-person group
            air_evt = next(e for e in events if e.get("type") == "air_decision")
            assert air_evt["targets"] == ["char_b"]
            assert air_evt["level"] == "level3_reply_quote"
            assert "用户本轮直接引用了 白桃 的消息" in air_evt["reason"]

            # GET /api/chat/timeline returns joined reply_to summary
            tl_resp = await client.get("/api/chat/timeline?room_key=phone:group", headers=headers)
            assert tl_resp.status_code == 200
            msgs = tl_resp.json()["messages"]
            saved_row = next(m for m in msgs if m["id"] == quoted_user_msg_id)
            assert saved_row["reply_to_message_id"] == group_char_b_msg["id"]
            rt = saved_row["reply_to"]
            assert rt["id"] == group_char_b_msg["id"]
            assert rt["seq"] == group_char_b_msg["seq"]
            assert rt["sender_name"] == "白桃"
            assert rt["recalled"] is False
            assert rt["has_attachments"] is True
            assert rt["attachment_count"] == 1
            assert rt["excerpt"].startswith("今天穿了米白色绞花针织裙")
            assert rt["created_at"] == group_char_b_msg["created_at"]

            # E. Recall the original quoted message via REST -> WS message.recalled broadcast
            #    AND subsequent timeline/get_message MUST redact excerpt="" & recalled=True!
            ws_hub.events.clear()
            recall_resp = await client.post(
                f"/api/chat/messages/{group_char_b_msg['id']}/recall",
                headers=headers,
                json={"recall_pair": False},
            )
            assert recall_resp.status_code == 200, recall_resp.text
            recall_body = recall_resp.json()
            assert recall_body["recalled_ids"] == [group_char_b_msg["id"]]
            assert recall_body["room_key"] == "phone:group"
            assert recall_body["recalled_at"]

            recalled_ws = [p for ev, p in ws_hub.events if ev == "message.recalled"]
            assert len(recalled_ws) == 1
            assert recalled_ws[0]["room_key"] == "phone:group"
            assert recalled_ws[0]["recalled_ids"] == [group_char_b_msg["id"]]
            assert recalled_ws[0]["recalled_at"] == recall_body["recalled_at"]

            # Verify privacy iron rule: recalled quote MUST NOT leak original text or attachment count
            tl_after = await client.get("/api/chat/timeline?room_key=phone:group", headers=headers)
            assert tl_after.status_code == 200
            row_after = next(m for m in tl_after.json()["messages"] if m["id"] == quoted_user_msg_id)
            assert row_after["reply_to"]["id"] == group_char_b_msg["id"]
            assert row_after["reply_to"]["recalled"] is True
            assert row_after["reply_to"]["excerpt"] == ""
            assert row_after["reply_to"]["has_attachments"] is False
            assert row_after["reply_to"]["attachment_count"] == 0

            # Also verify get_message directly
            direct_after = await timeline.get_message(quoted_user_msg_id)
            assert direct_after is not None
            assert direct_after["reply_to"]["recalled"] is True
            assert direct_after["reply_to"]["excerpt"] == ""
    finally:
        await container.turn_orchestrator.flush_post_turn_tasks(timeout=5.0)
        await container.db.close()


# ---------------------------------------------------------------------------
# 2. PromptComposer inline reply quote injection, visibility isolation & tunnel static_prefix invariance
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_composer_reply_quote_injection_visibility_and_static_prefix_invariant(
    tmp_path: Path,
) -> None:
    """Verify inline `[回复 ...]` rendering, <=80 char excerpt, visibility isolation,
    recalled silence, and byte-for-byte invariant tunnel `static_prefix`."""
    _app, container, _llm, _ws, _token = await _build_app(tmp_path)
    try:
        timeline = container.timeline_service
        composer = container.prompt_composer
        assert timeline is not None and composer is not None

        # Baseline prompt BEFORE any quoted messages (record static_prefix via tunnel splitter)
        baseline = await composer.build(
            character_id="char_a",
            channel="in_person",
            room_id="home_living",
            room_key="room:home_living",
        )
        baseline_static, _ = split_system_like_aether_8320(baseline.system_prompt)
        baseline_static_slots = [
            (s["slot_key"], s["rendered_text"])
            for s in baseline.manifest["slots"]
            if s["section"] == "static_prefix"
        ]

        # M1: in home_living when ONLY char_a is present (private to char_a, NOT visible to char_b!)
        m1_private_in_room = await timeline.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="绝密私房话：我把备用钥匙藏在玄关花盆下面了",
        )

        # M2: later char_b enters home_living; user sends M2 visible to BOTH, quoting M1
        m2_quotes_m1 = await timeline.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a", "char_b"],
            content="嗯嗯我记住了",
            reply_to_message_id=m1_private_in_room["id"],
        )

        # M3: co-visible message with image & >80 char content
        img_meta = validate_and_save_upload(container.settings, "tea.png", _make_png())
        m3_covis = await timeline.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="character",
            sender_id="char_b",
            visible_char_ids=["char_a", "char_b"],
            content="我刚泡了一大壶桂花乌龙茶，还摆了两盘刚烤好的黄油曲奇和草莓大福，大家快过来尝尝味道怎么样，趁热吃最香甜啦，顺便帮我拍张照片留念一下吧，今天光线真的特别温柔柔和呢！",
            attachments=[img_meta],
        )

        # M4: user replies quoting M3 (visible to both char_a and char_b)
        await timeline.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a", "char_b"],
            content="来啦来啦，留一块曲奇给我！",
            reply_to_message_id=m3_covis["id"],
        )

        # Build prompt for char_a (can see BOTH M1 and M3)
        prompt_a = await composer.build(
            character_id="char_a",
            channel="in_person",
            room_id="home_living",
            room_key="room:home_living",
        )
        static_a, _ = split_system_like_aether_8320(prompt_a.system_prompt)
        static_slots_a = [
            (s["slot_key"], s["rendered_text"])
            for s in prompt_a.manifest["slots"]
            if s["section"] == "static_prefix"
        ]
        # Tunnel KV Cache guarantee: static_prefix is 100% byte-for-byte unchanged!
        assert static_a == baseline_static
        assert static_slots_a == baseline_static_slots

        all_a_text = "\n".join(
            m["content"] if isinstance(m["content"], str) else json.dumps(m["content"], ensure_ascii=False)
            for m in prompt_a.messages
        )
        # char_a sees M1 quote AND M3 quote (bounded <= 80 chars + [含图片])
        assert "[回复 林汐「绝密私房话：我把备用钥匙藏在玄关花盆下面了」]\n" in all_a_text
        assert "[回复 白桃「" in all_a_text
        assert "」][含图片]\n" in all_a_text
        # Verify M3 excerpt inside `[回复 白桃「...」]` is strictly <= 80 chars
        marker = "[回复 白桃「"
        start_idx = all_a_text.index(marker) + len(marker)
        end_idx = all_a_text.index("」]", start_idx)
        rendered_excerpt = all_a_text[start_idx:end_idx]
        assert len(rendered_excerpt) <= 80

        # Build prompt for char_b: MUST see M3 quote, MUST NEVER leak M1's private secret!
        prompt_b = await composer.build(
            character_id="char_b",
            channel="in_person",
            room_id="home_living",
            room_key="room:home_living",
        )
        all_b_text = "\n".join(
            m["content"] if isinstance(m["content"], str) else json.dumps(m["content"], ensure_ascii=False)
            for m in prompt_b.messages
        )
        assert "绝密私房话" not in all_b_text
        assert "玄关花盆" not in all_b_text
        assert "[回复 白桃「" in all_b_text

        # Now recall M3 -> composer MUST NOT inject `[回复 白桃...]` anymore!
        await timeline.recall_message(m3_covis["id"], recall_pair=False)
        prompt_a_after_recall = await composer.build(
            character_id="char_a",
            channel="in_person",
            room_id="home_living",
            room_key="room:home_living",
        )
        all_a_after = "\n".join(
            m["content"] if isinstance(m["content"], str) else json.dumps(m["content"], ensure_ascii=False)
            for m in prompt_a_after_recall.messages
        )
        assert "桂花乌龙茶" not in all_a_after
        assert "[回复 白桃" not in all_a_after
        # M2's reply to M1 (unrecalled) is still visible to char_a
        assert m2_quotes_m1["id"] > 0
        assert "[回复 林汐「绝密私房话：我把备用钥匙藏在玄关花盆下面了」]" in all_a_after
    finally:
        await container.db.close()


# ---------------------------------------------------------------------------
# 3. AirCoordinator reply_to priority & explicit @mention precedence
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_air_coordinator_reply_quote_priority_and_overrides(tmp_path: Path) -> None:
    """Direct reply quote of an in-room character prioritizes them; explicit @mention still wins;
    recalled quote is ignored."""
    _app, container, llm_client, _ws, _token = await _build_app(tmp_path)
    try:
        air = container.air_coordinator
        assert air is not None

        reply_to_b = {
            "id": 42,
            "seq": 42,
            "sender_type": "character",
            "sender_id": "char_b",
            "sender_name": "白桃",
            "excerpt": "我刚换了白色针织裙！",
            "has_attachments": False,
            "attachment_count": 0,
            "recalled": False,
            "created_at": utc_now_iso(),
        }

        # Unaddressed message quoting char_b -> prioritizes char_b deterministically
        dec_quote = await air.decide_speakers(
            "phone:group",
            "照片呢？",
            ["char_a", "char_b"],
            reply_to=reply_to_b,
        )
        assert dec_quote.targets == ["char_b"]
        assert dec_quote.level == "level3_reply_quote"
        assert "用户本轮直接引用了 白桃 的消息" in dec_quote.reason

        # Explicit @林汐 still takes precedence over quoting char_b
        dec_at = await air.decide_speakers(
            "phone:group",
            "@林汐 你看她这条消息",
            ["char_a", "char_b"],
            reply_to=reply_to_b,
        )
        assert dec_at.targets == ["char_a"]
        assert dec_at.level == "level1_at_mention"

        # Recalled reply_to MUST NOT trigger level3_reply_quote; without decision routes it degrades cleanly to local rules (never calling chat LLM)
        recalled_reply = {**reply_to_b, "recalled": True, "excerpt": ""}
        dec_recalled = await air.decide_speakers(
            "phone:group",
            "嗯？",
            ["char_a", "char_b"],
            reply_to=recalled_reply,
        )
        assert dec_recalled.level != "level3_reply_quote"
        assert dec_recalled.level == "fallback_recent"
        assert dec_recalled.reason == "no_decision_routes_configured"
        assert llm_client.complete_calls == []
    finally:
        await container.db.close()


# ---------------------------------------------------------------------------
# 4. Bug #4 wiring: generate-image mode="auto", recent_messages + channel + reply_to + INFO logs + followup fallback
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_bug4_chat_image_api_auto_mode_and_orchestrator_wiring(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """[STUB] Verify REST `mode="auto"` default/passthrough, orchestrator recent_messages +
    channel + reply_to forwarding, INFO logging (no silent drops), and followup fallback."""
    img_stub = _StubImageGenService(enabled=True)
    app, container, _llm, _ws, token = await _build_app(
        tmp_path,
        image_gen_service=img_stub,
        replies_by_char={
            "char_a": "我在窗边喝拿铁呢。",
            "char_b": "（举起手机对准镜子咔嚓拍了一张）给你发过去啦～",
        },
    )
    headers = {"Authorization": f"Bearer {token}"}

    try:
        timeline = container.timeline_service
        orchestrator = container.turn_orchestrator
        assert timeline is not None and orchestrator is not None

        # --- Part A: POST /api/chat/messages/{id}/generate-image defaults to mode="auto" ---
        api_gen_calls: list[dict[str, Any]] = []

        async def _fake_api_generate_image_for_message(**kwargs: Any) -> dict[str, Any]:
            api_gen_calls.append(dict(kwargs))
            effective_mode = "selfie" if kwargs.get("mode") == "auto" else str(kwargs.get("mode"))
            return {
                "ok": True,
                "message_id": kwargs["message_id"],
                "mode": effective_mode,
                "attachment": {"id": "gen_stub_auto", "mode": effective_mode, "source": "generated"},
                "final_prompt": "1girl, solo, selfie",
                "elapsed_ms": 15,
            }

        monkeypatch.setattr(chat_api, "generate_image_for_message", _fake_api_generate_image_for_message)

        phone_reply = await timeline.append_message(
            channel="phone",
            room_key="phone:group",
            sender_type="character",
            sender_id="char_b",
            visible_char_ids=["char_a", "char_b"],
            content="（举起手机对准镜子咔嚓拍了一张）发给你啦！",
        )

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            # Explicit mode="auto"
            r_auto = await client.post(
                f"/api/chat/messages/{phone_reply['id']}/generate-image",
                headers=headers,
                json={"mode": "auto"},
            )
            assert r_auto.status_code == 200, r_auto.text
            assert api_gen_calls[-1]["mode"] == "auto"
            assert r_auto.json()["mode"] == "selfie"

            # Empty body defaults to mode="auto"
            r_default = await client.post(
                f"/api/chat/messages/{phone_reply['id']}/generate-image",
                headers=headers,
            )
            assert r_default.status_code == 200, r_default.text
            assert api_gen_calls[-1]["mode"] == "auto"

        # --- Part B: TurnOrchestrator._schedule_room_image_turn forwards channel, recent_messages, reply_to ---
        from app.chat import turn_orchestrator as to_mod

        detect_calls: list[dict[str, Any]] = []
        resolve_calls: list[dict[str, Any]] = []
        orch_gen_calls: list[dict[str, Any]] = []

        def _spy_detect(
            user_text: str,
            *,
            channel: str | None = None,
            recent_messages: list[dict[str, Any]] | None = None,
        ) -> tuple[str | None, str]:
            detect_calls.append(
                {
                    "user_text": user_text,
                    "channel": channel,
                    "recent_messages": list(recent_messages or []),
                }
            )
            if "照片呢" in user_text:
                has_prior_photo_ctx = any(
                    ("拍一张" in str(m.get("content") or "") or "咔嚓" in str(m.get("content") or ""))
                    for m in (recent_messages or [])
                )
                if has_prior_photo_ctx:
                    return "selfie", "selfie:followup_context"
                return None, "no_match"
            if "拍一张" in user_text:
                return ("selfie" if channel == "phone" else "scene"), "selfie:拍一张"
            return None, "no_match"

        def _spy_resolve(
            mode: str,
            user_text: str,
            reply_items: list[dict[str, Any]],
            room_chars: list[dict[str, Any]] | None = None,
            *,
            reply_to: dict[str, Any] | None = None,
        ) -> dict[str, Any] | None:
            resolve_calls.append(
                {
                    "mode": mode,
                    "user_text": user_text,
                    "reply_items": list(reply_items),
                    "reply_to": reply_to,
                }
            )
            if not reply_items:
                return None
            target_item = reply_items[-1]
            if isinstance(reply_to, dict) and reply_to.get("sender_type") == "character":
                for item in reply_items:
                    if item["character_id"] == reply_to.get("sender_id"):
                        target_item = item
                        break
            return {
                "message_id": target_item["message_id"],
                "character_id": target_item["character_id"],
                "companion_char_ids": [],
                "mode": mode,
            }

        async def _spy_generate(**kwargs: Any) -> dict[str, Any]:
            orch_gen_calls.append(dict(kwargs))
            return {"ok": True, "message_id": kwargs["message_id"], "mode": kwargs["mode"]}

        monkeypatch.setattr(to_mod, "detect_chat_image_intent", _spy_detect)
        monkeypatch.setattr(to_mod, "resolve_chat_image_target", _spy_resolve)
        monkeypatch.setattr(to_mod, "generate_image_for_message", _spy_generate)

        # Seed prior turn in phone:group ("桃桃今天穿啥衣服，拍一张我看看")
        await timeline.append_message(
            channel="phone",
            room_key="phone:group",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a", "char_b"],
            content="桃桃今天穿啥衣服，拍一张我看看",
        )
        prior_char_b_reply = await timeline.append_message(
            channel="phone",
            room_key="phone:group",
            sender_type="character",
            sender_id="char_b",
            visible_char_ids=["char_a", "char_b"],
            content="我穿了白色针织裙呀～",
        )

        # Send follow-up "照片呢" quoting char_b in 3-person phone:group!
        with caplog.at_level(logging.INFO, logger=to_mod.logger.name):
            async for _ in orchestrator.send_turn(
                channel="phone",
                room_key="phone:group",
                visible_char_ids=["char_a", "char_b"],
                content="照片呢",
                reply_to_message_id=prior_char_b_reply["id"],
            ):
                pass
            await orchestrator.flush_post_turn_tasks(timeout=5.0)

        assert len(detect_calls) == 1
        assert detect_calls[0]["channel"] == "phone"
        # recent_messages carries prior turn context and EXCLUDES the current "照片呢" trigger
        recent_contents = [m["content"] for m in detect_calls[0]["recent_messages"]]
        assert any("拍一张我看看" in c for c in recent_contents)
        assert not any(c == "照片呢" for c in recent_contents)
        assert 1 <= len(recent_contents) <= 4

        assert len(resolve_calls) == 1
        assert resolve_calls[0]["reply_to"] is not None
        assert resolve_calls[0]["reply_to"]["id"] == prior_char_b_reply["id"]

        assert len(orch_gen_calls) == 1
        assert orch_gen_calls[0]["mode"] == "selfie"
        assert orch_gen_calls[0]["reply_to"]["id"] == prior_char_b_reply["id"]

        # Verify INFO logs emitted for match
        info_messages = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
        assert any(
            "Auto chat image intent matched" in m
            and "room_key=phone:group" in m
            and "channel=phone" in m
            and "mode=selfie" in m
            for m in info_messages
        )

        # Non-image turn MUST also emit INFO skip log (zero silent drops!)
        caplog.clear()
        with caplog.at_level(logging.INFO, logger=to_mod.logger.name):
            async for _ in orchestrator.send_turn(
                channel="phone",
                room_key="phone:dm:char_a",
                visible_char_ids=["char_a"],
                content="今天喝美式还是拿铁？",
            ):
                pass
            await orchestrator.flush_post_turn_tasks(timeout=5.0)

        skip_logs = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
        assert any(
            "Auto chat image skipped" in m
            and "room_key=phone:dm:char_a" in m
            and "channel=phone" in m
            and "reason=no_match" in m
            and "今天喝美式还是拿铁" in m
            for m in skip_logs
        )

        # --- Part C: followup_outcomes sole-speaker fallback vs bare is_followup=True skip ---
        pre_gen_count = len(orch_gen_calls)
        cur_epoch_row = await container.db.fetchone(
            "SELECT input_epoch FROM character_states WHERE character_id = 'char_b'"
        )
        cur_epoch_b = int(cur_epoch_row["input_epoch"]) if cur_epoch_row else 1

        # Bare is_followup=True inside outcomes without followup_outcomes -> skipped
        orchestrator._schedule_room_image_turn(
            room_key="phone:group",
            room_char_ids=["char_a", "char_b"],
            outcomes=[
                {
                    "character_id": "char_b",
                    "character_name": "白桃",
                    "is_followup": True,
                    "aborted": False,
                    "silent": False,
                    "content": "我也来凑热闹",
                    "saved_msg": prior_char_b_reply,
                    "expected_epoch": cur_epoch_b,
                    "trigger_message_id": None,
                    "user_text": "拍一张我看看",
                }
            ],
            channel="phone",
        )
        await orchestrator.flush_post_turn_tasks(timeout=5.0)
        assert len(orch_gen_calls) == pre_gen_count

        # Explicit followup_outcomes sole-speaker fallback -> triggers cleanly!
        orchestrator._schedule_room_image_turn(
            room_key="phone:group",
            room_char_ids=["char_a", "char_b"],
            outcomes=[],
            followup_outcomes=[
                {
                    "character_id": "char_b",
                    "character_name": "白桃",
                    "is_followup": True,
                    "aborted": False,
                    "silent": False,
                    "content": "好呀咔嚓拍一张！",
                    "saved_msg": prior_char_b_reply,
                    "expected_epoch": cur_epoch_b,
                    "trigger_message_id": None,
                    "user_text": "拍一张我看看",
                }
            ],
            channel="phone",
        )
        await orchestrator.flush_post_turn_tasks(timeout=5.0)
        assert len(orch_gen_calls) == pre_gen_count + 1
        assert orch_gen_calls[-1]["message_id"] == prior_char_b_reply["id"]
    finally:
        await container.turn_orchestrator.flush_post_turn_tasks(timeout=5.0)
        await container.db.close()
