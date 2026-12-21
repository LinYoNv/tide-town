"""End-to-end backend integration tests for the TV Watch-Together extension (Wave 2 wiring).

All SQLite schema/migrations, Settings, LLMClient route resolution & WireInspector, PromptComposer,
AirCoordinator, TurnOrchestrator, MemorySummarizer, MapService, WorldService, TvService, and
FastAPI `create_app()` lifespan execute against real production code.

Only external network/LLM transports are replaced with deterministic in-memory doubles, explicitly
marked ``[STUB]``.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import re
import struct
import time
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncIterator

import httpx
import pytest
from fastapi.testclient import TestClient

from app.chat.air_coordinator import AirCoordinator
from app.chat.timeline_service import TimelineService
from app.chat.turn_orchestrator import TurnOrchestrator
from app.config import AppError, Settings
from app.db.crypto import SecretManager
from app.db.database import Database, utc_now_iso
from app.db.migrations import BUILTIN_TIDE_TOWN_WORLD_ID, SCHEMA_VERSION, run_migrations
from app.llm.client import LLMClient, LLMResult, ResolvedRoute
from app.llm.decision_client import DecisionClient
from app.llm.wire_inspector import WireInspector
from app.main import create_app
from app.memory.summarizer import MemorySummarizer, _guard_tv_memory_facts
from app.prompt.composer import PromptComposer
from app.prompt.templates import split_system_like_aether_8320
from app.tv.models import (
    DEFAULT_TV_CONFIG,
    TV_CONFIG_KEY,
    TV_STATE_UPDATED_EVENT,
    DanmakuPeak,
    TimelineCue,
    TvConfigUpdateRequest,
    TvLiveFrameRequest,
    TvLoadRequest,
    TvMediaItem,
    TvReactRequest,
    TvSyncRequest,
    VideoDigest,
    make_tv_room_key,
)
from app.tv.service import LIVE_STATE_MAX_CHARS, TvService
from app.world.map_service import MapService
from app.world.world_service import WorldService

TEST_ADMIN_PASSWORD = "TvIntegrationPass!2026"


# ---------------------------------------------------------------------------
# Helpers & Deterministic [STUB] Doubles
# ---------------------------------------------------------------------------


def _make_png(width: int = 16, height: int = 12, rgb: tuple[int, int, int] = (205, 118, 82)) -> bytes:
    """Create a valid minimal RGB PNG with genuine magic bytes and CRC."""

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    row = bytes([0]) + bytes(rgb) * width
    idat = zlib.compress(row * height, level=0)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def _make_png_data_uri(width: int = 16, height: int = 12) -> str:
    return "data:image/png;base64," + base64.b64encode(_make_png(width, height)).decode("ascii")


def _sse_openai_chunks(content: str) -> bytes:
    return (
        "".join(
            [
                "data: "
                + json.dumps(
                    {"choices": [{"delta": {"content": content}, "finish_reason": None}]},
                    ensure_ascii=False,
                )
                + "\n\n",
                "data: "
                + json.dumps(
                    {
                        "choices": [{"delta": {}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 60, "completion_tokens": 18, "total_tokens": 78},
                    },
                    ensure_ascii=False,
                )
                + "\n\n",
                "data: [DONE]\n\n",
            ]
        ).encode("utf-8")
    )


class _StubWsHub:
    """In-memory WebSocket hub event recorder [STUB]."""

    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    async def broadcast(self, event_type: str, payload: dict[str, Any]) -> int:
        self.events.append((event_type, dict(payload)))
        return 1

    def event_types(self) -> list[str]:
        return [etype for etype, _ in self.events]


class _StubStreamLLMClient:
    """Controllable streaming & completion LLM double [STUB] for TurnOrchestrator / Air / Summarizer."""

    def __init__(self, *, default_reply: str = "这一段画面挺有意思的。") -> None:
        self.default_reply = default_reply
        self.stream_calls: list[dict[str, Any]] = []
        self.complete_calls: list[dict[str, Any]] = []
        self.stream_queue: list[dict[str, Any]] = []
        self.complete_queue: list[str] = []

    async def stream_chat(
        self,
        *,
        purpose: str,
        system_prompt: str,
        messages: list[dict[str, Any]],
        manifest: dict[str, Any],
        character_id: str | None = None,
        cancel_event: asyncio.Event | None = None,
        route_override: ResolvedRoute | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        call_idx = len(self.stream_calls) + 1
        self.stream_calls.append(
            {
                "purpose": purpose,
                "system_prompt": system_prompt,
                "messages": json.loads(json.dumps(messages, ensure_ascii=False)),
                "manifest": json.loads(json.dumps(manifest, ensure_ascii=False)),
                "character_id": character_id,
                "route_override": route_override,
            }
        )
        spec = self.stream_queue.pop(0) if self.stream_queue else {"content": self.default_reply}
        trace_id = spec.get("trace_id", f"tr_tv_stub_{call_idx}")
        started_event: asyncio.Event | None = spec.get("started_event")
        wait_for_cancel: bool = bool(spec.get("wait_for_cancel", False))
        chunks: list[str] = list(spec.get("chunks") or [spec.get("content", self.default_reply)])
        chunk_delay: float = float(spec.get("chunk_delay", 0.0))

        for idx, chunk in enumerate(chunks):
            if idx == 0 and started_event is not None:
                started_event.set()
            if wait_for_cancel and cancel_event is not None:
                try:
                    await asyncio.wait_for(cancel_event.wait(), timeout=2.0)
                except asyncio.TimeoutError:
                    pass
                if cancel_event.is_set():
                    raise asyncio.CancelledError("stub stream cancelled by cancel_event")
            if chunk_delay > 0 and idx > 0:
                await asyncio.sleep(chunk_delay)
            if cancel_event is not None and cancel_event.is_set():
                raise asyncio.CancelledError("stub stream cancelled")
            yield {"type": "content_delta", "delta": chunk, "trace_id": trace_id}

        yield {
            "type": "done",
            "content": "".join(chunks),
            "thought_content": "",
            "raw_reasoning": "",
            "trace_id": trace_id,
            "provider_id": "prov_stub",
            "model_id": "stub-rp-model",
        }

    async def complete(
        self,
        *,
        purpose: str,
        system_prompt: str,
        messages: list[dict[str, Any]],
        manifest: dict[str, Any],
        character_id: str | None = None,
        params: dict[str, Any] | None = None,
        cancel_event: asyncio.Event | None = None,
        disable_thinking: bool | None = None,
        allow_fallback: bool = True,
        route_override: ResolvedRoute | None = None,
    ) -> LLMResult:
        if cancel_event is not None and cancel_event.is_set():
            raise asyncio.CancelledError("stub complete cancelled")
        self.complete_calls.append(
            {
                "purpose": purpose,
                "system_prompt": system_prompt,
                "messages": json.loads(json.dumps(messages, ensure_ascii=False)),
                "manifest": json.loads(json.dumps(manifest, ensure_ascii=False)),
                "character_id": character_id,
                "params": params,
                "route_override": route_override,
            }
        )
        content = self.complete_queue.pop(0) if self.complete_queue else "{}"
        return LLMResult(
            content=content,
            thought_content="",
            raw_reasoning="",
            trace_id=f"tr_cmp_{len(self.complete_calls)}",
            provider_id=route_override.provider["id"] if route_override else "prov_stub",
            model_id=route_override.model_id if route_override else "stub-util-model",
        )


class _StubDecisionTransport:
    """[STUB: HTTP upstream] MockTransport handler recording real DecisionClient `/systemone` requests."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.queue: list[dict[str, Any]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        self.calls.append(
            {
                "url": str(request.url),
                "headers": dict(request.headers),
                "body": payload,
            }
        )
        if self.queue:
            return httpx.Response(200, json=self.queue.pop(0))
        questions = payload.get("questions") or {}
        answers: dict[str, Any] = {}
        for qid, qspec in questions.items():
            qtype = str(qspec.get("type") or "")
            if qtype == "choice":
                criteria = qspec.get("criteria") or {}
                first_opt = next(iter(criteria), "c0")
                answers[qid] = {
                    "type": "choice",
                    "choice": first_opt,
                    "probabilities": {first_opt: 0.9},
                    "confidence": 0.9,
                }
            else:
                answers[qid] = {"type": "noul", "noul": 0.1, "confidence": 0.8}
        return httpx.Response(200, json={"answers": answers, "usage": {"input_tokens": 20, "output_tokens": 0}})


@dataclass
class _SeededEnv:
    settings: Settings
    db: Database
    secrets: SecretManager
    ws_hub: _StubWsHub
    timeline: TimelineService
    llm: _StubStreamLLMClient
    tv_service: TvService
    composer: PromptComposer
    air: AirCoordinator
    orchestrator: TurnOrchestrator
    decision_stub: _StubDecisionTransport
    decision_http: httpx.AsyncClient
    decision_client: DecisionClient


async def _seed_character(
    db: Database,
    *,
    char_id: str,
    name: str,
    aliases: list[str],
    room_id: str = "home_living",
    sleep_state: str = "awake",
    persona: str = "温和直爽的室友，喜欢一起聊日常与美食。",
) -> None:
    now = utc_now_iso()
    async with db.write_transaction() as conn:
        await conn.execute(
            """
            INSERT INTO characters
              (id, name, aliases_json, persona_text, short_bio, enabled, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, 1, ?, ?)
            """,
            (
                char_id,
                name,
                json.dumps(aliases, ensure_ascii=False),
                persona,
                f"{name}，住在潮汐小镇。",
                now,
                now,
            ),
        )
        await conn.execute(
            """
            INSERT INTO character_states
              (character_id, room_id, sleep_state, energy, activity_text, mood_updated_at, updated_at)
            VALUES (?, ?, ?, 80, '在客厅休息', ?, ?)
            """,
            (char_id, room_id, sleep_state, now, now),
        )


async def _build_seeded_env(tmp_path: Path) -> _SeededEnv:
    settings = Settings(data_dir=tmp_path / "data", admin_password=TEST_ADMIN_PASSWORD)
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    await run_migrations(db)

    secrets = SecretManager(settings.secret_path)
    ws_hub = _StubWsHub()
    timeline = TimelineService(db=db, settings=settings)
    llm = _StubStreamLLMClient()
    tv_service = TvService(
        db=db,
        settings=settings,
        secrets=secrets,
        llm_client=llm,
        ws_hub=ws_hub,
    )
    composer = PromptComposer(
        db=db,
        settings=settings,
        timeline_service=timeline,
        tv_service=tv_service,
    )
    decision_stub = _StubDecisionTransport()
    decision_http = httpx.AsyncClient(transport=httpx.MockTransport(decision_stub))
    decision_client = DecisionClient(
        db=db,
        settings=settings,
        secrets=secrets,
        http_client=decision_http,
    )
    air = AirCoordinator(
        db=db,
        settings=settings,
        llm_client=llm,
        timeline_service=timeline,
        decision_client=decision_client,
    )
    orchestrator = TurnOrchestrator(
        db=db,
        settings=settings,
        llm_client=llm,
        prompt_composer=composer,
        timeline_service=timeline,
        air_coordinator=air,
        ws_hub=ws_hub,
        tv_service=tv_service,
    )
    tv_service.turn_orchestrator = orchestrator

    await db.set_config("user_location", {"room_id": "home_living", "updated_at": utc_now_iso()})
    await db.set_config("user_persona", {"name": "阿潮", "bio": "住在潮汐小镇的普通住户。"})

    return _SeededEnv(
        settings=settings,
        db=db,
        secrets=secrets,
        ws_hub=ws_hub,
        timeline=timeline,
        llm=llm,
        tv_service=tv_service,
        composer=composer,
        air=air,
        orchestrator=orchestrator,
        decision_stub=decision_stub,
        decision_http=decision_http,
        decision_client=decision_client,
    )


async def _enable_tv_and_open_media(
    tv_service: TvService,
    *,
    room_id: str = "home_living",
    title: str = "海风食谱 · 第1集",
    source_kind: str = "bilibili",
    current_time_sec: float = 30.0,
    attach_live_frame_to_chat: bool = False,
    auto_comment_enabled: bool = False,
    digest: VideoDigest | None = None,
) -> None:
    await tv_service.update_config(
        TvConfigUpdateRequest(
            enabled=True,
            room_id_by_world={BUILTIN_TIDE_TOWN_WORLD_ID: room_id},
            attach_live_frame_to_chat=attach_live_frame_to_chat,
            auto_comment_enabled=auto_comment_enabled,
            auto_comment_cooldown_sec=20,
            auto_comment_max_speakers=2,
        )
    )
    await tv_service.open_tv(room_id=room_id, world_id=BUILTIN_TIDE_TOWN_WORLD_ID)
    key = make_tv_room_key(BUILTIN_TIDE_TOWN_WORLD_ID, room_id)
    runtime = tv_service._sessions[key]
    runtime.is_open = True
    runtime.is_playing = True
    runtime.current_time_sec = current_time_sec
    runtime.current_item = TvMediaItem(
        item_id="tv_item_int_1",
        source_kind=source_kind,  # type: ignore[arg-type]
        source_url="https://www.bilibili.com/video/BV1xx411c7mD",
        external_id="BV1xx411c7mD",
        title=title,
        author="海边厨房",
        duration_sec=300.0,
        playback_mode="bilibili_iframe",
        understanding_level="vision_and_text",
        digest_status="ready",
        added_at=utc_now_iso(),
    )
    if digest is not None:
        runtime.digest = digest


async def _drain_run_queue(queue: asyncio.Queue[dict[str, Any] | None], timeout_s: float = 5.0) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    while True:
        item = await asyncio.wait_for(queue.get(), timeout=timeout_s)
        if item is None:
            break
        events.append(item)
    return events


def _extract_image_urls_from_messages(messages: list[dict[str, Any]]) -> list[str]:
    urls: list[str] = []
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    img = part.get("image_url")
                    if isinstance(img, dict) and img.get("url"):
                        urls.append(str(img["url"]))
    return urls


# ---------------------------------------------------------------------------
# 1. Config (`tv_cache_dir`) & Schema v12 Migration + ON DELETE CASCADE
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_config_tv_cache_dir_and_schema_v12_migration_cascade(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / "data", admin_password=TEST_ADMIN_PASSWORD)
    assert settings.tv_cache_dir == settings.data_dir / "tv-cache"
    settings.ensure_data_dirs()
    assert settings.tv_cache_dir.is_dir()

    # Cold-start DB must initialize directly to schema v12 with tv_message_tags + default disabled config.
    db = Database(settings.db_path)
    await db.connect()
    try:
        await run_migrations(db)
        ver_row = await db.fetchone("SELECT MAX(version) AS v FROM schema_migrations")
        assert int(ver_row["v"]) == SCHEMA_VERSION
        assert SCHEMA_VERSION == 14

        table_row = await db.fetchone(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'tv_message_tags'"
        )
        idx_row = await db.fetchone(
            "SELECT name FROM sqlite_master WHERE type = 'index' AND name = 'idx_tv_message_tags_room'"
        )
        assert table_row is not None
        assert idx_row is not None

        tv_cfg = await db.get_config(TV_CONFIG_KEY)
        assert isinstance(tv_cfg, dict)
        assert tv_cfg["enabled"] is False
        assert tv_cfg["room_id_by_world"] == DEFAULT_TV_CONFIG["room_id_by_world"]

        # Simulate v11 database upgrade -> v12 (and verify idempotency on double-run).
        async with db.write_transaction() as conn:
            await conn.execute("DROP INDEX IF EXISTS idx_tv_message_tags_room")
            await conn.execute("DROP TABLE IF EXISTS tv_message_tags")
            await conn.execute("DELETE FROM system_config WHERE key = ?", (TV_CONFIG_KEY,))
            await conn.execute("DELETE FROM schema_migrations WHERE version >= 12")

        await run_migrations(db)
        ver_after = await db.fetchone("SELECT MAX(version) AS v FROM schema_migrations")
        assert int(ver_after["v"]) == SCHEMA_VERSION
        await run_migrations(db)
        ver_again = await db.fetchone("SELECT MAX(version) AS v FROM schema_migrations")
        assert int(ver_again["v"]) == SCHEMA_VERSION

        assert (
            await db.fetchone("SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'tv_message_tags'")
            is not None
        )
        assert (
            await db.fetchone(
                "SELECT name FROM sqlite_master WHERE type = 'index' AND name = 'idx_tv_message_tags_room'"
            )
            is not None
        )
        migrated_cfg = await db.get_config(TV_CONFIG_KEY)
        assert isinstance(migrated_cfg, dict) and migrated_cfg["enabled"] is False

        # Verify ON DELETE CASCADE removes tv_message_tags when timeline_messages row is physically deleted.
        timeline = TimelineService(db=db, settings=settings)
        msg = await timeline.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="user",
            sender_id="user",
            content="这集料理看着好好吃",
            visible_char_ids=["char_a"],
        )
        msg_id = int(msg["id"])
        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO tv_message_tags (message_id, world_id, room_id, tv_title, source_kind, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (msg_id, BUILTIN_TIDE_TOWN_WORLD_ID, "home_living", "海风食谱", "bilibili", utc_now_iso()),
            )
        assert await db.fetchone("SELECT * FROM tv_message_tags WHERE message_id = ?", (msg_id,)) is not None

        async with db.write_transaction() as conn:
            await conn.execute("DELETE FROM timeline_messages WHERE id = ?", (msg_id,))
        assert await db.fetchone("SELECT * FROM tv_message_tags WHERE message_id = ?", (msg_id,)) is None
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 2. PromptComposer: TV-Off Byte-Identical + KV-Cache Static Prefix + Spoiler-Free + Non-TV Isolation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_prompt_composer_tv_disabled_byte_identical_and_enabled_kvcache_spoiler_free(
    tmp_path: Path,
) -> None:
    env = await _build_seeded_env(tmp_path)
    try:
        await _seed_character(env.db, char_id="char_a", name="林知夏", aliases=["小夏"], room_id="home_living")
        await env.timeline.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="user",
            sender_id="user",
            content="下午茶泡好啦",
            visible_char_ids=["char_a"],
        )

        baseline_composer = PromptComposer(
            db=env.db,
            settings=env.settings,
            timeline_service=env.timeline,
            tv_service=None,
        )

        # (A) TV disabled (default): PromptComposer with tv_service is byte-for-byte identical to tv_service=None.
        fixed_now = "2026-05-01T08:00:00Z"
        from datetime import datetime, timezone

        now_dt = datetime(2026, 5, 1, 8, 0, 0, tzinfo=timezone.utc)
        res_without_tv = await baseline_composer.build(
            character_id="char_a",
            channel="in_person",
            room_id="home_living",
            now_utc=now_dt,
        )
        res_tv_disabled = await env.composer.build(
            character_id="char_a",
            channel="in_person",
            room_id="home_living",
            now_utc=now_dt,
        )
        assert res_tv_disabled.system_prompt == res_without_tv.system_prompt
        assert res_tv_disabled.messages == res_without_tv.messages
        assert res_tv_disabled.manifest == res_without_tv.manifest

        baseline_static, _ = split_system_like_aether_8320(res_without_tv.system_prompt)
        assert baseline_static

        # (B) TV enabled & closed in home_living: static_prefix byte-for-byte identical, <live_state> mentions closed TV.
        await env.tv_service.update_config(
            TvConfigUpdateRequest(enabled=True, room_id_by_world={BUILTIN_TIDE_TOWN_WORLD_ID: "home_living"})
        )
        res_tv_closed = await env.composer.build(
            character_id="char_a",
            channel="in_person",
            room_id="home_living",
            now_utc=now_dt,
        )
        closed_static, closed_live_blocks = split_system_like_aether_8320(res_tv_closed.system_prompt)
        closed_live = "\n".join(closed_live_blocks)
        assert closed_static == baseline_static
        assert "电视（目前关闭）" in closed_live

        # (C) TV playing at t=30s with past cue, <=+3s cue, and future spoiler at t=180s.
        spoiler_text = "最终大反派其实是船长本人"
        past_cue = "主角打开木盒看到旧地图"
        near_cue = "角落响起轻微敲门声"
        digest = VideoDigest(
            summary="海岛寻宝短片",
            timeline=[
                TimelineCue(at_sec=25.0, text=past_cue, kind="scene"),
                TimelineCue(at_sec=32.5, text=near_cue, kind="scene"),
                TimelineCue(at_sec=180.0, text=spoiler_text, kind="scene"),
            ],
            danmaku_peaks=[
                DanmakuPeak(start_sec=24.0, end_sec=30.0, count=88, highlights=["弹幕刷满好壮观"]),
                DanmakuPeak(start_sec=205.0, end_sec=215.0, count=120, highlights=["剧透大结局反转"]),
            ],
            understanding_level="vision_and_text",
        )
        await _enable_tv_and_open_media(
            env.tv_service,
            room_id="home_living",
            title="潮汐灯塔日志",
            current_time_sec=30.0,
            digest=digest,
        )
        tv_snippet = await env.tv_service.build_room_live_state(
            world_id=BUILTIN_TIDE_TOWN_WORLD_ID,
            room_id="home_living",
            channel="in_person",
        )
        assert tv_snippet
        assert len(tv_snippet) <= LIVE_STATE_MAX_CHARS
        assert re.search(r"\b\d{1,2}:\d{2}\b", tv_snippet) is None
        assert "刚开场" in tv_snippet

        res_tv_playing = await env.composer.build(
            character_id="char_a",
            channel="in_person",
            room_id="home_living",
            now_utc=now_dt,
        )
        playing_static, playing_live_blocks = split_system_like_aether_8320(res_tv_playing.system_prompt)
        playing_live = "\n".join(playing_live_blocks)
        assert playing_static == baseline_static
        assert "潮汐灯塔日志" in playing_live
        assert past_cue in playing_live or near_cue in playing_live
        assert "第三方内容" in playing_live
        assert "00:30" not in playing_live and "05:00" not in playing_live
        assert spoiler_text not in res_tv_playing.system_prompt
        assert "剧透大结局反转" not in res_tv_playing.system_prompt

        # (D) Non-TV room (home_kitchen): zero TV injection, byte-for-byte identical to tv_service=None.
        await env.db.set_config("user_location", {"room_id": "home_kitchen", "updated_at": fixed_now})
        async with env.db.write_transaction() as conn:
            await conn.execute(
                "UPDATE character_states SET room_id = 'home_kitchen' WHERE character_id = 'char_a'"
            )
        res_kitchen_base = await baseline_composer.build(
            character_id="char_a",
            channel="in_person",
            room_id="home_kitchen",
            now_utc=now_dt,
        )
        res_kitchen_tv = await env.composer.build(
            character_id="char_a",
            channel="in_person",
            room_id="home_kitchen",
            now_utc=now_dt,
        )
        assert res_kitchen_tv.system_prompt == res_kitchen_base.system_prompt
        assert "潮汐灯塔日志" not in res_kitchen_tv.system_prompt

        # (E) Phone channel even when character is physically in home_living while TV is playing: zero TV injection.
        async with env.db.write_transaction() as conn:
            await conn.execute(
                "UPDATE character_states SET room_id = 'home_living' WHERE character_id = 'char_a'"
            )
        res_phone_base = await baseline_composer.build(
            character_id="char_a",
            channel="phone",
            room_id=None,
            now_utc=now_dt,
        )
        res_phone_tv = await env.composer.build(
            character_id="char_a",
            channel="phone",
            room_id=None,
            now_utc=now_dt,
        )
        assert res_phone_tv.system_prompt == res_phone_base.system_prompt
        assert "潮汐灯塔日志" not in res_phone_tv.system_prompt
    finally:
        await env.tv_service.aclose()
        await env.db.close()


# ---------------------------------------------------------------------------
# 3. PromptComposer: Ephemeral Images Attached In-Memory Only (Never Persisted)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_prompt_composer_ephemeral_images_not_persisted(tmp_path: Path) -> None:
    env = await _build_seeded_env(tmp_path)
    try:
        await _seed_character(env.db, char_id="char_a", name="林知夏", aliases=["小夏"], room_id="home_living")
        png_uri = _make_png_data_uri()

        # Case 1: Empty history -> appends a transient user message with image_url.
        res_empty = await env.composer.build(
            character_id="char_a",
            channel="in_person",
            room_id="home_living",
            ephemeral_images=[{"data_uri": png_uri, "caption": "客厅电视当前画面"}],
        )
        assert res_empty.messages
        assert res_empty.messages[-1]["role"] == "user"
        assert _extract_image_urls_from_messages(res_empty.messages) == [png_uri]
        assert res_empty.manifest["vision"]["ephemeral_tv_images"] == 1

        # Case 2: History ending in user message -> attaches image_url onto last user message.
        await env.timeline.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="user",
            sender_id="user",
            content="你看镜头里这碗拉面！",
            visible_char_ids=["char_a"],
        )
        before_count_row = await env.db.fetchone("SELECT COUNT(*) AS cnt FROM timeline_messages")
        before_count = int(before_count_row["cnt"])

        res_with_user = await env.composer.build(
            character_id="char_a",
            channel="in_person",
            room_id="home_living",
            ephemeral_images=[{"data_uri": png_uri, "caption": "拉面特写"}],
        )
        assert res_with_user.messages[-1]["role"] == "user"
        assert _extract_image_urls_from_messages([res_with_user.messages[-1]]) == [png_uri]
        assert res_with_user.manifest["vision"]["ephemeral_tv_images"] == 1

        # Confirm zero DB mutation and zero files written to uploads/.
        after_count_row = await env.db.fetchone("SELECT COUNT(*) AS cnt FROM timeline_messages")
        assert int(after_count_row["cnt"]) == before_count
        stored_row = await env.db.fetchone("SELECT attachments_json FROM timeline_messages ORDER BY id DESC LIMIT 1")
        assert not stored_row["attachments_json"] or stored_row["attachments_json"] in ("[]", "null")
        assert list(env.settings.uploads_dir.iterdir()) == []
    finally:
        await env.tv_service.aclose()
        await env.db.close()


# ---------------------------------------------------------------------------
# 4. LLMClient: resolve_explicit_route + route_override + WireInspector Redaction
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_llm_client_resolve_explicit_route_and_route_override_with_wire_inspector(
    tmp_path: Path,
) -> None:
    settings = Settings(data_dir=tmp_path / "data", admin_password=TEST_ADMIN_PASSWORD)
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()

    try:
        await run_migrations(db)
        secrets = SecretManager(settings.secret_path)
        wire = WireInspector(db=db, settings=settings)

        now = utc_now_iso()
        alt_secret = "sk-tv-alt-secret-999111"
        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO providers
                  (id, name, protocol, base_url, api_key_enc, is_aether_tunnel, models_json, enabled, created_at, updated_at)
                VALUES (?, ?, 'openai_chat', ?, ?, 0, '["tv-vlm-flash"]', 1, ?, ?)
                """,
                ("prov_tv_ok", "TV VLM", "http://tv-vlm.test/v1", secrets.encrypt("sk-tv-default-000"), now, now),
            )
            await conn.execute(
                """
                INSERT INTO provider_keys
                  (id, provider_id, name, api_key_enc, models_json, sort_order, enabled, created_at, updated_at)
                VALUES (?, ?, ?, ?, '["tv-vlm-flash"]', 1, 1, ?, ?)
                """,
                ("key_tv_alt", "prov_tv_ok", "备用TV键", secrets.encrypt(alt_secret), now, now),
            )
            await conn.execute(
                """
                INSERT INTO providers
                  (id, name, protocol, base_url, api_key_enc, is_aether_tunnel, models_json, enabled, created_at, updated_at)
                VALUES (?, ?, 'openai_chat', ?, ?, 0, '["disabled-m"]', 0, ?, ?)
                """,
                ("prov_tv_disabled", "Disabled", "http://disabled.test/v1", secrets.encrypt("sk-dis"), now, now),
            )
            await conn.execute(
                """
                INSERT INTO providers
                  (id, name, protocol, base_url, api_key_enc, is_aether_tunnel, models_json, enabled, created_at, updated_at)
                VALUES (?, ?, 'openai_embeddings', ?, ?, 0, '["embed-m"]', 1, ?, ?)
                """,
                ("prov_tv_embed", "Embed Only", "http://embed.test/v1", secrets.encrypt("sk-emb"), now, now),
            )
            # Explicitly clear utility_default route to prove route_override bypasses resolve_route().
            await conn.execute("DELETE FROM model_routes WHERE purpose = 'utility_default'")

        seen_requests: list[dict[str, Any]] = []

        # [STUB] External HTTP transport returning OpenAI-compatible SSE streams.
        def _handler(request: httpx.Request) -> httpx.Response:
            seen_requests.append(
                {
                    "url": str(request.url),
                    "auth": request.headers.get("authorization", ""),
                    "body": json.loads(request.content.decode("utf-8")),
                }
            )
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_sse_openai_chunks("画面是一只橘猫在海边打盹。"),
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as mock_http:
            llm_client = LLMClient(
                db=db,
                secrets=secrets,
                wire_inspector=wire,
                settings=settings,
                http_client=mock_http,
            )

            # Negative validations: disabled provider & unsupported protocol must raise explicit AppError.
            with pytest.raises(AppError) as disabled_exc:
                await llm_client.resolve_explicit_route("prov_tv_disabled", None, "disabled-m")
            assert disabled_exc.value.code == "ERR_MODEL_ROUTE_UNCONFIGURED"

            with pytest.raises(AppError) as proto_exc:
                await llm_client.resolve_explicit_route("prov_tv_embed", None, "embed-m")
            assert proto_exc.value.code == "ERR_UNSUPPORTED_PROTOCOL"

            # Positive explicit route with secondary key group.
            explicit_route = await llm_client.resolve_explicit_route(
                "prov_tv_ok",
                "key_tv_alt",
                "tv-vlm-flash",
                purpose="utility_default",
            )
            assert explicit_route.provider["id"] == "prov_tv_ok"
            assert explicit_route.provider_key_id == "key_tv_alt"
            assert explicit_route.model_id == "tv-vlm-flash"
            assert explicit_route.provider["api_key"] == alt_secret

            # (1) complete(..., route_override=...) succeeds without utility_default configured.
            cmp_res = await llm_client.complete(
                purpose="utility_default",
                system_prompt="你是画面摘要助手。",
                messages=[{"role": "user", "content": "描述这一帧"}],
                manifest={"source": "tv_digest"},
                route_override=explicit_route,
            )
            assert "橘猫" in cmp_res.content
            assert cmp_res.provider_id == "prov_tv_ok"
            assert cmp_res.model_id == "tv-vlm-flash"
            assert seen_requests[-1]["auth"] == f"Bearer {alt_secret}"
            assert seen_requests[-1]["body"]["model"] == "tv-vlm-flash"

            # (2) stream_chat(..., route_override=...) yields deltas and persists redacted WireInspector trace.
            deltas: list[str] = []
            stream_trace_id = ""
            async for chunk in llm_client.stream_chat(
                purpose="utility_default",
                system_prompt="你是画面摘要助手。",
                messages=[{"role": "user", "content": "流式描述"}],
                manifest={"source": "tv_stream"},
                route_override=explicit_route,
            ):
                if chunk.kind == "content":
                    deltas.append(str(chunk.delta or ""))
                elif chunk.kind == "done" and chunk.result is not None:
                    stream_trace_id = str(chunk.result.trace_id or "")

            assert "橘猫" in "".join(deltas)
            assert stream_trace_id
            assert len(seen_requests) == 2

            traces = await db.fetchall(
                "SELECT id, provider_id, model_id, wire_request_json FROM llm_call_traces ORDER BY created_at ASC"
            )
            assert len(traces) >= 2
            for tr in traces:
                assert tr["provider_id"] == "prov_tv_ok"
                assert tr["model_id"] == "tv-vlm-flash"
                assert alt_secret not in str(tr["wire_request_json"] or "")
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 5. AirCoordinator: trigger_context Overrides Stale User History
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_air_coordinator_trigger_context_overrides_stale_user_history(tmp_path: Path) -> None:
    env = await _build_seeded_env(tmp_path)
    try:
        await _seed_character(env.db, char_id="char_a", name="林知夏", aliases=["小夏"], room_id="home_living")
        await _seed_character(env.db, char_id="char_b", name="沈清宁", aliases=["清宁"], room_id="home_living")

        # Older user history explicitly talks to char_a ("小夏").
        await env.timeline.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="user",
            sender_id="user",
            content="小夏，你刚才把书放茶几上了吗？",
            visible_char_ids=["char_a", "char_b"],
        )

        # (A) Alias/mention inside trigger_context targets char_b rather than stale user history.
        decision_alias = await env.air.decide_speakers(
            room_key="room:home_living",
            user_message="",
            present_characters=["char_a", "char_b"],
            trigger_context="[电视伴看] 清宁快看这个镜头里的老灯塔！",
        )
        assert decision_alias.targets == ["char_b"]

        # (B) Level 4 decision judge receives 【本轮触发语境】 when no explicit name matches.
        env.decision_stub.queue.append(
            {
                "answers": {
                    "primary_speaker": {
                        "type": "choice",
                        "choice": "c1",
                        "probabilities": {"c0": 0.12, "c1": 0.88},
                        "confidence": 0.88,
                    },
                    "speak_0": {"type": "noul", "noul": 0.15},
                    "speak_1": {"type": "noul", "noul": 0.89},
                    "allow_followup": {"type": "noul", "noul": 0.12},
                },
                "usage": {"input_tokens": 36, "output_tokens": 0},
            }
        )
        now = utc_now_iso()
        async with env.db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO providers
                  (id, name, protocol, base_url, api_key_enc, is_aether_tunnel, models_json, enabled, created_at, updated_at)
                VALUES ('prov_judge', 'Judge', 'decision_systemone', 'http://judge.test/v1', ?, 0, '["jev-latest"]', 1, ?, ?)
                """,
                (env.secrets.encrypt("sk-judge"), now, now),
            )
            await conn.execute(
                """
                INSERT OR REPLACE INTO model_routes (purpose, provider_id, model_id, params_json, updated_at)
                VALUES ('air_judge_a', 'prov_judge', 'jev-latest', '{}', ?)
                """,
                (now,),
            )

        decision_judge = await env.air.decide_speakers(
            room_key="room:home_living",
            user_message="",
            present_characters=["char_a", "char_b"],
            trigger_context="[电视伴看] 正在一起看《海岛手记》（正在看），镜头切换到潮汐退去后的礁石栈道。",
        )
        assert decision_judge.targets == ["char_b"]
        assert env.decision_stub.calls
        assert env.decision_stub.calls[-1]["url"].endswith("/systemone")
        judge_state = str(env.decision_stub.calls[-1]["body"]["state"])
        assert "【本轮触发语境】" in judge_state
        assert "海岛手记" in judge_state

        # (C) Backward compatibility when trigger_context is omitted.
        decision_legacy = await env.air.decide_speakers(
            room_key="room:home_living",
            user_message="@小夏 你觉得呢？",
            present_characters=["char_a", "char_b"],
        )
        assert decision_legacy.targets == ["char_a"]
    finally:
        await env.decision_http.aclose()
        await env.tv_service.aclose()
        await env.db.close()


# ---------------------------------------------------------------------------
# 6. TurnOrchestrator: Normal In-Person Turn TV Tags & First-Speaker-Only Ephemeral Frame
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_turn_orchestrator_normal_in_person_tv_tags_and_first_speaker_only_frame(
    tmp_path: Path,
) -> None:
    env = await _build_seeded_env(tmp_path)
    try:
        await _seed_character(env.db, char_id="char_a", name="林知夏", aliases=["小夏"], room_id="home_living")
        await _seed_character(env.db, char_id="char_b", name="沈清宁", aliases=["清宁"], room_id="home_living")

        await _enable_tv_and_open_media(
            env.tv_service,
            room_id="home_living",
            title="海风食谱 · 第1集",
            source_kind="bilibili",
            current_time_sec=42.0,
            attach_live_frame_to_chat=True,
        )
        png_uri = _make_png_data_uri()
        await env.tv_service.ingest_live_frame(
            TvLiveFrameRequest(
                room_id="home_living",
                world_id=BUILTIN_TIDE_TOWN_WORLD_ID,
                image_data_uri=png_uri,
                current_time_sec=42.0,
                source_mode="local",
                subtitle_excerpt="锅里的海鲜汤开始冒泡",
            )
        )

        env.llm.stream_queue.extend(
            [
                {"content": "哇，这锅汤看着真香。"},
                {"content": "确实，我也想周末试着煮一锅。"},
            ]
        )

        # Group wake phrase ("大家") triggers both awake residents in home_living.
        _run, queue = await env.orchestrator.start_send_turn(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            visible_char_ids=["char_a", "char_b"],
            content="大家快看电视里这锅海鲜汤！",
        )
        await _drain_run_queue(queue)

        assert len(env.llm.stream_calls) == 2

        # Speaker 0 MUST receive ephemeral_images; speaker 1 MUST NOT pay visual tokens again.
        first_imgs = _extract_image_urls_from_messages(env.llm.stream_calls[0]["messages"])
        second_imgs = _extract_image_urls_from_messages(env.llm.stream_calls[1]["messages"])
        assert len(first_imgs) == 1
        assert first_imgs[0].startswith("data:image/")
        assert env.llm.stream_calls[0]["manifest"]["vision"].get("ephemeral_tv_images") == 1
        assert second_imgs == []
        assert "ephemeral_tv_images" not in env.llm.stream_calls[1]["manifest"]["vision"]

        # Both user message and all character replies must be tagged in tv_message_tags.
        msgs = await env.db.fetchall(
            "SELECT id, sender_type, sender_id FROM timeline_messages WHERE room_key = 'room:home_living' ORDER BY id ASC"
        )
        assert len(msgs) == 3  # 1 user + 2 characters
        tag_rows = await env.db.fetchall("SELECT * FROM tv_message_tags ORDER BY message_id ASC")
        tagged_ids = {int(r["message_id"]) for r in tag_rows}
        expected_ids = {int(m["id"]) for m in msgs}
        assert tagged_ids == expected_ids
        for row in tag_rows:
            assert row["world_id"] == BUILTIN_TIDE_TOWN_WORLD_ID
            assert row["room_id"] == "home_living"
            assert row["tv_title"] == "海风食谱 · 第1集"
            assert row["source_kind"] == "bilibili"
    finally:
        await env.tv_service.aclose()
        await env.db.close()


# ---------------------------------------------------------------------------
# 7. TurnOrchestrator: run_tv_companion_turn (Awake, Sleep Isolation, Single Frame, Busy Skip, Lock-Free Cancel)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_turn_orchestrator_run_tv_companion_turn_awake_sleep_single_frame_busy_and_cancel(
    tmp_path: Path,
) -> None:
    env = await _build_seeded_env(tmp_path)
    try:
        # Explicitly enable real-schedule sleep gate so asleep-resident TV isolation is active.
        await env.db.set_config("sleep_gate_enabled", True)
        await _seed_character(env.db, char_id="char_a", name="林知夏", aliases=["小夏"], room_id="home_living", sleep_state="awake")
        await _seed_character(env.db, char_id="char_b", name="沈清宁", aliases=["清宁"], room_id="home_living", sleep_state="awake")
        await _seed_character(env.db, char_id="char_c", name="周安禾", aliases=["安禾"], room_id="home_living", sleep_state="asleep")

        await _enable_tv_and_open_media(
            env.tv_service,
            room_id="home_living",
            title="深夜剧场 · 雾港列车",
            source_kind="direct_url",
            current_time_sec=65.0,
            auto_comment_enabled=True,
        )
        png_uri = _make_png_data_uri()

        # (A) Awake speakers reply, sleeping char_c stays strictly asleep even if trigger contains wake words,
        #     WS events emit completely, tags persist, and ONLY speaker 0 gets ephemeral_images.
        env.llm.stream_queue.extend(
            [
                {"content": "天呐，列车怎么突然停在桥上了！"},
                {"content": "气氛拉满了，快看车厢后面。"},
            ]
        )
        env.ws_hub.events.clear()
        res_awake = await env.orchestrator.run_tv_companion_turn(
            world_id=BUILTIN_TIDE_TOWN_WORLD_ID,
            room_id="home_living",
            trigger_context="[电视伴看] 大家快看！救命！快醒醒！雾港列车突然急刹！",
            is_auto=False,
            max_speakers=2,
            tv_tag={
                "world_id": BUILTIN_TIDE_TOWN_WORLD_ID,
                "room_id": "home_living",
                "tv_title": "深夜剧场 · 雾港列车",
                "source_kind": "direct_url",
            },
            ephemeral_images=[{"data_uri": png_uri, "caption": "雾港列车急刹画面"}],
        )
        assert res_awake["status"] == "triggered"
        assert set(res_awake["speakers"]) == {"char_a", "char_b"}
        assert "char_c" not in res_awake["speakers"]
        assert len(res_awake["message_ids"]) == 2

        # Verify char_c remained sleeping in DB.
        sleep_row = await env.db.fetchone(
            "SELECT sleep_state FROM character_states WHERE character_id = 'char_c'"
        )
        assert sleep_row["sleep_state"] == "asleep"

        # Verify WS hub emitted all required standard streaming events.
        ws_types = set(env.ws_hub.event_types())
        for required_evt in ("chat.character_start", "chat.delta", "chat.character_done", "message.new", "chat.done"):
            assert required_evt in ws_types, f"Missing WS event {required_evt}; got {ws_types}"

        # Verify single-frame cap across max_speakers=2.
        assert len(env.llm.stream_calls) == 2
        assert _extract_image_urls_from_messages(env.llm.stream_calls[0]["messages"]) == [png_uri]
        assert _extract_image_urls_from_messages(env.llm.stream_calls[1]["messages"]) == []

        # Verify tv_message_tags persisted for companion messages.
        for mid in res_awake["message_ids"]:
            tag = await env.db.fetchone("SELECT * FROM tv_message_tags WHERE message_id = ?", (mid,))
            assert tag is not None
            assert tag["tv_title"] == "深夜剧场 · 雾港列车"

        # (B) Inactive world must be skipped cleanly.
        res_wrong_world = await env.orchestrator.run_tv_companion_turn(
            world_id="other_inactive_world",
            room_id="home_living",
            trigger_context="[电视伴看] 测试",
        )
        assert res_wrong_world == {"status": "skipped", "reason": "inactive_world", "speakers": []}

        # (C) Auto companion turn immediately skips without blocking when room_lock is busy.
        room_lock = env.orchestrator._get_room_lock("room:home_living")
        async with room_lock:
            t0 = time.monotonic()
            res_busy = await env.orchestrator.run_tv_companion_turn(
                world_id=BUILTIN_TIDE_TOWN_WORLD_ID,
                room_id="home_living",
                trigger_context="[电视伴看] 自动伴看",
                is_auto=True,
                max_speakers=1,
            )
            elapsed = time.monotonic() - t0
        assert res_busy == {"status": "skipped", "reason": "room_busy", "speakers": []}
        assert elapsed < 0.5

        # (D) Lock-free instant cancellation: in-flight auto companion turn via TvService.sync_playback
        #     is immediately cancelled when start_send_turn enters (calling notify_user_activity before room_lock).
        auto_started = asyncio.Event()
        env.llm.stream_calls.clear()
        env.llm.stream_queue.extend(
            [
                {"content": "这条自动伴看应该被立刻中止", "started_event": auto_started, "wait_for_cancel": True},
                {"content": "好呀，那我们先把电视声音调小喝口热茶。"},
            ]
        )
        env.tv_service._auto_comment_debounce_s = 0.0
        key = make_tv_room_key(BUILTIN_TIDE_TOWN_WORLD_ID, "home_living")
        env.tv_service._sessions[key].last_auto_comment_mono = 0.0
        env.tv_service._sessions[key].last_react_mono = 0.0
        env.tv_service._sessions[key].last_user_activity_mono = 0.0

        await env.tv_service.sync_state(
            TvSyncRequest(
                room_id="home_living",
                world_id=BUILTIN_TIDE_TOWN_WORLD_ID,
                current_time_sec=70.0,
                is_playing=True,
                auto_comment_override=True,
                subtitle_excerpt="列车在雾港铁桥中央骤然刹停",
            )
        )
        # Wait until the auto companion turn has actually acquired room_lock and entered LLM streaming.
        await asyncio.wait_for(auto_started.wait(), timeout=3.0)
        auto_cancel_ev = env.tv_service._sessions[key].auto_comment_cancel_event
        assert auto_cancel_ev is not None
        assert not auto_cancel_ev.is_set()

        # Now user sends a real message: start_send_turn must cancel auto turn BEFORE waiting on room_lock!
        t_start = time.monotonic()
        _user_run, user_queue = await env.orchestrator.start_send_turn(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            visible_char_ids=["char_a", "char_b"],
            content="@小夏 先别看啦，过来喝点热茶",
        )
        user_events = await _drain_run_queue(user_queue, timeout_s=5.0)
        elapsed_cancel = time.monotonic() - t_start

        assert auto_cancel_ev.is_set()
        assert elapsed_cancel < 1.5
        done_evts = [e for e in user_events if e.get("type") == "character_done"]
        assert len(done_evts) == 1
        assert "热茶" in str(done_evts[0].get("content") or "")

        # Ensure the cancelled auto companion message was NOT persisted as a completed message.
        aborted_rows = await env.db.fetchall(
            "SELECT content FROM timeline_messages WHERE content LIKE '%这条自动伴看应该被立刻中止%'"
        )
        assert aborted_rows == []

        # (E) All residents sleeping -> skipped with reason='no_awake_residents' and zero new LLM calls.
        async with env.db.write_transaction() as conn:
            await conn.execute("UPDATE character_states SET sleep_state = 'asleep'")
        calls_before = len(env.llm.stream_calls)
        res_all_asleep = await env.orchestrator.run_tv_companion_turn(
            world_id=BUILTIN_TIDE_TOWN_WORLD_ID,
            room_id="home_living",
            trigger_context="[电视伴看] 救命！快醒醒！",
            is_auto=False,
            max_speakers=2,
        )
        assert res_all_asleep == {"status": "skipped", "reason": "no_awake_residents", "speakers": []}
        assert len(env.llm.stream_calls) == calls_before
    finally:
        await env.tv_service.aclose()
        await env.db.close()


# ---------------------------------------------------------------------------
# 8. MemorySummarizer: LEFT JOIN tv_message_tags + Third-Party Prompt & Post-LLM Guard
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_memory_summarizer_tv_tags_prompt_and_third_party_guard(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    env = await _build_seeded_env(tmp_path)
    try:
        await _seed_character(env.db, char_id="char_a", name="林知夏", aliases=["小夏"], room_id="home_living")

        m1 = await env.timeline.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="user",
            sender_id="user",
            content="主角在雪山风暴里丢了指南针那段太揪心了",
            visible_char_ids=["char_a"],
        )
        m2 = await env.timeline.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="character",
            sender_id="char_a",
            content="是啊，雪山风暴迷路那一幕看得我也好紧张",
            visible_char_ids=["char_a"],
        )
        # Third message is NOT TV-tagged (real personal fact about user).
        await env.timeline.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="user",
            sender_id="user",
            content="对了，我明天早上八点要去牙科医院复诊",
            visible_char_ids=["char_a"],
        )

        now = utc_now_iso()
        async with env.db.write_transaction() as conn:
            for mid in (int(m1["id"]), int(m2["id"])):
                await conn.execute(
                    """
                    INSERT INTO tv_message_tags (message_id, world_id, room_id, tv_title, source_kind, created_at)
                    VALUES (?, ?, 'home_living', '星海漂流记', 'bilibili', ?)
                    """,
                    (mid, BUILTIN_TIDE_TOWN_WORLD_ID, now),
                )

        # [STUB] LLM returns an unattributed TV plot fact (mistakenly marked durable/imprint),
        # an already-attributed TV fact, a real personal fact, and an unattributed self_experience.
        stub_json = json.dumps(
            {
                "summary": "聊了雪山风暴迷路的片段和明天的复诊安排。",
                "key_facts": [
                    {
                        "content": "阿潮在雪山风暴里丢了指南针，差点迷路",
                        "subject": "阿潮",
                        "tier": "pinned",
                        "imprint_level": "imprint",
                        "durability": "durable",
                        "importance": 0.95,
                        "polarity": "affirm",
                        "evidence_excerpt": "主角在雪山风暴里丢了指南针那段太揪心了",
                    },
                    {
                        "content": "和阿潮一起看视频《星海漂流记》时聊到雪山风暴剧情",
                        "subject": "阿潮",
                        "tier": "atom",
                        "imprint_level": "normal",
                        "durability": "short",
                        "importance": 0.4,
                        "polarity": "affirm",
                    },
                    {
                        "content": "阿潮明天早上八点要去牙科医院复诊",
                        "subject": "阿潮",
                        "tier": "atom",
                        "imprint_level": "important",
                        "durability": "normal",
                        "importance": 0.8,
                        "polarity": "affirm",
                    },
                ],
                "self_experience": "在雪山风暴里丢了指南针那一幕让我手心直冒汗",
                "relations": [],
            },
            ensure_ascii=False,
        )
        env.llm.complete_queue.append(stub_json)

        summarizer = MemorySummarizer(
            db=env.db,
            settings=env.settings,
            llm_client=env.llm,
            ws_hub=env.ws_hub,
        )

        with caplog.at_level(logging.WARNING, logger="app.memory.summarizer"):
            result = await summarizer.summarize_character_batch("char_a", force=True)

        assert result["created_count"] >= 3
        assert result["created_ids"]
        assert env.llm.complete_calls
        sent_sys = env.llm.complete_calls[-1]["system_prompt"]
        sent_user = env.llm.complete_calls[-1]["messages"][0]["content"]

        # 1. Verify system prompt contains explicit third-party TV boundary iron rule.
        assert "第三方视频" in sent_sys
        assert "[一起看电视 · 第三方视频《" in sent_sys
        # 2. Verify transcript marks TV-tagged lines and leaves non-TV line unmarked.
        assert "[一起看电视 · 第三方视频《星海漂流记》] 主角在雪山风暴里丢了指南针那段太揪心了" in sent_user
        assert "[一起看电视 · 第三方视频《星海漂流记》] 是啊，雪山风暴迷路那一幕看得我也好紧张" in sent_user
        assert "[一起看电视 · 第三方视频《星海漂流记》] 对了，我明天早上八点要去牙科医院复诊" not in sent_user
        assert "对了，我明天早上八点要去牙科医院复诊" in sent_user

        # 3. Verify warning logged (never silently dropped).
        assert any("TV memory boundary guard" in rec.getMessage() for rec in caplog.records)

        # 4. Inspect persisted memory rows in SQLite.
        mem_rows = await env.db.fetchall(
            "SELECT tier, content, durability, imprint_level FROM memories WHERE character_id = 'char_a' ORDER BY id ASC"
        )
        assert mem_rows

        guarded_plot_rows = [r for r in mem_rows if "雪山风暴里丢了指南针，差点迷路" in str(r["content"])]
        assert len(guarded_plot_rows) == 1
        assert "第三方视频" in guarded_plot_rows[0]["content"] or "一起看电视" in guarded_plot_rows[0]["content"]
        assert guarded_plot_rows[0]["durability"] == "short"
        assert guarded_plot_rows[0]["tier"] == "atom"
        assert guarded_plot_rows[0]["imprint_level"] == "normal"

        self_exp_rows = [r for r in mem_rows if r["tier"] == "self_experience"]
        assert len(self_exp_rows) == 1
        assert "第三方视频" in self_exp_rows[0]["content"] or "一起看电视" in self_exp_rows[0]["content"]
        assert self_exp_rows[0]["durability"] == "short"

        dentist_rows = [r for r in mem_rows if "牙科医院复诊" in str(r["content"])]
        assert len(dentist_rows) == 1
        assert "第三方视频" not in dentist_rows[0]["content"]

        # Direct unit assertion on _guard_tv_memory_facts when batch has no TV tags -> no-op.
        plain_payload = {
            "summary": "普通聊天",
            "key_facts": [{"content": "阿潮喜欢蓝山咖啡", "durability": "durable"}],
            "self_experience": "今天散步很开心",
        }
        untouched = _guard_tv_memory_facts(plain_payload, [{"content": "喝了杯咖啡"}])
        assert untouched == plain_payload
    finally:
        await env.tv_service.aclose()
        await env.db.close()


# ---------------------------------------------------------------------------
# 9. MapService & WorldService Cleanup Hooks (delete_room / disable room / activate_world)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_map_service_and_world_service_tv_cleanup_hooks(tmp_path: Path) -> None:
    env = await _build_seeded_env(tmp_path)
    try:
        map_service = MapService(
            db=env.db,
            settings=env.settings,
            ws_hub=env.ws_hub,
            tv_service=env.tv_service,
        )
        world_service = WorldService(
            db=env.db,
            settings=env.settings,
            map_service=map_service,
            ws_hub=env.ws_hub,
            tv_service=env.tv_service,
        )

        # Create two extra rooms under 'home' so we can test both disable and delete.
        await map_service.create_room(place_id="home", room_id="home_media_den", name="影音室", room_role="living")
        await map_service.create_room(place_id="home", room_id="home_temp_tv", name="临时观影间", room_role="general")

        k_living = make_tv_room_key(BUILTIN_TIDE_TOWN_WORLD_ID, "home_living")
        k_den = make_tv_room_key(BUILTIN_TIDE_TOWN_WORLD_ID, "home_media_den")
        k_temp = make_tv_room_key(BUILTIN_TIDE_TOWN_WORLD_ID, "home_temp_tv")

        # (A) Disabling home_media_den clears its TV session and broadcasts closed state.
        await env.tv_service.update_config(
            TvConfigUpdateRequest(enabled=True, room_id_by_world={BUILTIN_TIDE_TOWN_WORLD_ID: "home_media_den"})
        )
        await env.tv_service.open_tv(room_id="home_media_den", world_id=BUILTIN_TIDE_TOWN_WORLD_ID)
        assert k_den in env.tv_service._sessions
        env.ws_hub.events.clear()
        await map_service.update_room("home_media_den", enabled=False)
        assert k_den not in env.tv_service._sessions
        assert any(
            etype == TV_STATE_UPDATED_EVENT
            and payload.get("room_id") == "home_media_den"
            and payload.get("is_open") is False
            for etype, payload in env.ws_hub.events
        )

        # (B) Deleting home_temp_tv clears its TV session and broadcasts closed state.
        await env.tv_service.update_config(
            TvConfigUpdateRequest(enabled=True, room_id_by_world={BUILTIN_TIDE_TOWN_WORLD_ID: "home_temp_tv"})
        )
        await env.tv_service.open_tv(room_id="home_temp_tv", world_id=BUILTIN_TIDE_TOWN_WORLD_ID)
        assert k_temp in env.tv_service._sessions
        env.ws_hub.events.clear()
        await map_service.delete_room("home_temp_tv")
        assert k_temp not in env.tv_service._sessions
        assert any(
            etype == TV_STATE_UPDATED_EVENT
            and payload.get("room_id") == "home_temp_tv"
            and payload.get("is_open") is False
            for etype, payload in env.ws_hub.events
        )

        # (C) Switching active world clears TV sessions belonging to the old world.
        await env.tv_service.update_config(
            TvConfigUpdateRequest(enabled=True, room_id_by_world={BUILTIN_TIDE_TOWN_WORLD_ID: "home_living"})
        )
        await env.tv_service.open_tv(room_id="home_living", world_id=BUILTIN_TIDE_TOWN_WORLD_ID)
        assert k_living in env.tv_service._sessions
        await world_service.create_world(
            {
                "id": "star_harbor",
                "name": "星港小城",
                "badge_char": "星",
                "subtitle": "海面浮岛上的安静港口",
            }
        )
        env.ws_hub.events.clear()
        await world_service.activate_world("star_harbor")
        assert k_living not in env.tv_service._sessions
        assert any(
            etype == TV_STATE_UPDATED_EVENT
            and payload.get("world_id") == BUILTIN_TIDE_TOWN_WORLD_ID
            and payload.get("room_id") == "home_living"
            and payload.get("is_open") is False
            for etype, payload in env.ws_hub.events
        )
    finally:
        await env.tv_service.aclose()
        await env.db.close()


# ---------------------------------------------------------------------------
# 10. Full create_app() FastAPI Lifespan Wiring & Graceful aclose()
# ---------------------------------------------------------------------------


def test_create_app_lifespan_wires_tv_service_and_router(tmp_path: Path) -> None:
    settings = Settings(
        data_dir=tmp_path / "data",
        admin_password=TEST_ADMIN_PASSWORD,
        frontend_dist_dir=tmp_path / "missing_dist",
    )
    app = create_app(settings)
    aclose_called = False

    with TestClient(app) as client:
        # Unauthenticated request to /api/tv/config must return 401.
        assert client.get("/api/tv/config").status_code == 401

        login = client.post(
            "/api/auth/login",
            json={"password": TEST_ADMIN_PASSWORD, "device_name": "tv-int-test"},
        )
        assert login.status_code == 200

        cfg_resp = client.get("/api/tv/config")
        assert cfg_resp.status_code == 200
        cfg_data = cfg_resp.json()
        assert cfg_data["config"]["enabled"] is False
        assert cfg_data["active_world_id"] == BUILTIN_TIDE_TOWN_WORLD_ID
        assert cfg_data["active_room_id"] == "home_living"
        assert cfg_data["active_room_valid"] is True

        # Verify all container wiring pointers are live and consistent.
        container = app.state.container
        tv_svc = container.tv_service
        assert tv_svc is not None
        assert app.state.tv_service is tv_svc
        assert container.prompt_composer.tv_service is tv_svc
        assert container.turn_orchestrator.tv_service is tv_svc
        assert container.map_service.tv_service is tv_svc
        assert container.world_service.tv_service is tv_svc
        assert tv_svc.turn_orchestrator is container.turn_orchestrator
        assert container.decision_client is not None
        assert app.state.decision_client is container.decision_client
        assert container.air_coordinator.decision_client is container.decision_client

        # Wrap aclose to prove lifespan teardown awaits tv_service.aclose().
        orig_aclose = tv_svc.aclose

        async def _spy_aclose() -> None:
            nonlocal aclose_called
            aclose_called = True
            await orig_aclose()

        tv_svc.aclose = _spy_aclose  # type: ignore[method-assign]

    assert aclose_called is True


# ---------------------------------------------------------------------------
# 11. End-to-End Companion Anti-Repeat, Live Frame Priority, Natural Prompts,
#     Multi-Character Rotation (Judge + Fallback), & KV-Cache Invariant
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_tv_companion_e2e_anti_repeat_rotation_prompt_and_kvcache(
    tmp_path: Path,
) -> None:
    env = await _build_seeded_env(tmp_path)
    try:
        await _seed_character(env.db, char_id="char_a", name="林知夏", aliases=["小夏"], room_id="home_living")
        await _seed_character(env.db, char_id="char_b", name="沈清宁", aliases=["清宁"], room_id="home_living")

        # Configure air_judge_a decision route so Level 4 judge runs with real AirCoordinator funnel
        now = utc_now_iso()
        async with env.db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO providers
                  (id, name, protocol, base_url, api_key_enc, is_aether_tunnel, models_json, enabled, created_at, updated_at)
                VALUES ('prov_judge', 'Judge', 'decision_systemone', 'http://judge.test/v1', ?, 0, '["jev-latest"]', 1, ?, ?)
                """,
                (env.secrets.encrypt("sk-judge"), now, now),
            )
            await conn.execute(
                """
                INSERT OR REPLACE INTO model_routes (purpose, provider_id, model_id, params_json, updated_at)
                VALUES ('air_judge_a', 'prov_judge', 'jev-latest', '{}', ?)
                """,
                (now,),
            )

        # Capture baseline KV-Cache static_prefix for char_a before opening TV
        from datetime import datetime, timezone

        now_dt = datetime(2026, 5, 1, 10, 0, 0, tzinfo=timezone.utc)
        baseline_a = await env.composer.build(
            character_id="char_a",
            channel="in_person",
            room_id="home_living",
            now_utc=now_dt,
        )
        baseline_static_a, _ = split_system_like_aether_8320(baseline_a.system_prompt)
        assert baseline_static_a

        # Open TV with ONLY an opening 0-30s danmaku peak + a future spoiler
        opening_digest = VideoDigest(
            summary="绝不可泄露的全片剧透FUTURE_E2E_SUMMARY",
            timeline=[
                TimelineCue(at_sec=120.0, text="FUTURE_E2E_SCENE_大反转", kind="scene"),
            ],
            danmaku_peaks=[
                DanmakuPeak(start_sec=0.0, end_sec=30.0, count=75, highlights=["前排打卡", "开场好燃"]),
                DanmakuPeak(start_sec=150.0, end_sec=170.0, count=90, highlights=["FUTURE_E2E_DM"]),
            ],
            understanding_level="text_only",
        )
        await _enable_tv_and_open_media(
            env.tv_service,
            room_id="home_living",
            title="海边音乐季现场",
            current_time_sec=1.0,
            auto_comment_enabled=True,
            digest=opening_digest,
        )
        key = make_tv_room_key(BUILTIN_TIDE_TOWN_WORLD_ID, "home_living")
        rt = env.tv_service._sessions[key]
        rt.duration_sec = 200.0
        await env.tv_service.update_config(TvConfigUpdateRequest(auto_comment_max_speakers=1))

        # Round 1 (t=1s): Auto-comment triggers on opening danmaku; decision judge selects char_a (c0).
        env.decision_stub.queue.append(
            {
                "answers": {
                    "primary_speaker": {
                        "type": "choice",
                        "choice": "c0",
                        "probabilities": {"c0": 0.91, "c1": 0.09},
                        "confidence": 0.91,
                    },
                    "speak_0": {"type": "noul", "noul": 0.90},
                    "speak_1": {"type": "noul", "noul": 0.12},
                    "allow_followup": {"type": "noul", "noul": 0.10},
                },
                "usage": {"input_tokens": 42, "output_tokens": 0},
            }
        )
        env.llm.stream_queue.append({"content": "一开场大家热情就这么高，挺热闹的。"})
        res1 = await env.tv_service.trigger_react(
            TvReactRequest(room_id="home_living", current_time_sec=1.0),
            is_auto=True,
        )
        assert res1["status"] == "triggered"
        assert res1["speakers"] == ["char_a"]
        assert len(env.llm.stream_calls) == 1

        # Verify KV-Cache static_prefix byte-identical, no MM:SS, no spoilers, and updated companion cue text
        call1 = env.llm.stream_calls[0]
        static1, live_blocks1 = split_system_like_aether_8320(call1["system_prompt"])
        assert static1 == baseline_static_a
        live_text1 = "\n".join(live_blocks1)
        assert "00:01" not in live_text1 and "03:20" not in live_text1
        assert "FUTURE_E2E_SUMMARY" not in call1["system_prompt"]
        assert "FUTURE_E2E_SCENE" not in call1["system_prompt"]
        assert "FUTURE_E2E_DM" not in call1["system_prompt"]
        last_user_msg1 = call1["messages"][-1]
        assert last_user_msg1["role"] == "user"
        assert "像坐在沙发上一起看视频那样" in str(last_user_msg1["content"])
        assert "不要报播放时间或进度条秒数" in str(last_user_msg1["content"])
        assert "不要重复刚才已经聊过的弹幕或旧内容" in str(last_user_msg1["content"])

        # Round 2 (t=15s & t=54s): No new frame/subtitles -> strictly skipped with zero LLM calls!
        calls_before_skip = len(env.llm.stream_calls)
        for stale_t in (15.0, 54.0):
            rt.last_auto_comment_mono = 0.0
            rt.last_react_mono = 0.0
            res_skip = await env.tv_service.trigger_react(
                TvReactRequest(room_id="home_living", current_time_sec=stale_t),
                is_auto=True,
            )
            assert res_skip["status"] == "skipped"
            assert res_skip["reason"] == "no_new_tv_content"
        assert len(env.llm.stream_calls) == calls_before_skip

        # Round 3 (t=45s): Fresh live frame ingested -> judge MUST NOT be hijacked by Level 3 on "林知夏";
        # judge receives the rotation hint and selects char_b!
        rt.auto_comment_override = False
        env.llm.complete_queue.append("吉他手突然跳上音响，台下观众挥舞荧光棒欢呼")  # VLM live frame digest
        await env.tv_service.ingest_live_frame(
            TvLiveFrameRequest(
                room_id="home_living",
                world_id=BUILTIN_TIDE_TOWN_WORLD_ID,
                image_data_uri=_make_png_data_uri(),
                current_time_sec=45.0,
                source_mode="local",
            )
        )
        rt.auto_comment_override = None
        rt.last_auto_comment_mono = 0.0
        rt.last_react_mono = 0.0

        env.decision_stub.queue.append(
            {
                "answers": {
                    "primary_speaker": {
                        "type": "choice",
                        "choice": "c1",
                        "probabilities": {"c0": 0.10, "c1": 0.90},
                        "confidence": 0.90,
                    },
                    "speak_0": {"type": "noul", "noul": 0.14},
                    "speak_1": {"type": "noul", "noul": 0.92},
                    "allow_followup": {"type": "noul", "noul": 0.12},
                },
                "usage": {"input_tokens": 48, "output_tokens": 0},
            }
        )
        env.llm.stream_queue.append({"content": "哇，跳上音响那一下真燃，差点以为要摔了。"})
        decision_before = len(env.decision_stub.calls)
        res3 = await env.tv_service.trigger_react(
            TvReactRequest(room_id="home_living", current_time_sec=45.0),
            is_auto=True,
        )
        assert res3["status"] == "triggered"
        assert res3["speakers"] == ["char_b"]
        # Confirm Level 4 decision judge actually ran (was NOT short-circuited by Level 3 on "林知夏") and saw rotation hint!
        decision_calls = env.decision_stub.calls[decision_before:]
        assert decision_calls
        judge_state = str(decision_calls[0]["body"]["state"])
        assert "上一轮电视搭话的是 林知夏" in judge_state
        assert "当前画面：吉他手突然跳上音响" in judge_state
        assert "00:45" not in judge_state

        # Round 4: When decision judge is unavailable (fallback_recent), auto companion still rotates away from char_b -> char_a!
        env.air.decision_client = None
        env.air.llm_client = None
        rt.digest.recent_live_notes.append(
            TimelineCue(at_sec=68.0, text="舞台飘起金色纸屑，观众跟着副歌大合唱", kind="live")
        )
        rt.last_auto_comment_mono = 0.0
        rt.last_react_mono = 0.0
        env.llm.stream_queue.append({"content": "金色纸屑落下来的时候整个画面像电影一样。"})
        res4 = await env.tv_service.trigger_react(
            TvReactRequest(room_id="home_living", current_time_sec=68.0),
            is_auto=True,
        )
        assert res4["status"] == "triggered"
        assert res4["speakers"] == ["char_a"]

        # Round 5: Manual "看这幕" with user note uses updated natural user-note companion cue
        env.llm.stream_queue.append({"content": "嗯，那把吉他音色确实很亮！"})
        res5 = await env.tv_service.trigger_react(
            TvReactRequest(room_id="home_living", current_time_sec=72.0, note="这把电吉他音色好绝"),
            is_auto=False,
        )
        assert res5["status"] == "triggered"
        manual_last_user = env.llm.stream_calls[-1]["messages"][-1]
        assert manual_last_user["role"] == "user"
        assert (
            str(manual_last_user["content"])
            == "[电视伴看] 对方指着屏幕顺口说：这把电吉他音色好绝（请结合眼前电视画面自然接话，不要报播放时间或进度条秒数）"
        )
    finally:
        await env.decision_http.aclose()
        await env.tv_service.aclose()
        await env.db.close()
