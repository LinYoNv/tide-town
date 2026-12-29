"""Unit & integration tests for Wave B context budget, vision preprocessing/decay, and bridge summary wiring.

Covers:
1. 30-frame GIF & 4K static PNG preprocessing via `PromptComposer.build()` (JPEG <= 512 KiB,
   storyboard text cue, vision telemetry stats, zero disk mutation, tiny PNG compatibility).
2. `vision_recent_turns` "old image immortal across 48 turns" regression fix (strict same-room
   recent user turn window + `[动图]`/`[图片]` placeholders + preserved cross-room isolation).
3. Per-request raw image count cap (`max_raw_images = max(keep_count, 4)`), newest-first.
4. Corrupt/unparseable image fail-safe degradation (no 500 error, `vision_preprocess_failed`),
   while missing file on disk still fails loudly with `ERR_IMAGE_READ_FAILED`.
5. `WindowBridgeSummaryService` injection into `dynamic_tail` with byte-identical `static_prefix`
   under `split_system_like_aether_8320`, plus disabled/cross-world/overlap rejection and
   `TurnOrchestrator._atomic_recall_messages_for_regenerate` atomic invalidation.
6. `context_max_input_tokens` hard budget enforcement: Stage 1 degrades oldest history images
   (protecting latest user turn image), Stage 2 trims oldest history on `role == 'user'`
   boundaries while keeping >= 2 messages and latest user message, Stage 3 last-resort fallback,
   `0` disables trimming, and ephemeral TV frame vision token accounting.
7. `runtime.py` & `main.py` wiring (`AppContainer.window_bridge_summary_service`,
   `PromptComposer`, `TimelineService` step/recall callbacks, and lifespan shutdown).
"""

from __future__ import annotations

import ast
import asyncio
import base64
import dataclasses
import hashlib
import io
import json
import logging
import os
import struct
import zlib
from pathlib import Path
from typing import Any

import pytest
from PIL import Image, ImageDraw

from app.chat.post_turn_decision import evaluate_post_turn_decisions
from app.chat.timeline_service import TimelineService, validate_and_save_upload
from app.chat.turn_orchestrator import TurnOrchestrator
from app.chat.vision_preprocess import (
    DEFAULT_VISION_MAX_BYTES,
    clear_vision_preprocess_cache,
)
from app.chat.window_summary import (
    WindowBridgeSummary,
    WindowBridgeSummaryService,
    bridge_summary_config_key,
    read_bridge_invalidation_gen,
)
from app.config import AppError, Settings
from app.db.database import Database, utc_now_iso
from app.db.migrations import run_migrations
from app.llm.client import (
    _normalize_gemini_contents,
    _normalize_openai_chat_messages,
    _normalize_openai_responses_input,
)
from app.prompt.composer import (
    PromptComposer,
    _should_keep_tiny_original_png,
    enforce_final_context_budget,
)
from app.prompt.templates import (
    AETHER_LIVE_BLOCK_RE,
    estimate_tokens,
    split_system_like_aether_8320,
)
from app.runtime import AppContainer

try:
    import fastapi as _fastapi  # noqa: F401

    _HAS_FASTAPI = True
except ImportError:
    _HAS_FASTAPI = False


@pytest.fixture(autouse=True)
def _reset_vision_cache() -> Any:
    clear_vision_preprocess_cache()
    yield
    clear_vision_preprocess_cache()


def _make_minimal_png(rgb: tuple[int, int, int] = (255, 0, 0)) -> bytes:
    """Create a valid minimal 1x1 RGB PNG matching existing regression fixtures."""
    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    raw_scanline = bytes([0, rgb[0], rgb[1], rgb[2]])
    idat = zlib.compress(raw_scanline)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def _make_static_png(size: tuple[int, int] = (320, 240), *, noisy: bool = False) -> bytes:
    if noisy:
        img = Image.frombytes("RGB", size, os.urandom(size[0] * size[1] * 3))
    else:
        img = Image.new("RGB", size, (40, 110, 190))
        draw = ImageDraw.Draw(img)
        draw.rectangle(
            [size[0] // 5, size[1] // 5, (size[0] * 4) // 5, (size[1] * 4) // 5],
            fill=(230, 140, 60),
        )
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_static_jpeg(size: tuple[int, int] = (3840, 2160), *, noisy: bool = True) -> bytes:
    if noisy:
        img = Image.frombytes("RGB", size, os.urandom(size[0] * size[1] * 3))
    else:
        img = Image.new("RGB", size, (60, 120, 180))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def _make_animated_gif(frame_count: int = 30, size: tuple[int, int] = (240, 180)) -> bytes:
    frames: list[Image.Image] = []
    for idx in range(frame_count):
        color = ((40 + idx * 17) % 240, (70 + idx * 23) % 240, (110 + idx * 13) % 240)
        im = Image.new("RGB", size, color)
        draw = ImageDraw.Draw(im)
        box_x = int((size[0] - 28) * (idx / max(1, frame_count - 1)))
        draw.rectangle([box_x, 16, box_x + 24, 40], fill=(255, 255, 255))
        frames.append(im)
    buf = io.BytesIO()
    frames[0].save(
        buf,
        format="GIF",
        save_all=True,
        append_images=frames[1:],
        duration=50,
        loop=0,
    )
    return buf.getvalue()


def _collect_image_urls(messages: list[dict[str, Any]]) -> list[str]:
    urls: list[str] = []
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    url = str((part.get("image_url") or {}).get("url") or "")
                    if url:
                        urls.append(url)
    return urls


def _extract_message_text(msg: dict[str, Any]) -> str:
    content = msg.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            str(p.get("text") or "")
            for p in content
            if isinstance(p, dict) and p.get("type") == "text"
        )
    return ""


async def _init_env(
    tmp_path: Path,
    *,
    llm_client: Any = None,
) -> dict[str, Any]:
    settings = Settings(
        data_dir=tmp_path / "data",
        admin_password="WaveBTestPassword!2026",
        cookie_secure=False,
    )
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    await run_migrations(db)

    now = utc_now_iso()
    await db.set_config("system_timezone", "Asia/Shanghai")
    await db.set_config("user_persona", {"name": "林阳", "description": "海边小镇的插画师"})
    await db.set_config("user_room_id", "home_living")

    async with db.write_transaction() as conn:
        await conn.execute(
            """
            INSERT OR IGNORE INTO characters
              (id, name, aliases_json, short_bio, persona_text, sort_order, enabled, created_at, updated_at)
            VALUES
              ('char_a', '林小雨', '["小雨"]', '温柔室友', '你是{{char}}，正陪着{{user}}住在海边小镇。', 0, 1, ?, ?)
            """,
            (now, now),
        )
        await conn.execute(
            """
            INSERT OR IGNORE INTO character_states
              (character_id, room_id, activity_text, mood_updated_at, updated_at)
            VALUES
              ('char_a', 'cafe_window', '喝拿铁看书', ?, ?)
            """,
            (now, now),
        )

    timeline = TimelineService(db=db, settings=settings)
    bridge_service = WindowBridgeSummaryService(db=db, llm_client=llm_client)
    composer = PromptComposer(
        db=db,
        settings=settings,
        timeline_service=timeline,
        window_bridge_summary_service=bridge_service,
    )
    return {
        "settings": settings,
        "db": db,
        "timeline": timeline,
        "bridge_service": bridge_service,
        "composer": composer,
    }


async def _seed_bridge_summary(
    db: Database,
    *,
    character_id: str,
    summary: str,
    upto_seq: int,
    anchor_seq: int,
    world_id: str = "tide_town",
    input_epoch: int = 0,
) -> WindowBridgeSummary:
    record = WindowBridgeSummary(
        character_id=character_id,
        summary=summary,
        upto_seq=upto_seq,
        anchor_seq=anchor_seq,
        world_id=world_id,
        input_epoch=input_epoch,
        updated_at=utc_now_iso(),
    )
    await db.execute_write(
        """
        INSERT INTO system_config (key, value_json, updated_at)
        VALUES (?, ?, ?)
        ON CONFLICT(key) DO UPDATE SET
          value_json = excluded.value_json,
          updated_at = excluded.updated_at
        """,
        (
            bridge_summary_config_key(character_id),
            json.dumps(record.to_dict(), ensure_ascii=False),
            record.updated_at,
        ),
    )
    return record


# ---------------------------------------------------------------------------
# 1. Animated GIF (30 frames) & 4K static preprocessing without mutating disk
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_30_frame_gif_and_4k_image_preprocessing_preserves_disk_files(
    tmp_path: Path,
) -> None:
    env = await _init_env(tmp_path)
    db: Database = env["db"]
    settings: Settings = env["settings"]
    timeline: TimelineService = env["timeline"]
    composer: PromptComposer = env["composer"]

    try:
        gif_bytes = _make_animated_gif(frame_count=30, size=(320, 240))
        gif_sha_before = hashlib.sha256(gif_bytes).hexdigest()
        gif_att = validate_and_save_upload(settings, "funny_cat.gif", gif_bytes)
        gif_path = Path(gif_att["path"])

        await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="看看这个搞笑猫猫动图",
            attachments=[gif_att],
        )

        composed = await composer.build(
            character_id="char_a",
            channel="phone",
            room_key="phone:dm:char_a",
        )

        urls = _collect_image_urls(composed.messages)
        assert len(urls) == 1
        assert urls[0].startswith("data:image/jpeg;base64,")

        decoded_jpeg = base64.b64decode(urls[0].split(",", 1)[1])
        assert 0 < len(decoded_jpeg) <= DEFAULT_VISION_MAX_BYTES
        with Image.open(io.BytesIO(decoded_jpeg)) as out_img:
            assert out_img.format == "JPEG"
            assert max(out_img.size) <= 1200

        user_text = _extract_message_text(composed.messages[-1])
        assert "[动图关键帧拼图: 共30帧, 采样9帧]" in user_text

        vstats = composed.manifest["vision"]
        assert vstats["attached_image_count"] == 1
        assert vstats["degraded_image_count"] == 0
        assert vstats["animated_grid_count"] == 1
        assert vstats["compressed_image_count"] == 1
        assert vstats["total_original_image_bytes"] == len(gif_bytes)
        assert vstats["total_processed_image_bytes"] == len(decoded_jpeg)
        assert 450 <= vstats["vision_estimated_tokens"] <= 650
        assert composed.manifest["estimated_tokens"] >= vstats["vision_estimated_tokens"]

        # Original GIF file on disk MUST remain 100% byte-identical
        disk_after = gif_path.read_bytes()
        assert disk_after == gif_bytes
        assert hashlib.sha256(disk_after).hexdigest() == gif_sha_before

        # 4K high-entropy static JPEG -> downscaled & compressed to <= 512 KiB
        big_jpeg = _make_static_jpeg(size=(3840, 2160), noisy=True)
        assert len(big_jpeg) > DEFAULT_VISION_MAX_BYTES
        big_att = validate_and_save_upload(settings, "photo_4k.jpg", big_jpeg)
        big_path = Path(big_att["path"])
        await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="哈哈哈太可爱了",
        )
        await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="再看这张超清大图",
            attachments=[big_att],
        )

        composed_2 = await composer.build(
            character_id="char_a",
            channel="phone",
            room_key="phone:dm:char_a",
        )
        urls_2 = _collect_image_urls(composed_2.messages)
        assert len(urls_2) == 2
        assert urls_2[1].startswith("data:image/jpeg;base64,")
        decoded_big = base64.b64decode(urls_2[1].split(",", 1)[1])
        assert 0 < len(decoded_big) <= DEFAULT_VISION_MAX_BYTES
        with Image.open(io.BytesIO(decoded_big)) as big_out:
            assert big_out.format == "JPEG"
            assert max(big_out.size) <= 1280
        assert big_path.read_bytes() == big_jpeg
        assert composed_2.manifest["vision"]["compressed_image_count"] == 2
        assert composed_2.manifest["vision"]["total_processed_image_bytes"] < composed_2.manifest["vision"]["total_original_image_bytes"]

        # Tiny 1x1 RGB PNG stays compact PNG without JPEG bloat
        tiny_png = _make_minimal_png((12, 34, 56))
        tiny_att = validate_and_save_upload(settings, "tiny.png", tiny_png)
        await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="看到了",
        )
        await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="小图标",
            attachments=[tiny_att],
        )
        composed_3 = await composer.build(
            character_id="char_a",
            channel="phone",
            room_key="phone:dm:char_a",
        )
        urls_3 = _collect_image_urls(composed_3.messages)
        assert urls_3[-1] == f"data:image/png;base64,{base64.b64encode(tiny_png).decode('ascii')}"
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 2. Old-image immortal bug regression (`vision_recent_turns` strict user decay)
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_old_image_decays_after_text_only_turns_and_uses_gif_placeholder(
    tmp_path: Path,
) -> None:
    env = await _init_env(tmp_path)
    db: Database = env["db"]
    settings: Settings = env["settings"]
    timeline: TimelineService = env["timeline"]
    composer: PromptComposer = env["composer"]

    try:
        await db.set_config("vision_recent_turns", 3)

        png_att = validate_and_save_upload(settings, "old_pic.png", _make_static_png((120, 90)))
        gif_att = validate_and_save_upload(settings, "old_anim.gif", _make_animated_gif(frame_count=6))

        # Turn 1: user sends 1 PNG + 1 GIF
        await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="最初发的两张图",
            attachments=[png_att, gif_att],
        )
        await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="收到啦",
        )

        # Turns 2..6: 5 pure text turns in the same room -> old images MUST decay completely!
        for i in range(1, 6):
            await timeline.append_message(
                channel="phone",
                room_key="phone:dm:char_a",
                sender_type="user",
                sender_id="user",
                visible_char_ids=["char_a"],
                content=f"纯文字闲聊第{i}轮",
            )
            await timeline.append_message(
                channel="phone",
                room_key="phone:dm:char_a",
                sender_type="character",
                sender_id="char_a",
                visible_char_ids=["char_a"],
                content=f"回复第{i}轮",
            )

        composed = await composer.build(
            character_id="char_a",
            channel="phone",
            room_key="phone:dm:char_a",
        )

        assert _collect_image_urls(composed.messages) == []
        first_user_msg = composed.messages[0]
        assert isinstance(first_user_msg["content"], str)
        assert "[图片]" in first_user_msg["content"]
        assert "[动图]" in first_user_msg["content"]

        vstats = composed.manifest["vision"]
        assert vstats["recent_turns"] == 3
        assert vstats["attached_image_count"] == 0
        assert vstats["degraded_image_count"] == 2
        assert vstats["vision_estimated_tokens"] == 0
        assert any(
            d.get("reason") == "vision_recent_turns_exceeded"
            for d in composed.manifest["dropped_items"]
        )

        # Cross-room image isolation remains intact even if it is the newest message overall
        group_att = validate_and_save_upload(settings, "grp.png", _make_static_png((80, 80)))
        await timeline.append_message(
            channel="phone",
            room_key="phone:group",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="群里发的新图",
            attachments=[group_att],
        )
        composed_cross = await composer.build(
            character_id="char_a",
            channel="phone",
            room_key="phone:dm:char_a",
        )
        assert _collect_image_urls(composed_cross.messages) == []
        assert any(
            d.get("reason") == "cross_channel_image_isolated"
            for d in composed_cross.manifest["dropped_items"]
        )
        assert "[你在手机群聊发了一张图片]" in _extract_message_text(composed_cross.messages[-1])
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 3. Per-request raw image cap (`max_raw_images = max(keep_count, 4)`)
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_max_raw_images_cap_keeps_newest_and_degrades_oldest(tmp_path: Path) -> None:
    env = await _init_env(tmp_path)
    db: Database = env["db"]
    settings: Settings = env["settings"]
    timeline: TimelineService = env["timeline"]
    composer: PromptComposer = env["composer"]

    try:
        await db.set_config("vision_recent_turns", 3)  # max_raw_images = max(3, 4) = 4

        # 3 recent user turns x 3 images = 9 images total; newest 4 must be kept, oldest 5 degraded
        for turn in range(3):
            atts = []
            for k in range(3):
                if turn == 0 and k == 0:
                    atts.append(
                        validate_and_save_upload(
                            settings,
                            f"t{turn}_k{k}.gif",
                            _make_animated_gif(frame_count=4, size=(96, 96)),
                        )
                    )
                else:
                    atts.append(
                        validate_and_save_upload(
                            settings,
                            f"t{turn}_k{k}.png",
                            _make_static_png((100 + turn * 20, 80 + k * 10)),
                        )
                    )
            await timeline.append_message(
                channel="phone",
                room_key="phone:dm:char_a",
                sender_type="user",
                sender_id="user",
                visible_char_ids=["char_a"],
                content=f"第{turn + 1}批三连图",
                attachments=atts,
            )
            await timeline.append_message(
                channel="phone",
                room_key="phone:dm:char_a",
                sender_type="character",
                sender_id="char_a",
                visible_char_ids=["char_a"],
                content=f"收到第{turn + 1}批",
            )

        composed = await composer.build(
            character_id="char_a",
            channel="phone",
            room_key="phone:dm:char_a",
        )

        user_msgs = [m for m in composed.messages if m["role"] == "user"]
        assert len(user_msgs) == 3

        # Turn 1: all 3 images exceeded cap -> pure text with [动图] + [图片] [图片]
        assert isinstance(user_msgs[0]["content"], str)
        assert "[动图]" in user_msgs[0]["content"]
        assert user_msgs[0]["content"].count("[图片]") == 2

        # Turn 2: first 2 degraded, newest 1 attached
        assert isinstance(user_msgs[1]["content"], list)
        turn2_imgs = [p for p in user_msgs[1]["content"] if p.get("type") == "image_url"]
        assert len(turn2_imgs) == 1
        assert _extract_message_text(user_msgs[1]).count("[图片]") == 2

        # Turn 3: all 3 newest attached
        assert isinstance(user_msgs[2]["content"], list)
        turn3_imgs = [p for p in user_msgs[2]["content"] if p.get("type") == "image_url"]
        assert len(turn3_imgs) == 3

        vstats = composed.manifest["vision"]
        assert vstats["attached_image_count"] == 4
        assert vstats["degraded_image_count"] == 5
        cap_drops = [
            d for d in composed.manifest["dropped_items"]
            if d.get("reason") == "vision_image_cap_exceeded"
        ]
        assert len(cap_drops) == 5
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 4. Corrupt image fail-safe degradation vs missing file ERR_IMAGE_READ_FAILED
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_corrupt_image_degrades_safely_without_500_while_missing_file_raises(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    env = await _init_env(tmp_path)
    db: Database = env["db"]
    settings: Settings = env["settings"]
    timeline: TimelineService = env["timeline"]
    composer: PromptComposer = env["composer"]

    try:
        corrupt_gif_path = settings.uploads_dir / "img_corrupt_gif.gif"
        corrupt_gif_path.write_bytes(b"GIF89a\x01\x00\x01\x00CORRUPTED_GARBAGE_BYTES")
        corrupt_png_path = settings.uploads_dir / "img_corrupt_png.png"
        corrupt_png_path.write_bytes(b"\x89PNG\r\n\x1a\nBROKEN_PNG_STREAM")

        await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="看看这两张损坏的图",
            attachments=[
                {
                    "id": "img_corrupt_gif",
                    "path": str(corrupt_gif_path),
                    "mime": "image/gif",
                    "filename": "broken.gif",
                },
                {
                    "id": "img_corrupt_png",
                    "path": str(corrupt_png_path),
                    "mime": "image/png",
                    "filename": "broken.png",
                },
            ],
        )

        with caplog.at_level(logging.WARNING):
            composed = await composer.build(
                character_id="char_a",
                channel="phone",
                room_key="phone:dm:char_a",
            )

        assert _collect_image_urls(composed.messages) == []
        msg_text = _extract_message_text(composed.messages[-1])
        assert "[动图无法解析]" in msg_text
        assert "[图片无法解析]" in msg_text
        assert composed.manifest["vision"]["attached_image_count"] == 0
        assert composed.manifest["vision"]["degraded_image_count"] == 2
        fail_drops = [
            d for d in composed.manifest["dropped_items"]
            if d.get("reason") == "vision_preprocess_failed"
        ]
        assert len(fail_drops) == 2
        assert any("vision" in rec.message.lower() or "image" in rec.message.lower() for rec in caplog.records)

        # Missing file on disk still raises explicit ERR_IMAGE_READ_FAILED (zero silent drop)
        valid_att = validate_and_save_upload(settings, "will_delete.png", _make_minimal_png())
        await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="这张文件会被删掉",
            attachments=[valid_att],
        )
        Path(valid_att["path"]).unlink()
        with pytest.raises(AppError) as exc_info:
            await composer.build(
                character_id="char_a",
                channel="phone",
                room_key="phone:dm:char_a",
            )
        assert exc_info.value.code == "ERR_IMAGE_READ_FAILED"
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 5. WindowBridgeSummary injection (KV-cache zero breakage) & regenerate recall
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_window_bridge_summary_injection_kv_cache_safety_and_guards(
    tmp_path: Path,
) -> None:
    env = await _init_env(tmp_path)
    db: Database = env["db"]
    timeline: TimelineService = env["timeline"]
    composer: PromptComposer = env["composer"]

    try:
        # Seed history rows (seqs start at 1..6)
        msgs = []
        for i in range(3):
            u = await timeline.append_message(
                channel="phone",
                room_key="phone:dm:char_a",
                sender_type="user",
                sender_id="user",
                visible_char_ids=["char_a"],
                content=f"当前窗口用户消息{i}",
            )
            a = await timeline.append_message(
                channel="phone",
                room_key="phone:dm:char_a",
                sender_type="character",
                sender_id="char_a",
                visible_char_ids=["char_a"],
                content=f"当前窗口角色回复{i}",
            )
            msgs.extend([u, a])

        # Baseline without bridge summary
        base_composed = await composer.build(
            character_id="char_a",
            channel="phone",
            room_key="phone:dm:char_a",
        )
        base_static, _ = split_system_like_aether_8320(base_composed.system_prompt)
        assert base_composed.manifest["window_bridge_summary"] == {
            "injected": False,
            "upto_seq": None,
            "chars": 0,
        }

        # Advance window anchor to msg[2].seq so msgs[2..] form current window and seq <= msg[1].seq is evicted
        window_first_seq = int(msgs[2]["seq"])
        evicted_upto_seq = int(msgs[1]["seq"])
        await timeline._set_window_anchor("char_a", window_first_seq)
        summary_text = "林阳和林小雨刚才商量晚上一起去海边散步，还约定买草莓蛋糕。"
        await _seed_bridge_summary(
            db,
            character_id="char_a",
            summary=summary_text,
            upto_seq=evicted_upto_seq,
            anchor_seq=window_first_seq,
            world_id="tide_town",
        )

        # Enabled + matching world + non-overlapping -> injected in dynamic_tail ONLY
        with_bridge = await composer.build(
            character_id="char_a",
            channel="phone",
            room_key="phone:dm:char_a",
        )
        bridge_static, bridge_live = split_system_like_aether_8320(with_bridge.system_prompt)
        assert bridge_static == base_static, "Bridge summary MUST NOT mutate static_prefix bytes!"
        assert summary_text not in bridge_static
        assert any("<recent_bridge>" in blk and summary_text in blk for blk in bridge_live)
        for blk in bridge_live:
            assert AETHER_LIVE_BLOCK_RE.match(blk)
            assert "\n\n" not in blk
        assert with_bridge.manifest["window_bridge_summary"] == {
            "injected": True,
            "upto_seq": evicted_upto_seq,
            "chars": len(summary_text),
        }

        # Toggle disabled -> NOT injected
        await db.set_config("context_bridge_summary_enabled", False)
        disabled_composed = await composer.build(
            character_id="char_a",
            channel="phone",
            room_key="phone:dm:char_a",
        )
        assert summary_text not in disabled_composed.system_prompt
        assert disabled_composed.manifest["window_bridge_summary"]["injected"] is False
        await db.set_config("context_bridge_summary_enabled", True)

        # Cross-world summary -> NOT injected
        await _seed_bridge_summary(
            db,
            character_id="char_a",
            summary="另一个世界的秘密摘要",
            upto_seq=evicted_upto_seq,
            anchor_seq=window_first_seq,
            world_id="cyber_world_other",
        )
        cross_world_composed = await composer.build(
            character_id="char_a",
            channel="phone",
            room_key="phone:dm:char_a",
        )
        assert "另一个世界的秘密摘要" not in cross_world_composed.system_prompt
        assert cross_world_composed.manifest["window_bridge_summary"]["injected"] is False

        # Overlapping upto_seq >= current_window_first_seq -> NOT injected
        await _seed_bridge_summary(
            db,
            character_id="char_a",
            summary="与当前窗口重叠的摘要",
            upto_seq=window_first_seq,
            anchor_seq=window_first_seq,
            world_id="tide_town",
        )
        overlap_composed = await composer.build(
            character_id="char_a",
            channel="phone",
            room_key="phone:dm:char_a",
        )
        assert "与当前窗口重叠的摘要" not in overlap_composed.system_prompt
        assert overlap_composed.manifest["window_bridge_summary"]["injected"] is False

        # TurnOrchestrator._atomic_recall_messages_for_regenerate invalidates overlapping bridge summary
        await _seed_bridge_summary(
            db,
            character_id="char_a",
            summary=summary_text,
            upto_seq=evicted_upto_seq,
            anchor_seq=window_first_seq,
            world_id="tide_town",
        )
        orchestrator = TurnOrchestrator(
            db=db,
            settings=env["settings"],
            llm_client=None,
            prompt_composer=composer,
            timeline_service=timeline,
        )
        # Recalling a newer message (seq > upto_seq) keeps bridge summary intact
        await orchestrator._atomic_recall_messages_for_regenerate(
            room_key="phone:dm:char_a",
            message_ids=[int(msgs[-1]["id"])],
        )
        still_present = await db.fetchone(
            "SELECT value_json FROM system_config WHERE key = ?",
            (bridge_summary_config_key("char_a"),),
        )
        assert still_present is not None

        # Recalling an older message (seq <= upto_seq) atomically invalidates bridge summary
        await orchestrator._atomic_recall_messages_for_regenerate(
            room_key="phone:dm:char_a",
            message_ids=[int(msgs[1]["id"])],
        )
        after_old_recall = await db.fetchone(
            "SELECT value_json FROM system_config WHERE key = ?",
            (bridge_summary_config_key("char_a"),),
        )
        assert after_old_recall is None
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 6. Hard input token budget (`context_max_input_tokens`) & ephemeral tokens
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_context_max_input_tokens_stage1_stage2_floor_and_zero_disable(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    env = await _init_env(tmp_path)
    db: Database = env["db"]
    settings: Settings = env["settings"]
    timeline: TimelineService = env["timeline"]
    composer: PromptComposer = env["composer"]

    try:
        gif_att = validate_and_save_upload(
            settings,
            "stage1_old.gif",
            _make_animated_gif(frame_count=20, size=(240, 180)),
        )
        recent_att = validate_and_save_upload(
            settings,
            "latest_pic.png",
            _make_static_png((320, 240)),
        )

        # Turn 1: old turn with GIF + moderate text
        await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="旧轮次发了动图：" + ("海风吹过灯塔的傍晚。" * 25),
            attachments=[gif_att],
        )
        await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="旧轮次回复：" + ("夕阳洒在海面上真好看。" * 25),
        )

        # Turns 2..5: text-heavy history turns
        for i in range(2, 6):
            await timeline.append_message(
                channel="phone",
                room_key="phone:dm:char_a",
                sender_type="user",
                sender_id="user",
                visible_char_ids=["char_a"],
                content=f"中段第{i}轮用户发言：" + ("记录今天的日常细节与聊天内容。" * 25),
            )
            await timeline.append_message(
                channel="phone",
                room_key="phone:dm:char_a",
                sender_type="character",
                sender_id="char_a",
                visible_char_ids=["char_a"],
                content=f"中段第{i}轮角色回复：" + ("认真回应并聊起小镇趣事。" * 25),
            )

        # Turn 6 (latest): user sends latest image + message
        latest_marker = "LATEST_USER_TURN_MUST_SURVIVE"
        await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content=f"{latest_marker}，快看我刚拍的画作",
            attachments=[recent_att],
        )

        # Keep vision_recent_turns large enough so BOTH Turn 1 GIF and Turn 6 PNG are attached initially
        await db.set_config("vision_recent_turns", 10)

        # A. context_max_input_tokens = 0 disables hard trimming completely
        await db.set_config("context_max_input_tokens", 0)
        unbounded = await composer.build(
            character_id="char_a",
            channel="phone",
            room_key="phone:dm:char_a",
        )
        assert len(unbounded.messages) == 11
        assert unbounded.manifest["vision"]["attached_image_count"] == 2
        assert unbounded.manifest["context_budget"] == {
            "max_input_tokens": 0,
            "estimated_input_tokens": unbounded.manifest["estimated_tokens"],
            "budget_trimmed_images": 0,
            "budget_trimmed_messages": 0,
            "budget_trimmed_dynamic_blocks": 0,
            "budget_exceeded": False,
        }

        # B. Stage 1 ONLY: set budget just below unbounded so degrading Turn 1 GIF (~500 tok) suffices
        stage1_budget = unbounded.manifest["estimated_tokens"] - 150
        await db.set_config("context_max_input_tokens", stage1_budget)
        with caplog.at_level(logging.WARNING):
            stage1_res = await composer.build(
                character_id="char_a",
                channel="phone",
                room_key="phone:dm:char_a",
            )
        assert stage1_res.manifest["context_budget"]["budget_trimmed_images"] == 1
        assert stage1_res.manifest["context_budget"]["budget_trimmed_messages"] == 0
        assert stage1_res.manifest["context_budget"]["budget_exceeded"] is False
        assert stage1_res.manifest["estimated_tokens"] <= stage1_budget
        assert unbounded.manifest["vision"]["compressed_image_count"] == 1
        assert stage1_res.manifest["vision"]["attached_image_count"] == 1
        assert stage1_res.manifest["vision"]["degraded_image_count"] == 1
        assert stage1_res.manifest["vision"]["animated_grid_count"] == 0
        # Turn 1 GIF (compressed) was degraded; Turn 6 flat PNG kept original bytes -> compressed_image_count == 0
        assert stage1_res.manifest["vision"]["compressed_image_count"] == 0
        # Old Turn 1 degraded to text `[动图]` with storyboard annotation stripped; latest Turn 6 image preserved!
        assert isinstance(stage1_res.messages[0]["content"], str)
        assert "[动图]" in stage1_res.messages[0]["content"]
        assert "[动图关键帧拼图" not in stage1_res.messages[0]["content"]
        assert len(_collect_image_urls([stage1_res.messages[-1]])) == 1
        stage1_hist_slot = next(s for s in stage1_res.manifest["slots"] if s["slot_key"] == "history")
        assert stage1_hist_slot["truncated"] is True
        assert {
            "source": "history:image",
            "reason": "context_token_budget_image_degraded",
        } in stage1_res.manifest["dropped_items"]

        # C. Stage 1 + Stage 2: tight budget forces old image degradation + user-boundary history trim
        stage2_budget = stage1_res.manifest["estimated_tokens"] - 900
        await db.set_config("context_max_input_tokens", stage2_budget)
        stage2_res = await composer.build(
            character_id="char_a",
            channel="phone",
            room_key="phone:dm:char_a",
        )
        cb2 = stage2_res.manifest["context_budget"]
        assert cb2["max_input_tokens"] == stage2_budget
        assert cb2["budget_trimmed_images"] >= 1
        assert cb2["budget_trimmed_messages"] >= 2
        assert cb2["budget_exceeded"] is False
        assert cb2["estimated_input_tokens"] == stage2_res.manifest["estimated_tokens"]
        assert stage2_res.messages[0]["role"] == "user"
        assert len(stage2_res.messages) >= 1
        assert latest_marker in _extract_message_text(stage2_res.messages[-1])
        # History slot manifest stays synchronized with trimmed messages
        hist_slot = next(s for s in stage2_res.manifest["slots"] if s["slot_key"] == "history")
        assert hist_slot["message_count"] == len(stage2_res.messages)
        assert hist_slot["chars"] == len(hist_slot["rendered_text"])
        assert hist_slot["truncated"] is True
        assert any(
            d.get("source") == "history"
            and d.get("reason") == "context_token_budget_trimmed"
            and d.get("trimmed_messages") == cb2["budget_trimmed_messages"]
            for d in stage2_res.manifest["dropped_items"]
        )

        # D. Ultra-tight budget (smaller than static_prefix itself):
        #    dry_run=False MUST fail-closed with ERR_CONTEXT_BUDGET_EXCEEDED;
        #    dry_run=True returns diagnostic manifest with budget_exceeded=True and trims down to last 1 user turn.
        await db.set_config("context_max_input_tokens", 100)
        with pytest.raises(AppError) as over_exc:
            await composer.build(
                character_id="char_a",
                channel="phone",
                room_key="phone:dm:char_a",
            )
        assert over_exc.value.code == "ERR_CONTEXT_BUDGET_EXCEEDED"
        assert over_exc.value.status_code == 400
        assert isinstance(over_exc.value.detail, dict)
        assert over_exc.value.detail["budget_exceeded"] is True

        floor_res = await composer.build(
            character_id="char_a",
            channel="phone",
            room_key="phone:dm:char_a",
            dry_run=True,
        )
        assert floor_res.manifest["context_budget"]["budget_exceeded"] is True
        assert len(floor_res.messages) == 1
        assert floor_res.messages[0]["role"] == "user"
        assert latest_marker in _extract_message_text(floor_res.messages[-1])

        # E. Ephemeral TV frame vision tokens are counted into manifest["estimated_tokens"]
        await db.set_config("context_max_input_tokens", 0)
        tv_frame_b64 = base64.b64encode(_make_static_png((640, 360))).decode("ascii")
        no_tv = await composer.build(
            character_id="char_a",
            channel="in_person",
            room_id="home_living",
            room_key="room:home_living",
        )
        with_tv = await composer.build(
            character_id="char_a",
            channel="in_person",
            room_id="home_living",
            room_key="room:home_living",
            ephemeral_images=[
                {
                    "data_uri": f"data:image/png;base64,{tv_frame_b64}",
                    "caption": "客厅电视画面",
                }
            ],
        )
        assert with_tv.manifest["vision"]["ephemeral_tv_images"] == 1
        eph_tok = with_tv.manifest["vision"]["ephemeral_vision_tokens"]
        assert 128 <= eph_tok <= 512
        assert with_tv.manifest["estimated_tokens"] >= no_tv.manifest["estimated_tokens"] + eph_tok
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 7. `runtime.py` & `main.py` wiring + live step/recall callback verification
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_runtime_container_and_main_wiring_and_step_callbacks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 7a. AppContainer dataclass exposes `window_bridge_summary_service` defaulting to None
    field_names = {f.name: f.default for f in dataclasses.fields(AppContainer)}
    assert "window_bridge_summary_service" in field_names
    assert field_names["window_bridge_summary_service"] is None

    # 7b. Static AST wiring audit of `app/main.py` (verifies exact bindings & shutdown hook)
    main_py = Path(__file__).resolve().parents[1] / "app" / "main.py"
    source = main_py.read_text(encoding="utf-8")
    tree = ast.parse(source)
    call_attr_names: set[str] = set()
    kwarg_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute):
                call_attr_names.add(node.func.attr)
            elif isinstance(node.func, ast.Name):
                call_attr_names.add(node.func.id)
            for kw in node.keywords:
                if kw.arg:
                    kwarg_names.add(kw.arg)

    assert "WindowBridgeSummaryService" in call_attr_names
    assert "set_window_step_callback" in call_attr_names
    assert "set_recall_invalidation_callback" in call_attr_names
    assert "schedule_step_compression" in call_attr_names
    assert "window_bridge_summary_service" in kwarg_names
    assert "await window_bridge_summary_service.shutdown()" in source

    # 7c. Real runtime wiring check: stepping TimelineService triggers compression, recall invalidates
    scheduled_calls: list[dict[str, Any]] = []

    class _RecordingLLM:
        async def complete(self, **kwargs: Any) -> Any:
            scheduled_calls.append(kwargs)
            return type(
                "_Res",
                (),
                {"content": "林阳和林小雨聊了很久小镇日常。", "trace_id": "tr_wire_1"},
            )()

    env = await _init_env(tmp_path / "wired", llm_client=_RecordingLLM())
    db: Database = env["db"]
    timeline: TimelineService = env["timeline"]
    bridge_service: WindowBridgeSummaryService = env["bridge_service"]
    composer: PromptComposer = env["composer"]

    try:
        async def _step_cb(
            character_id: str,
            evicted_messages: list[dict[str, Any]],
            new_anchor_seq: int,
        ) -> None:
            char_row = await db.fetchone("SELECT name FROM characters WHERE id = ?", (character_id,))
            assert char_row is not None
            bridge_service.schedule_step_compression(
                character_id=character_id,
                character_name=str(char_row["name"]),
                evicted_messages=evicted_messages,
                new_anchor_seq=new_anchor_seq,
                active_world_id="tide_town",
                user_name="林阳",
            )

        timeline.set_window_step_callback(_step_cb)
        timeline.set_recall_invalidation_callback(bridge_service.invalidate_if_recalled)

        # Configure small max_turns so 20 messages force a clean anchor step forward
        await db.set_config("history_max_turns", 4)
        created_msgs = []
        for i in range(20):
            is_user = (i % 2) == 0
            m = await timeline.append_message(
                channel="phone",
                room_key="phone:dm:char_a",
                sender_type="user" if is_user else "character",
                sender_id="user" if is_user else "char_a",
                visible_char_ids=["char_a"],
                content=f"滑窗测试消息_{i}",
            )
            created_msgs.append(m)

        # Trigger history read -> steps anchor and fires async bridge compression
        await composer.build(
            character_id="char_a",
            channel="phone",
            room_key="phone:dm:char_a",
        )
        # Let background step callback and compression task settle
        for _ in range(30):
            if scheduled_calls and not bridge_service._active_tasks:
                break
            await asyncio.sleep(0.05)

        assert len(scheduled_calls) == 1
        next_composed = await composer.build(
            character_id="char_a",
            channel="phone",
            room_key="phone:dm:char_a",
        )
        assert next_composed.manifest["window_bridge_summary"]["injected"] is True
        assert "林阳和林小雨聊了很久小镇日常。" in next_composed.system_prompt

        # Recall an evicted message -> automatically invalidates summary via recall hook
        await timeline.recall_message(int(created_msgs[0]["id"]), recall_pair=False)
        after_recall = await composer.build(
            character_id="char_a",
            channel="phone",
            room_key="phone:dm:char_a",
        )
        assert after_recall.manifest["window_bridge_summary"]["injected"] is False
    finally:
        await bridge_service.shutdown()
        await db.close()

    # 7d. Full FastAPI lifespan boot test when FastAPI is installed in the test environment
    if _HAS_FASTAPI:
        from app.main import create_app

        monkeypatch.setenv("RP_TOWN_DISABLE_SCHEDULER", "1")
        cfg = Settings(
            data_dir=tmp_path / "full_app_data",
            admin_password="FullAppPassword!2026",
            cookie_secure=False,
        )
        app = create_app(cfg)
        async with app.router.lifespan_context(app):
            container = app.state.container
            assert isinstance(container.window_bridge_summary_service, WindowBridgeSummaryService)
            assert container.prompt_composer.window_bridge_summary_service is container.window_bridge_summary_service
            assert callable(container.timeline_service._on_window_anchor_stepped)
            assert callable(container.timeline_service._on_recall_invalidation)

            # P2-R2-04: Normal recall via main.py wiring MUST increment invalidation_gen exactly once
            # (0 -> 1, never 0 -> 2) while still cancelling any in-flight compression task.
            now = utc_now_iso()
            await container.db.execute_write(
                """
                INSERT OR IGNORE INTO characters
                  (id, name, aliases_json, short_bio, persona_text, sort_order, enabled, created_at, updated_at)
                VALUES
                  ('char_recall_once', '林小雨', '[]', '室友', '你是小雨', 0, 1, ?, ?)
                """,
                (now, now),
            )
            await container.db.execute_write(
                """
                INSERT OR IGNORE INTO character_states
                  (character_id, room_id, activity_text, mood_updated_at, updated_at)
                VALUES
                  ('char_recall_once', 'home_living', '看书', ?, ?)
                """,
                (now, now),
            )
            recall_msg = await container.timeline_service.append_message(
                channel="phone",
                room_key="phone:dm:char_recall_once",
                sender_type="user",
                sender_id="user",
                visible_char_ids=["char_recall_once"],
                content="这条消息会被撤回",
            )
            assert await read_bridge_invalidation_gen(container.db, "char_recall_once") == 0

            in_flight_task = asyncio.create_task(asyncio.sleep(60.0))
            container.window_bridge_summary_service._tasks_by_char.setdefault(
                "char_recall_once", set()
            ).add(in_flight_task)
            try:
                await container.timeline_service.recall_message(
                    int(recall_msg["id"]),
                    recall_pair=False,
                )
                await asyncio.sleep(0)
                assert in_flight_task.cancelled() or in_flight_task.done()
                assert (
                    await read_bridge_invalidation_gen(container.db, "char_recall_once") == 1
                ), "Single recall via main.py callback must NOT double-increment invalidation_gen!"
            finally:
                if not in_flight_task.done():
                    in_flight_task.cancel()
                await asyncio.gather(in_flight_task, return_exceptions=True)
                container.window_bridge_summary_service._tasks_by_char.pop("char_recall_once", None)
        assert container.window_bridge_summary_service._shutting_down is True


# ---------------------------------------------------------------------------
# 8. Codex R1 P1-04: 3-message trim down to last 1 user turn, Stage 4, Hard Gate
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_p1_04_three_msg_trim_stage4_dynamic_shrink_and_hard_gate(
    tmp_path: Path,
) -> None:
    env = await _init_env(tmp_path)
    db: Database = env["db"]
    timeline: TimelineService = env["timeline"]
    composer: PromptComposer = env["composer"]

    try:
        # Build exactly 3 messages: user -> assistant -> user
        m1 = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="第一轮长消息：" + ("潮汐小镇灯塔旁海鸥盘旋。" * 35),
        )
        await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="第一轮长回复：" + ("夕阳把防波堤染成了橘红色。" * 35),
        )
        await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="LATEST_SINGLE_USER_SURVIVES",
        )

        # Seed a bridge summary + optional dynamic extras to exercise Stage 4 as well
        await timeline._set_window_anchor("char_a", int(m1["seq"]) + 10)
        await _seed_bridge_summary(
            db,
            character_id="char_a",
            summary="桥接摘要内容：" + ("之前聊到周末一起去集市买手工果酱和热可可。" * 10),
            upto_seq=int(m1["seq"]) - 1 if int(m1["seq"]) > 1 else 1,
            anchor_seq=int(m1["seq"]) + 10,
            world_id="tide_town",
        )
        # Reset anchor back to None so all 3 messages are visible (use seq=1 for m1)
        await db.execute_write("DELETE FROM character_window_anchors WHERE character_id = 'char_a'")

        # Measure baseline without trimming
        await db.set_config("context_max_input_tokens", 0)
        base = await composer.build(
            character_id="char_a",
            channel="phone",
            room_key="phone:dm:char_a",
        )
        assert len(base.messages) == 3
        base_static, _ = split_system_like_aether_8320(base.system_prompt)

        # Measure single-user-only token floor using history_messages=[last]
        single_user_only = await composer.build(
            character_id="char_a",
            channel="phone",
            room_key="phone:dm:char_a",
            history_messages=[
                {
                    "id": 999,
                    "seq": 999,
                    "channel": "phone",
                    "room_key": "phone:dm:char_a",
                    "sender_type": "user",
                    "sender_id": "user",
                    "visible_char_ids": ["char_a"],
                    "content": "LATEST_SINGLE_USER_SURVIVES",
                    "attachments": [],
                    "created_at": utc_now_iso(),
                }
            ],
        )

        # A. Budget fits 1 user message + system, NOT 3 messages -> trims first 2, keeps only latest user!
        fit_one_budget = single_user_only.manifest["estimated_tokens"] + 30
        assert fit_one_budget < base.manifest["estimated_tokens"]
        await db.set_config("context_max_input_tokens", fit_one_budget)
        trimmed_3_to_1 = await composer.build(
            character_id="char_a",
            channel="phone",
            room_key="phone:dm:char_a",
        )
        assert len(trimmed_3_to_1.messages) == 1
        assert trimmed_3_to_1.messages[0]["role"] == "user"
        assert "LATEST_SINGLE_USER_SURVIVES" in _extract_message_text(trimmed_3_to_1.messages[0])
        assert trimmed_3_to_1.manifest["context_budget"]["budget_trimmed_messages"] == 2
        assert trimmed_3_to_1.manifest["context_budget"]["budget_exceeded"] is False
        assert trimmed_3_to_1.manifest["estimated_tokens"] <= fit_one_budget
        static_after_s2, _ = split_system_like_aether_8320(trimmed_3_to_1.system_prompt)
        assert static_after_s2 == base_static

        # B. Stage 4 trims optional dynamic blocks (<recent_bridge> / wb_dynamic / current_state_peer)
        #    while keeping static_prefix 100% byte-identical!
        # Seed a valid non-overlapping bridge summary (upto_seq < first visible seq=10)
        await _seed_bridge_summary(
            db,
            character_id="char_a",
            summary="桥接摘要内容：" + ("之前聊到周末一起去集市买手工果酱和热可可。" * 10),
            upto_seq=1,
            anchor_seq=10,
            world_id="tide_town",
        )
        latest_only_rows = [
            {
                "id": 10,
                "seq": 10,
                "channel": "phone",
                "room_key": "phone:dm:char_a",
                "sender_type": "user",
                "sender_id": "user",
                "visible_char_ids": ["char_a"],
                "content": "LATEST_SINGLE_USER_SURVIVES",
                "attachments": [],
                "created_at": utc_now_iso(),
            }
        ]
        extra_dyn = {
            "wb_dynamic": "动态世界书条目：" + ("港口今晚有烟火大会和音乐市集。" * 12),
            "current_state_peer": "同伴动态记录：" + ("大家都在广场附近散步聊天。" * 12),
        }
        await db.set_config("context_max_input_tokens", 0)
        with_dyn = await composer.build(
            character_id="char_a",
            channel="phone",
            room_key="phone:dm:char_a",
            history_messages=latest_only_rows,
            extra_dynamic=extra_dyn,
        )
        assert with_dyn.manifest["window_bridge_summary"]["injected"] is True
        dyn_static_before, _ = split_system_like_aether_8320(with_dyn.system_prompt)

        # Pick budget between single_user_only (no optional dynamic blocks) and with_dyn
        stage4_budget = single_user_only.manifest["estimated_tokens"] + 20
        assert stage4_budget < with_dyn.manifest["estimated_tokens"]
        await db.set_config("context_max_input_tokens", stage4_budget)
        stage4_res = await composer.build(
            character_id="char_a",
            channel="phone",
            room_key="phone:dm:char_a",
            history_messages=latest_only_rows,
            extra_dynamic=extra_dyn,
        )
        assert stage4_res.manifest["estimated_tokens"] <= stage4_budget
        assert stage4_res.manifest["context_budget"]["budget_exceeded"] is False
        assert stage4_res.manifest["context_budget"]["budget_trimmed_dynamic_blocks"] >= 1
        assert stage4_res.manifest["window_bridge_summary"]["injected"] is False
        assert "<recent_bridge>" not in stage4_res.system_prompt
        dyn_static_after, _ = split_system_like_aether_8320(stage4_res.system_prompt)
        assert dyn_static_after == dyn_static_before, "Stage 4 MUST NOT touch static_prefix!"
        assert any(
            d.get("reason") == "context_token_budget_dynamic_trimmed"
            for d in stage4_res.manifest["dropped_items"]
        )

        # C. Final Over-Budget Gate: static/protected content exceeds budget
        impossible_budget = 50
        await db.set_config("context_max_input_tokens", impossible_budget)
        with pytest.raises(AppError) as err:
            await composer.build(
                character_id="char_a",
                channel="phone",
                room_key="phone:dm:char_a",
                history_messages=latest_only_rows,
                extra_dynamic=extra_dyn,
                dry_run=False,
            )
        assert err.value.code == "ERR_CONTEXT_BUDGET_EXCEEDED"
        assert err.value.status_code == 400
        assert err.value.detail["budget_exceeded"] is True

        dry_res = await composer.build(
            character_id="char_a",
            channel="phone",
            room_key="phone:dm:char_a",
            history_messages=latest_only_rows,
            extra_dynamic=extra_dyn,
            dry_run=True,
        )
        assert dry_res.manifest["context_budget"]["budget_exceeded"] is True
        assert dry_res.manifest["estimated_tokens"] > impossible_budget
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 9. Codex R1 P2-01: dry_run=True forwarding + legacy stub compatibility
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_p2_01_dry_run_forwards_to_timeline_and_supports_legacy_stub(
    tmp_path: Path,
) -> None:
    env = await _init_env(tmp_path)
    db: Database = env["db"]
    settings: Settings = env["settings"]

    try:
        # 9a. Spy timeline accepting dry_run & active_world_id -> receives exact forwarded values
        recorded_calls: list[dict[str, Any]] = []

        class _ModernTimelineStub:
            async def get_visible_history_for_character(
                self,
                character_id: str,
                *,
                max_turns: int = 24,
                max_chars: int = 18000,
                current_room_key: str | None = None,
                dry_run: bool = False,
                active_world_id: str | None = None,
            ) -> list[dict[str, Any]]:
                recorded_calls.append(
                    {
                        "character_id": character_id,
                        "max_turns": max_turns,
                        "max_chars": max_chars,
                        "current_room_key": current_room_key,
                        "dry_run": dry_run,
                        "active_world_id": active_world_id,
                    }
                )
                return []

        modern_composer = PromptComposer(
            db=db,
            settings=settings,
            timeline_service=_ModernTimelineStub(),  # type: ignore[arg-type]
        )
        await modern_composer.build(
            character_id="char_a",
            channel="phone",
            room_key="phone:dm:char_a",
            dry_run=True,
        )
        await modern_composer.build(
            character_id="char_a",
            channel="phone",
            room_key="phone:dm:char_a",
            dry_run=False,
        )
        assert len(recorded_calls) == 2
        assert recorded_calls[0]["dry_run"] is True
        assert recorded_calls[0]["active_world_id"] == "tide_town"
        assert recorded_calls[1]["dry_run"] is False
        assert recorded_calls[1]["active_world_id"] == "tide_town"

        # 9b. Legacy timeline stub WITHOUT dry_run or active_world_id -> zero TypeError
        legacy_called = False

        class _LegacyTimelineStub:
            async def get_visible_history_for_character(
                self,
                character_id: str,
                *,
                max_turns: int = 24,
                max_chars: int = 18000,
                current_room_key: str | None = None,
            ) -> list[dict[str, Any]]:
                nonlocal legacy_called
                legacy_called = True
                return []

        legacy_composer = PromptComposer(
            db=db,
            settings=settings,
            timeline_service=_LegacyTimelineStub(),  # type: ignore[arg-type]
        )
        await legacy_composer.build(
            character_id="char_a",
            channel="phone",
            room_key="phone:dm:char_a",
            dry_run=True,
        )
        assert legacy_called is True

        # 9c. Real TimelineService end-to-end: dry_run=True writes zero anchors and fires zero step callbacks,
        #     whereas dry_run=False steps anchor and forwards active_world_id to the step callback.
        real_timeline: TimelineService = env["timeline"]
        real_composer: PromptComposer = env["composer"]
        step_events: list[dict[str, Any]] = []

        async def _capture_step(
            character_id: str,
            evicted_messages: list[dict[str, Any]],
            new_anchor_seq: int,
            active_world_id: str | None = None,
        ) -> None:
            step_events.append(
                {
                    "character_id": character_id,
                    "evicted_count": len(evicted_messages),
                    "new_anchor_seq": new_anchor_seq,
                    "active_world_id": active_world_id,
                }
            )

        real_timeline.set_window_step_callback(_capture_step)
        await db.set_config("history_max_turns", 4)
        for i in range(20):
            is_user = (i % 2) == 0
            await real_timeline.append_message(
                channel="phone",
                room_key="phone:dm:char_a",
                sender_type="user" if is_user else "character",
                sender_id="user" if is_user else "char_a",
                visible_char_ids=["char_a"],
                content=f"预览只读校验消息_{i}",
            )

        await real_composer.build(
            character_id="char_a",
            channel="phone",
            room_key="phone:dm:char_a",
            dry_run=True,
        )
        await asyncio.sleep(0.05)
        anchor_after_dry = await db.fetchone(
            "SELECT anchor_seq FROM character_window_anchors WHERE character_id = 'char_a'"
        )
        assert anchor_after_dry is None
        assert step_events == []

        await real_composer.build(
            character_id="char_a",
            channel="phone",
            room_key="phone:dm:char_a",
            dry_run=False,
        )
        for _ in range(20):
            if step_events:
                break
            await asyncio.sleep(0.02)
        anchor_after_live = await db.fetchone(
            "SELECT anchor_seq FROM character_window_anchors WHERE character_id = 'char_a'"
        )
        assert anchor_after_live is not None
        assert len(step_events) == 1
        assert step_events[0]["active_world_id"] == "tide_town"
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 10. Codex R1 P2-03: TurnOrchestrator post-compose TV / encounter cue budgeting
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_p2_03_turn_orchestrator_post_compose_cues_budget_accounting_and_gate(
    tmp_path: Path,
) -> None:
    env = await _init_env(tmp_path)
    db: Database = env["db"]
    settings: Settings = env["settings"]
    timeline: TimelineService = env["timeline"]
    composer: PromptComposer = env["composer"]

    try:
        # Seed history ending with an assistant message so is_tv_companion appends a new user cue
        await timeline.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="旧历史消息：" + ("今天客厅很安静。" * 25),
        )
        await timeline.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="旧历史回复：" + ("嗯，我们一起看电视吧。" * 25),
        )

        llm_calls: list[dict[str, Any]] = []

        class _CapturingLLM:
            async def stream_chat(self, **kwargs: Any) -> Any:
                llm_calls.append(kwargs)

                async def _gen() -> Any:
                    yield {"type": "content", "delta": "哈哈这画面真有意思！"}
                    yield {"type": "done", "content": "哈哈这画面真有意思！", "trace_id": "tr_p2_03"}

                return _gen()

        orchestrator = TurnOrchestrator(
            db=db,
            settings=settings,
            llm_client=_CapturingLLM(),
            prompt_composer=composer,
            timeline_service=timeline,
        )

        # Measure baseline without TV cue
        await db.set_config("context_max_input_tokens", 0)
        base_no_cue = await composer.build(
            character_id="char_a",
            channel="in_person",
            room_id="home_living",
            room_key="room:home_living",
        )

        # A. is_tv_companion with generous budget -> manifest reflects appended TV cue tokens
        outcome_ok: dict[str, Any] = {}
        events_ok = [
            evt
            async for evt in orchestrator._execute_single_character_turn(
                char_id="char_a",
                channel="in_person",
                room_key="room:home_living",
                room_id="home_living",
                visible_char_ids=["char_a"],
                extra_dynamic=None,
                cancel_event=None,
                is_followup=False,
                outcome=outcome_ok,
                is_tv_companion=True,
                tv_user_note="你看这只企鹅摔跤了！",
            )
        ]
        assert not any(e.get("type") == "error" for e in events_ok)
        assert len(llm_calls) == 1
        sent_manifest = llm_calls[-1]["manifest"]
        assert sent_manifest["estimated_tokens"] > base_no_cue.manifest["estimated_tokens"]
        assert (
            sent_manifest["context_budget"]["estimated_input_tokens"]
            == sent_manifest["estimated_tokens"]
        )
        assert any("企鹅摔跤" in _extract_message_text(m) for m in llm_calls[-1]["messages"])

        # B. Tight budget where [user_1, asst_1] exceeds budget, but appending TV cue allows Stage 2
        #    to trim older history down to [tv_cue] and stay strictly within budget!
        llm_calls.clear()
        tight_tv_budget = base_no_cue.manifest["estimated_tokens"] - 100
        await db.set_config("context_max_input_tokens", tight_tv_budget)
        outcome_trim: dict[str, Any] = {}
        events_trim = [
            evt
            async for evt in orchestrator._execute_single_character_turn(
                char_id="char_a",
                channel="in_person",
                room_key="room:home_living",
                room_id="home_living",
                visible_char_ids=["char_a"],
                extra_dynamic=None,
                cancel_event=None,
                is_followup=False,
                outcome=outcome_trim,
                is_tv_companion=True,
                tv_user_note="企鹅滑倒啦！",
            )
        ]
        assert not any(e.get("type") == "error" for e in events_trim)
        assert len(llm_calls) == 1
        assert llm_calls[-1]["manifest"]["estimated_tokens"] <= tight_tv_budget
        assert llm_calls[-1]["manifest"]["context_budget"]["budget_trimmed_messages"] >= 2
        assert len(llm_calls[-1]["messages"]) == 1
        assert "企鹅滑倒" in _extract_message_text(llm_calls[-1]["messages"][0])

        # C. encounter_cue pushing a barely-under-budget prompt over the cap triggers
        #    ERR_CONTEXT_BUDGET_EXCEEDED with ZERO LLM calls!
        await db.execute_write("DELETE FROM timeline_messages")
        await timeline.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="我刚推门进来",
        )
        await db.set_config("context_max_input_tokens", 0)
        bare_user_turn = await composer.build(
            character_id="char_a",
            channel="in_person",
            room_id="home_living",
            room_key="room:home_living",
        )
        # Budget fits WITHOUT encounter_cue, but overflows once huge_encounter_cue is appended
        llm_calls.clear()
        huge_encounter_cue = "偶遇情境提示：" + ("此刻推门相见的细节描写。" * 60)
        bare_fit_budget = bare_user_turn.manifest["estimated_tokens"] + 10
        await db.set_config("context_max_input_tokens", bare_fit_budget)
        outcome_err: dict[str, Any] = {}
        events_err = [
            evt
            async for evt in orchestrator._execute_single_character_turn(
                char_id="char_a",
                channel="in_person",
                room_key="room:home_living",
                room_id="home_living",
                visible_char_ids=["char_a"],
                extra_dynamic=None,
                cancel_event=None,
                is_followup=False,
                outcome=outcome_err,
                encounter_cue=huge_encounter_cue,
            )
        ]
        assert len(llm_calls) == 0, "Over-budget encounter_cue turn MUST NOT invoke upstream LLM!"
        assert outcome_err["aborted"] is True
        err_evts = [e for e in events_err if e.get("type") == "error"]
        assert len(err_evts) == 1
        assert err_evts[0]["code"] == "ERR_CONTEXT_BUDGET_EXCEEDED"
        assert err_evts[0]["detail"]["budget_exceeded"] is True

        # D. Direct enforce_final_context_budget helper catches post-compose overflow accurately
        await db.set_config("context_max_input_tokens", 0)
        built = await composer.build(
            character_id="char_a",
            channel="in_person",
            room_id="home_living",
            room_key="room:home_living",
        )
        built.messages.append({"role": "user", "content": huge_encounter_cue})
        with pytest.raises(AppError) as helper_err:
            enforce_final_context_budget(built, max_input_tokens=80, character_id="char_a")
        assert helper_err.value.code == "ERR_CONTEXT_BUDGET_EXCEEDED"
        assert built.manifest["context_budget"]["budget_exceeded"] is True
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 11. Codex R1 P2-04: Degraded GIF strips storyboard cue, zeros stats, marks truncated
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_p2_04_degraded_gif_strips_storyboard_note_zeros_stats_and_ephemeral(
    tmp_path: Path,
) -> None:
    env = await _init_env(tmp_path)
    db: Database = env["db"]
    settings: Settings = env["settings"]
    timeline: TimelineService = env["timeline"]
    composer: PromptComposer = env["composer"]

    try:
        gif1 = validate_and_save_upload(
            settings,
            "anim_30.gif",
            _make_animated_gif(frame_count=30, size=(240, 180)),
        )
        await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="给你看这个动图",
            attachments=[gif1],
        )

        # Baseline with GIF intact
        await db.set_config("context_max_input_tokens", 0)
        unbounded = await composer.build(
            character_id="char_a",
            channel="phone",
            room_key="phone:dm:char_a",
        )
        assert unbounded.manifest["vision"]["attached_image_count"] == 1
        assert unbounded.manifest["vision"]["animated_grid_count"] == 1
        assert unbounded.manifest["vision"]["compressed_image_count"] == 1
        assert "[动图关键帧拼图: 共30帧, 采样9帧]" in _extract_message_text(unbounded.messages[-1])

        # Force Stage 3 degradation of the sole GIF while still allowing the text prompt to fit
        budget_drop_gif = unbounded.manifest["estimated_tokens"] - 200
        await db.set_config("context_max_input_tokens", budget_drop_gif)
        degraded = await composer.build(
            character_id="char_a",
            channel="phone",
            room_key="phone:dm:char_a",
        )
        assert _collect_image_urls(degraded.messages) == []
        final_text = _extract_message_text(degraded.messages[-1])
        assert "[动图]" in final_text
        assert "[动图关键帧拼图" not in final_text
        vstats = degraded.manifest["vision"]
        assert vstats["attached_image_count"] == 0
        assert vstats["animated_grid_count"] == 0
        assert vstats["compressed_image_count"] == 0
        assert vstats["total_processed_image_bytes"] == 0
        assert vstats["vision_estimated_tokens"] == 0
        hist_slot = next(s for s in degraded.manifest["slots"] if s["slot_key"] == "history")
        assert hist_slot["truncated"] is True

        # Two animated GIFs in one message: degrading only GIF 1 strips GIF 1's cue & keeps GIF 2's cue
        gif2 = validate_and_save_upload(
            settings,
            "anim_12.gif",
            _make_animated_gif(frame_count=12, size=(200, 160)),
        )
        await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="收到",
        )
        await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="两连动图",
            attachments=[gif1, gif2],
        )
        await db.set_config("context_max_input_tokens", 0)
        two_gifs = await composer.build(
            character_id="char_a",
            channel="phone",
            room_key="phone:dm:char_a",
            history_messages=[
                {
                    "id": 501,
                    "seq": 501,
                    "channel": "phone",
                    "room_key": "phone:dm:char_a",
                    "sender_type": "user",
                    "sender_id": "user",
                    "visible_char_ids": ["char_a"],
                    "content": "两连动图",
                    "attachments": [gif1, gif2],
                    "created_at": utc_now_iso(),
                }
            ],
        )
        assert two_gifs.manifest["vision"]["attached_image_count"] == 2
        assert two_gifs.manifest["vision"]["animated_grid_count"] == 2
        assert two_gifs.manifest["vision"]["compressed_image_count"] == 2
        # Drop just 1 of the 2 GIFs (~500 tokens each)
        one_gif_budget = two_gifs.manifest["estimated_tokens"] - 150
        await db.set_config("context_max_input_tokens", one_gif_budget)
        partial_deg = await composer.build(
            character_id="char_a",
            channel="phone",
            room_key="phone:dm:char_a",
            history_messages=[
                {
                    "id": 501,
                    "seq": 501,
                    "channel": "phone",
                    "room_key": "phone:dm:char_a",
                    "sender_type": "user",
                    "sender_id": "user",
                    "visible_char_ids": ["char_a"],
                    "content": "两连动图",
                    "attachments": [gif1, gif2],
                    "created_at": utc_now_iso(),
                }
            ],
        )
        assert partial_deg.manifest["vision"]["attached_image_count"] == 1
        assert partial_deg.manifest["vision"]["animated_grid_count"] == 1
        assert partial_deg.manifest["vision"]["compressed_image_count"] == 1
        partial_text = _extract_message_text(partial_deg.messages[-1])
        assert "[动图]" in partial_text
        assert "共30帧" not in partial_text
        assert "共12帧" in partial_text

        # Ephemeral TV image degraded in Stage 3 zeros ephemeral vision telemetry & strips cue text
        tv_b64 = base64.b64encode(_make_static_png((640, 360))).decode("ascii")
        await db.set_config("context_max_input_tokens", 0)
        eph_full = await composer.build(
            character_id="char_a",
            channel="in_person",
            room_id="home_living",
            room_key="room:home_living",
            history_messages=[],
            ephemeral_images=[{"data_uri": f"data:image/png;base64,{tv_b64}", "caption": "客厅电视当前画面"}],
        )
        assert eph_full.manifest["vision"]["ephemeral_tv_images"] == 1
        eph_budget = eph_full.manifest["estimated_tokens"] - 100
        await db.set_config("context_max_input_tokens", eph_budget)
        eph_deg = await composer.build(
            character_id="char_a",
            channel="in_person",
            room_id="home_living",
            room_key="room:home_living",
            history_messages=[],
            ephemeral_images=[{"data_uri": f"data:image/png;base64,{tv_b64}", "caption": "客厅电视当前画面"}],
        )
        assert _collect_image_urls(eph_deg.messages) == []
        assert eph_deg.manifest["vision"]["ephemeral_tv_images"] == 0
        assert eph_deg.manifest["vision"]["ephemeral_vision_tokens"] == 0
        assert eph_deg.manifest["vision"]["vision_estimated_tokens"] == 0
        assert "[电视画面]" in _extract_message_text(eph_deg.messages[-1])
        assert "客厅电视当前画面" not in _extract_message_text(eph_deg.messages[-1])
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 12. Codex R1 P2-05: Truncated tiny PNG (missing IEND) never passes through raw
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_p2_05_truncated_tiny_png_missing_iend_is_reencoded_not_passed_through(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes([0, 12, 34, 56]))
    valid_tiny_png = (
        b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")
    )
    truncated_no_iend_png = (
        b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat)
    )

    # Direct unit check on _should_keep_tiny_original_png
    from app.chat.vision_preprocess import preprocess_image_for_llm_async

    proc_valid = await preprocess_image_for_llm_async(valid_tiny_png, "image/png")
    assert _should_keep_tiny_original_png(valid_tiny_png, proc_valid) is True

    proc_trunc = await preprocess_image_for_llm_async(truncated_no_iend_png, "image/png")
    with caplog.at_level(logging.WARNING):
        assert _should_keep_tiny_original_png(truncated_no_iend_png, proc_trunc) is False
    assert any("verify" in rec.message.lower() for rec in caplog.records)

    # End-to-end via PromptComposer.build(): truncated PNG must NOT pass raw PNG bytes to LLM
    env = await _init_env(tmp_path)
    db: Database = env["db"]
    settings: Settings = env["settings"]
    timeline: TimelineService = env["timeline"]
    composer: PromptComposer = env["composer"]

    try:
        trunc_att = validate_and_save_upload(settings, "truncated.png", truncated_no_iend_png)
        await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="看看这张缺IEND的PNG",
            attachments=[trunc_att],
        )
        composed = await composer.build(
            character_id="char_a",
            channel="phone",
            room_key="phone:dm:char_a",
        )
        urls = _collect_image_urls(composed.messages)
        if urls:
            # Must be safely re-encoded (not raw truncated PNG pass-through) and pass Pillow verify()
            assert not urls[0].startswith("data:image/png;base64,")
            decoded = base64.b64decode(urls[0].split(",", 1)[1])
            assert decoded != truncated_no_iend_png
            with Image.open(io.BytesIO(decoded)) as verified_img:
                verified_img.verify()
        else:
            # Safe degradation is also acceptable if vision_preprocess rejects it
            assert "[图片无法解析]" in _extract_message_text(composed.messages[-1])
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 13. Codex R1 P1-01 & P1-02 wiring: unread_group_floor + step callback active_world_id
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_p1_01_p1_02_bridge_summary_wiring_and_step_callback_world_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = await _init_env(tmp_path)
    db: Database = env["db"]
    settings: Settings = env["settings"]
    timeline: TimelineService = env["timeline"]

    try:
        # Enable sleep gate and activate wakeup_pending:phone:group with read floor = 5
        await db.set_config("sleep_gate_enabled", True)
        now = utc_now_iso()
        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO character_read_cursors (character_id, scope_key, last_seen_seq, last_spoke_at)
                VALUES ('char_a', 'wakeup_pending:phone:group', 5, ?),
                       ('char_a', 'phone_read:phone:group', 5, ?)
                """,
                (now, now),
            )
        await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="私聊问候",
        )

        # 13a. Modern bridge service receives current_room_key & unread_group_floor in DM & in_person,
        #      and unread_group_floor=None in phone:group.
        recorded_bridge_calls: list[dict[str, Any]] = []

        class _ModernBridgeSpy:
            async def get_valid_summary(
                self,
                character_id: str,
                *,
                active_world_id: str,
                current_window_first_seq: int | None,
                current_room_key: str | None = None,
                unread_group_floor: int | None = None,
            ) -> Any:
                recorded_bridge_calls.append(
                    {
                        "character_id": character_id,
                        "active_world_id": active_world_id,
                        "current_window_first_seq": current_window_first_seq,
                        "current_room_key": current_room_key,
                        "unread_group_floor": unread_group_floor,
                    }
                )
                return None

        spy_composer = PromptComposer(
            db=db,
            settings=settings,
            timeline_service=timeline,
            window_bridge_summary_service=_ModernBridgeSpy(),
        )
        await spy_composer.build(
            character_id="char_a",
            channel="phone",
            room_key="phone:dm:char_a",
        )
        await spy_composer.build(
            character_id="char_a",
            channel="in_person",
            room_id="home_living",
            room_key="room:home_living",
        )
        await spy_composer.build(
            character_id="char_a",
            channel="phone",
            room_key="phone:group",
        )

        assert len(recorded_bridge_calls) == 3
        assert recorded_bridge_calls[0]["current_room_key"] == "phone:dm:char_a"
        assert recorded_bridge_calls[0]["unread_group_floor"] == 5
        assert recorded_bridge_calls[1]["current_room_key"] == "room:home_living"
        assert recorded_bridge_calls[1]["unread_group_floor"] == 5
        assert recorded_bridge_calls[2]["current_room_key"] == "phone:group"
        assert recorded_bridge_calls[2]["unread_group_floor"] is None

        # 13b. Legacy bridge stub without new kwargs still works cleanly
        legacy_bridge_calls: list[str] = []

        class _LegacyBridgeStub:
            async def get_valid_summary(
                self,
                character_id: str,
                *,
                active_world_id: str,
                current_window_first_seq: int | None,
            ) -> Any:
                legacy_bridge_calls.append(f"{character_id}:{active_world_id}")
                return None

        legacy_composer = PromptComposer(
            db=db,
            settings=settings,
            timeline_service=timeline,
            window_bridge_summary_service=_LegacyBridgeStub(),
        )
        await legacy_composer.build(
            character_id="char_a",
            channel="phone",
            room_key="phone:dm:char_a",
        )
        assert legacy_bridge_calls == ["char_a:tide_town"]
    finally:
        await db.close()

    # 13c. main.py _on_window_anchor_stepped accepts active_world_id (preventing world-switch race)
    if _HAS_FASTAPI:
        from app.main import create_app

        monkeypatch.setenv("RP_TOWN_DISABLE_SCHEDULER", "1")
        cfg = Settings(
            data_dir=tmp_path / "p1_02_app_data",
            admin_password="StepCallbackPassword!2026",
            cookie_secure=False,
        )
        app = create_app(cfg)
        async with app.router.lifespan_context(app):
            container = app.state.container
            now = utc_now_iso()
            await container.db.execute_write(
                """
                INSERT OR IGNORE INTO characters
                  (id, name, aliases_json, short_bio, persona_text, sort_order, enabled, created_at, updated_at)
                VALUES
                  ('char_race', '林小雨', '[]', '室友', '你是小雨', 0, 1, ?, ?)
                """,
                (now, now),
            )
            # Simulate active_world_id in DB having ALREADY switched to "world_new"
            await container.db.set_config("active_world_id", "world_new")

            scheduled_worlds: list[str] = []

            def _capture_schedule(**kwargs: Any) -> None:
                scheduled_worlds.append(str(kwargs["active_world_id"]))

            monkeypatch.setattr(
                container.window_bridge_summary_service,
                "schedule_step_compression",
                _capture_schedule,
            )
            cb = container.timeline_service._on_window_anchor_stepped
            assert cb is not None
            # Passing explicit active_world_id="world_old" captured at step time overrides switched DB world!
            await cb("char_race", [{"seq": 1, "content": "hi"}], 2, active_world_id="world_old")
            # Omitting active_world_id falls back cleanly to DB active_world_id ("world_new")
            await cb("char_race", [{"seq": 2, "content": "yo"}], 3)

            assert scheduled_worlds == ["world_old", "world_new"]


# ---------------------------------------------------------------------------
# 14. Codex R2 P1-R2-01: caller-supplied history_messages world & orphan isolation
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_p1_r2_01_caller_supplied_history_world_and_orphan_isolation(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    env = await _init_env(tmp_path)
    db: Database = env["db"]
    settings: Settings = env["settings"]
    timeline: TimelineService = env["timeline"]

    try:
        now = utc_now_iso()
        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT OR IGNORE INTO characters
                  (id, name, aliases_json, short_bio, persona_text, sort_order, enabled, created_at, updated_at)
                VALUES
                  ('char_b', '苏晚晴', '[]', '室友', '你是苏晚晴', 1, 1, ?, ?)
                """,
                (now, now),
            )
            await conn.execute(
                """
                INSERT INTO worlds (id, name, badge_char, subtitle, created_at, updated_at)
                VALUES ('cyber_world', '霓虹异界', '霓', '赛博空间', ?, ?)
                """,
                (now, now),
            )
            await conn.execute(
                """
                INSERT INTO town_places (id, name, description, world_id, created_at)
                VALUES ('cyber_plaza', '赛博广场', '霓虹广场', 'cyber_world', ?)
                """,
                (now,),
            )
            await conn.execute(
                """
                INSERT INTO rooms (id, place_id, name, description, created_at)
                VALUES ('cyber_bar', 'cyber_plaza', '霓虹酒吧', '异界酒吧', ?)
                """,
                (now,),
            )
            await conn.execute(
                """
                INSERT INTO directed_scenes
                  (scene_id, world_id, initiator_id, target_id, transport, directive, status, created_at, updated_at)
                VALUES
                  ('scene_cyber', 'cyber_world', 'char_a', 'char_b', 'phone', '异界联络', 'completed', ?, ?),
                  ('scene_tide', 'tide_town', 'char_a', 'char_b', 'phone', '小镇联络', 'completed', ?, ?)
                """,
                (now, now, now, now),
            )

        wb_seen_contents: list[str] = []
        mem_seen_queries: list[str] = []

        class _SpyWorldbook:
            async def evaluate(self, hist_rows: list[dict[str, Any]], **_kwargs: Any) -> Any:
                wb_seen_contents.extend(str(m.get("content") or "") for m in hist_rows)
                return type(
                    "_WBRes",
                    (),
                    {
                        "matched_entries": [],
                        "dropped_items": [],
                        "static_text": "",
                        "dynamic_text": "",
                    },
                )()

        class _SpyMemory:
            async def recall(self, _cid: str, latest_text: str, **_kwargs: Any) -> Any:
                mem_seen_queries.append(latest_text)
                return type(
                    "_MemRes",
                    (),
                    {
                        "route_layer": "direct",
                        "recalled": [],
                        "recalled_ids": [],
                        "blocked_candidates": [],
                        "degraded_to_fts": False,
                        "should_curate": False,
                        "core_cards": [],
                        "core_cards_text": "",
                        "memory_briefing_text": "",
                        "relevant_memories_text": "",
                    },
                )()

        composer = PromptComposer(
            db=db,
            settings=settings,
            timeline_service=timeline,
            worldbook_engine=_SpyWorldbook(),
            memory_retriever=_SpyMemory(),
        )

        caller_history = [
            # 1. Cross-world room message -> MUST be excluded
            {
                "id": 1001,
                "seq": 1001,
                "channel": "in_person",
                "room_key": "room:cyber_bar",
                "room_id": "cyber_bar",
                "sender_type": "user",
                "sender_id": "user",
                "visible_char_ids": ["char_a"],
                "content": "CYBER_ROOM_SECRET_1001",
                "attachments": [],
                "created_at": now,
            },
            # 2. Orphan deleted room without metadata.world_id -> MUST be fail-closed excluded
            {
                "id": 1002,
                "seq": 1002,
                "channel": "in_person",
                "room_key": "room:deleted_ghost_room",
                "room_id": None,
                "sender_type": "user",
                "sender_id": "user",
                "visible_char_ids": ["char_a"],
                "content": "ORPHAN_ROOM_SECRET_1002",
                "attachments": [],
                "created_at": now,
            },
            # 3. Deleted room WITH immutable active-world metadata.world_id -> MUST be preserved
            {
                "id": 1003,
                "seq": 1003,
                "channel": "in_person",
                "room_key": "room:deleted_tide_room",
                "room_id": None,
                "sender_type": "user",
                "sender_id": "user",
                "visible_char_ids": ["char_a"],
                "content": "TIDE_ARCHIVED_ROOM_KEEP_1003",
                "metadata": {"world_id": "tide_town"},
                "attachments": [],
                "created_at": now,
            },
            # 4. Cross-world directed_scene_id -> MUST be excluded
            {
                "id": 1004,
                "seq": 1004,
                "channel": "phone",
                "room_key": "phone:peer:scene_cyber",
                "sender_type": "character",
                "sender_id": "char_b",
                "sender_name": "苏晚晴",
                "visible_char_ids": ["char_a", "char_b"],
                "content": "CYBER_SCENE_SECRET_1004",
                "metadata": {"directed_scene_id": "scene_cyber"},
                "attachments": [],
                "created_at": now,
            },
            # 4b. Cross-world phone:peer:{scene_id} even WITHOUT metadata -> MUST be excluded
            {
                "id": 1011,
                "seq": 1011,
                "channel": "phone",
                "room_key": "phone:peer:scene_cyber",
                "sender_type": "character",
                "sender_id": "char_b",
                "sender_name": "苏晚晴",
                "visible_char_ids": ["char_a", "char_b"],
                "content": "CYBER_PEER_NO_META_SECRET_1011",
                "attachments": [],
                "created_at": now,
            },
            # 5. Orphan deleted directed_scene_id without metadata.world_id -> MUST be excluded
            {
                "id": 1005,
                "seq": 1005,
                "channel": "phone",
                "room_key": "phone:peer:scene_deleted_ghost",
                "sender_type": "character",
                "sender_id": "char_b",
                "sender_name": "苏晚晴",
                "visible_char_ids": ["char_a", "char_b"],
                "content": "ORPHAN_SCENE_SECRET_1005",
                "metadata": {"directed_scene_id": "scene_deleted_ghost"},
                "attachments": [],
                "created_at": now,
            },
            # 6. Active-world directed_scene_id -> MUST be preserved
            {
                "id": 1006,
                "seq": 1006,
                "channel": "phone",
                "room_key": "phone:peer:scene_tide",
                "sender_type": "character",
                "sender_id": "char_b",
                "sender_name": "苏晚晴",
                "visible_char_ids": ["char_a", "char_b"],
                "content": "TIDE_SCENE_KEEP_1006",
                "metadata": {"directed_scene_id": "scene_tide"},
                "attachments": [],
                "created_at": now,
            },
            # 7. Shared phone DM explicitly tagged with another world's metadata.world_id -> MUST be excluded
            {
                "id": 1007,
                "seq": 1007,
                "channel": "phone",
                "room_key": "phone:dm:char_a",
                "sender_type": "user",
                "sender_id": "user",
                "visible_char_ids": ["char_a"],
                "content": "CYBER_META_DM_SECRET_1007",
                "metadata": {"world_id": "cyber_world"},
                "attachments": [],
                "created_at": now,
            },
            # 8. Ordinary shared phone DM without world tags -> MUST be preserved
            {
                "id": 1008,
                "seq": 1008,
                "channel": "phone",
                "room_key": "phone:dm:char_a",
                "sender_type": "user",
                "sender_id": "user",
                "visible_char_ids": ["char_a"],
                "content": "SHARED_PHONE_DM_KEEP_1008",
                "attachments": [],
                "created_at": now,
            },
            # 9. Ordinary shared phone group without world tags -> MUST be preserved
            {
                "id": 1009,
                "seq": 1009,
                "channel": "phone",
                "room_key": "phone:group",
                "sender_type": "user",
                "sender_id": "user",
                "visible_char_ids": ["char_a"],
                "content": "SHARED_PHONE_GROUP_KEEP_1009",
                "attachments": [],
                "created_at": now,
            },
            # 10. Trailing cross-world user turn (must NOT become latest_user_text for memory recall!)
            {
                "id": 1010,
                "seq": 1010,
                "channel": "in_person",
                "room_key": "room:cyber_bar",
                "room_id": "cyber_bar",
                "sender_type": "user",
                "sender_id": "user",
                "visible_char_ids": ["char_a"],
                "content": "CYBER_LATEST_POLLUTION_1010",
                "attachments": [],
                "created_at": now,
            },
        ]

        with caplog.at_level(logging.INFO):
            composed = await composer.build(
                character_id="char_a",
                channel="phone",
                room_key="phone:dm:char_a",
                history_messages=caller_history,
            )

        rendered_all = "\n".join(_extract_message_text(m) for m in composed.messages)
        for forbidden in (
            "CYBER_ROOM_SECRET_1001",
            "ORPHAN_ROOM_SECRET_1002",
            "CYBER_SCENE_SECRET_1004",
            "CYBER_PEER_NO_META_SECRET_1011",
            "ORPHAN_SCENE_SECRET_1005",
            "CYBER_META_DM_SECRET_1007",
            "CYBER_LATEST_POLLUTION_1010",
        ):
            assert forbidden not in rendered_all
            assert all(forbidden not in txt for txt in wb_seen_contents)

        for expected in (
            "TIDE_ARCHIVED_ROOM_KEEP_1003",
            "TIDE_SCENE_KEEP_1006",
            "SHARED_PHONE_DM_KEEP_1008",
            "SHARED_PHONE_GROUP_KEEP_1009",
        ):
            assert expected in rendered_all
            assert any(expected in txt for txt in wb_seen_contents)

        assert mem_seen_queries == ["SHARED_PHONE_GROUP_KEEP_1009"]
        assert any(
            "orphan room message" in rec.message and "deleted_ghost_room" in rec.message
            for rec in caplog.records
        )
        assert any(
            "orphan directed_scene:scene_deleted_ghost" in rec.message
            for rec in caplog.records
        )
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 15. Codex R2 P2-R2-01: Budget accounting includes wire normalization `\n---\n`
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_p2_r2_01_budget_accounts_for_wire_normalization_turn_separators(
    tmp_path: Path,
) -> None:
    def _independent_openai_wire_tokens(
        norm_messages: list[dict[str, Any]],
        *,
        vision_tokens: int,
    ) -> int:
        sys_text = ""
        msg_chunks: list[str] = []
        for m in norm_messages:
            role = m.get("role")
            content = m.get("content")
            if role == "system" and isinstance(content, str):
                sys_text = content
                continue
            if isinstance(content, str):
                if content:
                    msg_chunks.append(content)
            elif isinstance(content, list):
                for part in content:
                    if (
                        isinstance(part, dict)
                        and part.get("type") in ("text", "input_text", "output_text")
                        and str(part.get("text") or "")
                    ):
                        msg_chunks.append(str(part["text"]))
        msg_tokens = estimate_tokens("\n".join(msg_chunks)) if msg_chunks else 0
        return estimate_tokens(sys_text) + msg_tokens + vision_tokens

    def _independent_gemini_wire_tokens(
        system_prompt: str,
        gemini_contents: list[dict[str, Any]],
        *,
        vision_tokens: int,
    ) -> int:
        turn_texts: list[str] = []
        for c in gemini_contents:
            parts = c.get("parts") or []
            joined = "".join(str(p.get("text") or "") for p in parts if isinstance(p, dict) and "text" in p)
            if joined:
                turn_texts.append(joined)
        msg_tokens = estimate_tokens("\n".join(turn_texts)) if turn_texts else 0
        return estimate_tokens(system_prompt) + msg_tokens + vision_tokens

    env = await _init_env(tmp_path)
    db: Database = env["db"]
    settings: Settings = env["settings"]
    composer: PromptComposer = env["composer"]

    try:
        now = utc_now_iso()
        # 40 adjacent cross-room user turns (kept as separate messages by composer because room_key alternates,
        # then merged with `\n---\n` by OpenAI/Gemini wire normalizers!) + 10 adjacent assistant turns.
        cross_room_history: list[dict[str, Any]] = []
        rooms_cycle = ("phone:dm:char_a", "phone:group", "room:home_living")
        for idx in range(40):
            rk = rooms_cycle[idx % len(rooms_cycle)]
            is_room = rk.startswith("room:")
            cross_room_history.append(
                {
                    "id": 2000 + idx,
                    "seq": 2000 + idx,
                    "channel": "in_person" if is_room else "phone",
                    "room_key": rk,
                    "room_id": "home_living" if is_room else None,
                    "place_name": "主角的家" if is_room else None,
                    "room_name": "客厅" if is_room else None,
                    "sender_type": "user",
                    "sender_id": "user",
                    "visible_char_ids": ["char_a"],
                    "content": f"跨房间连续消息第{idx:02d}条：海风和灯塔的日常记录。",
                    "attachments": [],
                    "created_at": now,
                }
            )
        for idx in range(10):
            cross_room_history.append(
                {
                    "id": 2100 + idx,
                    "seq": 2100 + idx,
                    "channel": "phone",
                    "room_key": "phone:dm:char_a",
                    "sender_type": "character",
                    "sender_id": "char_a",
                    "visible_char_ids": ["char_a"],
                    "content": f"角色连发气泡第{idx:02d}条：好的我记下啦！",
                    "attachments": [],
                    "created_at": now,
                }
            )
        # Final user turn with a compact image + another cross-room user turn to cover list+str wire merge too
        tiny_att = validate_and_save_upload(settings, "wire_tiny.png", _make_minimal_png())
        cross_room_history.append(
            {
                "id": 2200,
                "seq": 2200,
                "channel": "phone",
                "room_key": "phone:dm:char_a",
                "sender_type": "user",
                "sender_id": "user",
                "visible_char_ids": ["char_a"],
                "content": "附一张小图给你看看",
                "attachments": [tiny_att],
                "created_at": now,
            }
        )
        cross_room_history.append(
            {
                "id": 2201,
                "seq": 2201,
                "channel": "phone",
                "room_key": "phone:group",
                "sender_type": "user",
                "sender_id": "user",
                "visible_char_ids": ["char_a"],
                "content": "群里顺手补充一句最新消息",
                "attachments": [],
                "created_at": now,
            }
        )

        # A. Unbounded measurement matches post-wire OpenAI Chat, OpenAI Responses, and Gemini estimates
        await db.set_config("context_max_input_tokens", 0)
        unbounded = await composer.build(
            character_id="char_a",
            channel="phone",
            room_key="phone:dm:char_a",
            history_messages=cross_room_history,
        )
        assert len(unbounded.messages) > 40, "Expected many unmerged cross-room/assistant turns before wire norm"
        unbounded_vis = int(unbounded.manifest["vision"]["vision_estimated_tokens"])
        oa_chat_unbounded = _normalize_openai_chat_messages(unbounded.system_prompt, unbounded.messages)
        oa_resp_unbounded = _normalize_openai_responses_input(unbounded.messages)
        gem_unbounded = _normalize_gemini_contents(unbounded.messages)

        assert (
            _independent_openai_wire_tokens(oa_chat_unbounded, vision_tokens=unbounded_vis)
            == unbounded.manifest["estimated_tokens"]
        )
        assert (
            _independent_openai_wire_tokens(
                [{"role": "system", "content": unbounded.system_prompt}, *oa_resp_unbounded],
                vision_tokens=unbounded_vis,
            )
            == unbounded.manifest["estimated_tokens"]
        )
        assert (
            _independent_gemini_wire_tokens(
                unbounded.system_prompt,
                gem_unbounded,
                vision_tokens=unbounded_vis,
            )
            <= unbounded.manifest["estimated_tokens"]
        )

        # B. Tight budget right below unbounded (and at a tighter mid-cap):
        #    every accepted prompt MUST stay <= context_max_input_tokens even AFTER wire normalization!
        for tight_budget in (
            unbounded.manifest["estimated_tokens"] - 1,
            unbounded.manifest["estimated_tokens"] - 250,
        ):
            await db.set_config("context_max_input_tokens", tight_budget)
            bounded = await composer.build(
                character_id="char_a",
                channel="phone",
                room_key="phone:dm:char_a",
                history_messages=cross_room_history,
            )
            assert bounded.manifest["context_budget"]["budget_exceeded"] is False
            assert bounded.manifest["estimated_tokens"] <= tight_budget

            vis_tok = int(bounded.manifest["vision"]["vision_estimated_tokens"])
            oa_chat = _normalize_openai_chat_messages(bounded.system_prompt, bounded.messages)
            oa_resp = _normalize_openai_responses_input(bounded.messages)
            gem_contents = _normalize_gemini_contents(bounded.messages)

            oa_chat_tokens = _independent_openai_wire_tokens(oa_chat, vision_tokens=vis_tok)
            oa_resp_tokens = _independent_openai_wire_tokens(
                [{"role": "system", "content": bounded.system_prompt}, *oa_resp],
                vision_tokens=vis_tok,
            )
            gem_tokens = _independent_gemini_wire_tokens(
                bounded.system_prompt,
                gem_contents,
                vision_tokens=vis_tok,
            )
            assert oa_chat_tokens <= tight_budget, (
                f"OpenAI chat wire tokens ({oa_chat_tokens}) exceeded budget ({tight_budget})"
            )
            assert oa_resp_tokens <= tight_budget, (
                f"OpenAI responses wire tokens ({oa_resp_tokens}) exceeded budget ({tight_budget})"
            )
            assert gem_tokens <= tight_budget, (
                f"Gemini wire tokens ({gem_tokens}) exceeded budget ({tight_budget})"
            )
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 16. Codex R2 P2-R2-02: Truncated IEND CRC (1~4 missing bytes) & corrupt CRC rejected
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_p2_r2_02_tiny_png_truncated_iend_crc_and_trailing_garbage_rejected(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from app.chat.vision_preprocess import preprocess_image_for_llm_async

    valid_tiny_png = _make_minimal_png((34, 88, 144))
    proc_valid = await preprocess_image_for_llm_async(valid_tiny_png, "image/png")
    assert _should_keep_tiny_original_png(valid_tiny_png, proc_valid) is True

    # Missing 1, 2, 3, or 4 bytes of the trailing IEND CRC MUST all be rejected!
    for cut in (1, 2, 3, 4):
        trunc_bytes = valid_tiny_png[:-cut]
        proc_trunc = await preprocess_image_for_llm_async(trunc_bytes, "image/png")
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            assert _should_keep_tiny_original_png(trunc_bytes, proc_trunc) is False, (
                f"PNG missing {cut} byte(s) of IEND CRC must NOT pass through raw!"
            )
        assert any("chunk" in rec.message.lower() or "verify" in rec.message.lower() for rec in caplog.records)

    # Corrupted 1 bit in IEND CRC MUST be rejected
    bad_iend_crc = valid_tiny_png[:-1] + bytes([valid_tiny_png[-1] ^ 0x01])
    proc_bad_crc = await preprocess_image_for_llm_async(bad_iend_crc, "image/png")
    assert _should_keep_tiny_original_png(bad_iend_crc, proc_bad_crc) is False

    # Trailing garbage bytes after valid IEND MUST be rejected
    trailing_junk = valid_tiny_png + b"TRAILING"
    proc_junk = await preprocess_image_for_llm_async(trailing_junk, "image/png")
    assert _should_keep_tiny_original_png(trailing_junk, proc_junk) is False

    # End-to-end PromptComposer.build() with a PNG missing 2 bytes of IEND CRC
    # (Pillow Image.verify() alone lets this slip through, so strict chunk validation MUST catch it)
    env = await _init_env(tmp_path)
    db: Database = env["db"]
    settings: Settings = env["settings"]
    timeline: TimelineService = env["timeline"]
    composer: PromptComposer = env["composer"]

    try:
        missing_2b_crc_png = valid_tiny_png[:-2]
        att = validate_and_save_upload(settings, "missing_2b_crc.png", missing_2b_crc_png)
        await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="看看这张少了2字节IEND CRC的小PNG",
            attachments=[att],
        )
        composed = await composer.build(
            character_id="char_a",
            channel="phone",
            room_key="phone:dm:char_a",
        )
        urls = _collect_image_urls(composed.messages)
        if urls:
            assert not urls[0].startswith("data:image/png;base64,")
            decoded = base64.b64decode(urls[0].split(",", 1)[1])
            assert decoded != missing_2b_crc_png
            with Image.open(io.BytesIO(decoded)) as verified_img:
                verified_img.verify()
        else:
            assert "[图片无法解析]" in _extract_message_text(composed.messages[-1])
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 17. Codex R3 P1-R3-01: Nested reply_to world provenance validation (in-window,
#     out-of-window, deleted directed_scene, timeline + caller-supplied + current)
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_p1_r3_01_shared_dm_reply_to_cross_world_directed_report_stripped(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    env = await _init_env(tmp_path)
    db: Database = env["db"]
    settings: Settings = env["settings"]
    timeline: TimelineService = env["timeline"]
    composer: PromptComposer = env["composer"]

    try:
        now = utc_now_iso()
        wb_created_at = "2026-06-01T00:00:00Z"
        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT OR IGNORE INTO characters
                  (id, name, aliases_json, short_bio, persona_text, sort_order, enabled, created_at, updated_at)
                VALUES
                  ('char_b', '苏晚晴', '[]', '室友', '你是苏晚晴', 1, 1, ?, ?)
                """,
                (now, now),
            )
            await conn.execute(
                """
                INSERT INTO worlds (id, name, badge_char, subtitle, created_at, updated_at)
                VALUES ('world_b', '星海学园', '星', '另一个世界', ?, ?)
                """,
                (wb_created_at, wb_created_at),
            )
            await conn.execute(
                """
                INSERT INTO town_places (id, name, description, world_id, created_at)
                VALUES ('wb_campus', '星海广场', '学园广场', 'world_b', ?)
                """,
                (wb_created_at,),
            )
            await conn.execute(
                """
                INSERT INTO rooms (id, place_id, name, description, created_at)
                VALUES ('wb_study', 'wb_campus', '自习室', '安静自习室', ?)
                """,
                (wb_created_at,),
            )
            await conn.execute(
                """
                INSERT INTO directed_scenes
                  (scene_id, world_id, initiator_id, target_id, transport, directive, status, created_at, updated_at)
                VALUES
                  ('scene_wa_live', 'tide_town', 'char_a', 'char_b', 'phone', '世界A联络', 'completed', ?, ?),
                  ('scene_wa_deleted', 'tide_town', 'char_a', 'char_b', 'phone', '世界A已删场景', 'completed', ?, ?)
                """,
                (now, now, now, now),
            )

        att_pic = validate_and_save_upload(settings, "report_secret.png", _make_minimal_png((90, 120, 180)))
        atts_json = json.dumps([att_pic], ensure_ascii=False)

        async def _insert_raw_dm(
            *,
            sender_type: str,
            sender_id: str,
            content: str,
            attachments_json: str = "[]",
            metadata_json: str | None = None,
            reply_to_message_id: int | None = None,
        ) -> tuple[int, int]:
            async with db.write_transaction() as conn:
                seq = await db.next_timeline_seq(conn)
                cur = await conn.execute(
                    """
                    INSERT INTO timeline_messages (
                      seq, channel, room_key, room_id, sender_type, sender_id,
                      visible_char_ids_json, content, attachments_json,
                      reply_to_message_id, metadata_json, created_at
                    )
                    VALUES (?, 'phone', 'phone:dm:char_a', NULL, ?, ?, '["char_a"]', ?, ?, ?, ?, ?)
                    """,
                    (
                        seq,
                        sender_type,
                        sender_id,
                        content,
                        attachments_json,
                        reply_to_message_id,
                        metadata_json,
                        now,
                    ),
                )
                return int(cur.lastrowid), int(seq)

        # 1. Target OUT OF WINDOW: World A directed report with image (placed before window anchor)
        out_target_id, _ = await _insert_raw_dm(
            sender_type="character",
            sender_id="char_a",
            content="WORLD_A_REPORT_OUT_WINDOW_SECRET",
            attachments_json=atts_json,
            metadata_json=json.dumps(
                {
                    "directed_scene_id": "scene_wa_live",
                    "directed_report": True,
                    "world_id": "tide_town",
                },
                ensure_ascii=False,
            ),
        )

        # Anchor starts AFTER out_target_id so out_target_id is strictly outside the history window!
        anchor_msg_id, anchor_seq = await _insert_raw_dm(
            sender_type="user",
            sender_id="user",
            content="SHARED_DM_WINDOW_START_ANCHOR",
        )
        assert anchor_msg_id > 0

        # 2. Target IN WINDOW: World A directed report WITHOUT metadata.world_id (only directed_scene_id) + image
        in_target_id, _ = await _insert_raw_dm(
            sender_type="character",
            sender_id="char_a",
            content="WORLD_A_REPORT_IN_WINDOW_SECRET",
            attachments_json=atts_json,
            metadata_json=json.dumps(
                {"directed_scene_id": "scene_wa_live", "directed_report": True},
                ensure_ascii=False,
            ),
        )

        # 3. Target DELETED SCENE: World A directed report without metadata.world_id whose scene will be deleted + image
        del_target_id, _ = await _insert_raw_dm(
            sender_type="character",
            sender_id="char_a",
            content="WORLD_A_REPORT_DELETED_SCENE_SECRET",
            attachments_json=atts_json,
            metadata_json=json.dumps(
                {"directed_scene_id": "scene_wa_deleted", "directed_report": True},
                ensure_ascii=False,
            ),
        )

        # 4. Legitimate ordinary shared phone DM target with image (must remain quoted in World B)
        shared_target_id, _ = await _insert_raw_dm(
            sender_type="character",
            sender_id="char_a",
            content="SHARED_DM_LEGIT_QUOTABLE_TARGET",
            attachments_json=atts_json,
            metadata_json=None,
        )

        # Delete scene_wa_deleted so del_target_id is now an orphan directed_scene report
        await db.execute_write(
            "DELETE FROM directed_scenes WHERE scene_id = 'scene_wa_deleted'"
        )

        # Shared DM replies referencing each of the 4 targets (outer messages are ordinary shared DMs)
        await _insert_raw_dm(
            sender_type="user",
            sender_id="user",
            content="USER_REPLY_TO_OUT_WINDOW",
            reply_to_message_id=out_target_id,
        )
        await _insert_raw_dm(
            sender_type="user",
            sender_id="user",
            content="USER_REPLY_TO_IN_WINDOW",
            reply_to_message_id=in_target_id,
        )
        await _insert_raw_dm(
            sender_type="user",
            sender_id="user",
            content="USER_REPLY_TO_DELETED_SCENE",
            reply_to_message_id=del_target_id,
        )
        await _insert_raw_dm(
            sender_type="user",
            sender_id="user",
            content="USER_REPLY_TO_LEGIT_SHARED",
            reply_to_message_id=shared_target_id,
        )

        # Lock window anchor so out_target_id is strictly outside the loaded history window
        await timeline._set_window_anchor("char_a", anchor_seq)

        # Sanity in World A (tide_town): in-window & out-of-window World A quotes are allowed,
        # while orphan deleted directed_scene without metadata.world_id is ALREADY fail-closed blocked.
        in_wa = await composer.build(
            character_id="char_a",
            channel="phone",
            room_key="phone:dm:char_a",
            dry_run=True,
        )
        wa_static, _ = split_system_like_aether_8320(in_wa.system_prompt)
        wa_text = "\n".join(_extract_message_text(m) for m in in_wa.messages)
        assert "WORLD_A_REPORT_IN_WINDOW_SECRET" in wa_text
        assert "WORLD_A_REPORT_OUT_WINDOW_SECRET" in wa_text
        assert "WORLD_A_REPORT_DELETED_SCENE_SECRET" not in wa_text

        # Switch active world to World B -> ALL 3 World A quotes (in-window, out-of-window, deleted-scene)
        # MUST be completely stripped (both excerpt AND `[含图片]`), while shared DM target survives!
        await db.set_config("active_world_id", "world_b")

        # Path A: TimelineService DB history path
        caplog.clear()
        with caplog.at_level(logging.INFO):
            wb_timeline = await composer.build(
                character_id="char_a",
                channel="phone",
                room_key="phone:dm:char_a",
                dry_run=True,
            )
        wb_static, _ = split_system_like_aether_8320(wb_timeline.system_prompt)
        assert wb_static == wa_static, "reply_to world filtering must never mutate static_prefix"
        wb_tl_text = "\n".join(_extract_message_text(m) for m in wb_timeline.messages)

        for secret in (
            "WORLD_A_REPORT_IN_WINDOW_SECRET",
            "WORLD_A_REPORT_OUT_WINDOW_SECRET",
            "WORLD_A_REPORT_DELETED_SCENE_SECRET",
        ):
            assert secret not in wb_tl_text
            assert secret not in wb_timeline.system_prompt

        for outer_marker in (
            "USER_REPLY_TO_OUT_WINDOW",
            "USER_REPLY_TO_IN_WINDOW",
            "USER_REPLY_TO_DELETED_SCENE",
            "USER_REPLY_TO_LEGIT_SHARED",
        ):
            assert outer_marker in wb_tl_text

        # Only the legitimate shared DM quote renders `[回复 ...][含图片]`; zero `[含图片]` on World A quotes!
        assert wb_tl_text.count("[含图片]") == 1
        assert "[回复 林小雨「SHARED_DM_LEGIT_QUOTABLE_TARGET」][含图片]" in wb_tl_text
        assert wb_tl_text.count("[回复 ") == 1

        # Path B: Caller-supplied history_messages via timeline.list_messages (retains raw cross-world reply_to
        # dicts before PromptComposer.build(), directly exercising composer.py's own P1-R3-01 verification!)
        raw_unfiltered_dm = await timeline.list_messages(
            room_key="phone:dm:char_a",
            character_id="char_a",
            limit=50,
        )
        # Sanity: raw list_messages still carries the 3 World A reply_to dicts & has_attachments=True
        raw_by_content = {m["content"]: m for m in raw_unfiltered_dm}
        assert raw_by_content["USER_REPLY_TO_OUT_WINDOW"]["reply_to"]["id"] == out_target_id
        assert raw_by_content["USER_REPLY_TO_OUT_WINDOW"]["reply_to"]["has_attachments"] is True
        assert raw_by_content["USER_REPLY_TO_IN_WINDOW"]["reply_to"]["id"] == in_target_id
        assert raw_by_content["USER_REPLY_TO_DELETED_SCENE"]["reply_to"]["id"] == del_target_id

        # Also test a forged/missing DB reply_to target on caller-supplied message (fail-closed)
        caller_supplied = [
            *raw_unfiltered_dm,
            {
                "id": 888001,
                "seq": 888001,
                "channel": "phone",
                "room_key": "phone:dm:char_a",
                "sender_type": "user",
                "sender_id": "user",
                "visible_char_ids": ["char_a"],
                "content": "USER_REPLY_TO_NONEXISTENT_TARGET",
                "reply_to": {
                    "id": 999888,
                    "sender_name": "幽灵",
                    "excerpt": "FORGED_NONEXISTENT_TARGET_SECRET",
                    "has_attachments": True,
                    "attachment_count": 1,
                    "recalled": False,
                },
                "attachments": [],
                "created_at": now,
            },
        ]

        caplog.clear()
        with caplog.at_level(logging.INFO):
            wb_caller = await composer.build(
                character_id="char_a",
                channel="phone",
                room_key="phone:dm:char_a",
                history_messages=caller_supplied,
                dry_run=True,
            )
        wb_caller_text = "\n".join(_extract_message_text(m) for m in wb_caller.messages)
        for secret in (
            "WORLD_A_REPORT_IN_WINDOW_SECRET",
            "WORLD_A_REPORT_OUT_WINDOW_SECRET",
            "WORLD_A_REPORT_DELETED_SCENE_SECRET",
            "FORGED_NONEXISTENT_TARGET_SECRET",
        ):
            assert secret not in wb_caller_text
            assert secret not in wb_caller.system_prompt
        assert wb_caller_text.count("[含图片]") == 1
        assert wb_caller_text.count("[回复 ") == 1
        assert "[回复 林小雨「SHARED_DM_LEGIT_QUOTABLE_TARGET」][含图片]" in wb_caller_text
        assert "USER_REPLY_TO_NONEXISTENT_TARGET" in wb_caller_text
        assert any("Stripped blocked/cross-world reply_to" in rec.message for rec in caplog.records)
        # Ensure original caller-supplied dict was NOT mutated in-place
        assert raw_by_content["USER_REPLY_TO_OUT_WINDOW"]["reply_to"] is not None

        # Path C: current_user_message carrying a cross-world reply_to pointing to out-of-window World A report
        wb_current = await composer.build(
            character_id="char_a",
            channel="phone",
            room_key="phone:dm:char_a",
            history_messages=[],
            current_user_message={
                "id": 888002,
                "seq": 888002,
                "channel": "phone",
                "room_key": "phone:dm:char_a",
                "sender_type": "user",
                "sender_id": "user",
                "visible_char_ids": ["char_a"],
                "content": "CURRENT_TURN_QUOTING_WORLD_A",
                "reply_to": {
                    "id": out_target_id,
                    "sender_name": "林小雨",
                    "excerpt": "WORLD_A_REPORT_OUT_WINDOW_SECRET",
                    "has_attachments": True,
                    "attachment_count": 1,
                    "recalled": False,
                },
                "attachments": [],
                "created_at": now,
            },
            dry_run=True,
        )
        wb_current_text = "\n".join(_extract_message_text(m) for m in wb_current.messages)
        assert "CURRENT_TURN_QUOTING_WORLD_A" in wb_current_text
        assert "WORLD_A_REPORT_OUT_WINDOW_SECRET" not in wb_current_text
        assert "[含图片]" not in wb_current_text
        assert "[回复 " not in wb_current_text
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 18. Codex R3 P1-R3-02: `_render_unread_peer_dynamics` blocks cross-world &
#     orphan `room_id=NULL` backstage while preserving active-world backstage
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_p1_r3_02_unread_peer_dynamics_blocks_cross_world_and_orphan_backstage(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    env = await _init_env(tmp_path)
    db: Database = env["db"]
    composer: PromptComposer = env["composer"]

    try:
        now = utc_now_iso()
        wb_created_at = "2026-06-01T00:00:00Z"
        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT OR IGNORE INTO characters
                  (id, name, aliases_json, short_bio, persona_text, sort_order, enabled, created_at, updated_at)
                VALUES
                  ('char_b', '苏晚晴', '[]', '室友', '你是苏晚晴', 1, 1, ?, ?)
                """,
                (now, now),
            )
            await conn.execute(
                """
                INSERT INTO worlds (id, name, badge_char, subtitle, created_at, updated_at)
                VALUES ('world_b', '星海学园', '星', '另一个世界', ?, ?)
                """,
                (wb_created_at, wb_created_at),
            )
            # World A has an extra room `lobby` that will be deleted -> ON DELETE SET NULL on backstage msg
            await conn.execute(
                """
                INSERT INTO rooms (id, place_id, name, description, created_at)
                VALUES ('lobby', 'home', 'A世界大堂', '潮汐小镇大堂', ?)
                """,
                (now,),
            )
            # World B place & live room
            await conn.execute(
                """
                INSERT INTO town_places (id, name, description, world_id, created_at)
                VALUES ('wb_plaza', '星海广场', '星海广场描述', 'world_b', ?)
                """,
                (wb_created_at,),
            )
            await conn.execute(
                """
                INSERT INTO rooms (id, place_id, name, description, created_at)
                VALUES ('wb_terrace', 'wb_plaza', '观星露台', '安静的露台', ?)
                """,
                (wb_created_at,),
            )

        async def _insert_unread(
            *,
            channel: str,
            room_key: str,
            room_id: str | None,
            sender_id: str,
            content: str,
            metadata_json: str | None = None,
        ) -> int:
            async with db.write_transaction() as conn:
                seq = await db.next_timeline_seq(conn)
                cur = await conn.execute(
                    """
                    INSERT INTO timeline_messages (
                      seq, channel, room_key, room_id, sender_type, sender_id,
                      visible_char_ids_json, content, attachments_json,
                      metadata_json, created_at
                    )
                    VALUES (?, ?, ?, ?, 'character', ?, '["char_a", "char_b"]', ?, '[]', ?, ?)
                    """,
                    (seq, channel, room_key, room_id, sender_id, content, metadata_json, now),
                )
                return int(cur.lastrowid)

        # 1. World B legitimate live backstage message (written earlier to ALSO test pagination past >10 World A rows)
        await _insert_unread(
            channel="backstage",
            room_key="backstage:wb_terrace",
            room_id="wb_terrace",
            sender_id="char_b",
            content="WORLD_B_LIVE_BACKSTAGE_MUST_KEEP",
            metadata_json=None,
        )
        # 2. Legitimate shared phone group peer unread message
        await _insert_unread(
            channel="phone",
            room_key="phone:group",
            room_id=None,
            sender_id="char_b",
            content="SHARED_PHONE_GROUP_PEER_MUST_KEEP",
            metadata_json=None,
        )
        # 3. World A backstage in live World A room (home_living)
        await _insert_unread(
            channel="backstage",
            room_key="backstage:home_living",
            room_id="home_living",
            sender_id="char_b",
            content="WORLD_A_LIVE_ROOM_BACKSTAGE_SECRET",
            metadata_json=None,
        )
        # 4. World A backstage in `lobby` (will become room_id=NULL after deleting World A's `lobby`)
        orphan_bs_id = await _insert_unread(
            channel="backstage",
            room_key="backstage:lobby",
            room_id="lobby",
            sender_id="char_b",
            content="WORLD_A_ORPHAN_NULL_ROOM_BACKSTAGE_SECRET",
            metadata_json=None,
        )
        # 5. World A backstage with immutable world_id on deleted room
        await _insert_unread(
            channel="backstage",
            room_key="backstage:wa_gone",
            room_id=None,
            sender_id="char_b",
            content="WORLD_A_TAGGED_BACKSTAGE_SECRET",
            metadata_json=json.dumps({"world_id": "tide_town"}, ensure_ascii=False),
        )
        # 6. Stale World B backstage from an older incarnation (mismatched world_created_at)
        await _insert_unread(
            channel="backstage",
            room_key="backstage:wb_old_incarnation",
            room_id=None,
            sender_id="char_b",
            content="STALE_WORLD_B_CREATED_AT_BACKSTAGE_SECRET",
            metadata_json=json.dumps(
                {"world_id": "world_b", "world_created_at": "2020-01-01T00:00:00Z"},
                ensure_ascii=False,
            ),
        )
        # 7. Flood 12 newer World A backstage messages so naive `LIMIT 10` before filtering would starve World B
        for idx in range(12):
            await _insert_unread(
                channel="backstage",
                room_key="backstage:home_living",
                room_id="home_living",
                sender_id="char_b",
                content=f"WORLD_A_FLOOD_BACKSTAGE_SECRET_{idx}",
                metadata_json=None,
            )

        # Delete World A's `lobby` room -> verify ON DELETE SET NULL made `orphan_bs_id.room_id IS NULL`
        await db.execute_write("DELETE FROM rooms WHERE id = 'lobby'")
        orphan_row = await db.fetchone(
            "SELECT room_id, room_key FROM timeline_messages WHERE id = ?",
            (orphan_bs_id,),
        )
        assert orphan_row is not None
        assert orphan_row["room_id"] is None
        assert orphan_row["room_key"] == "backstage:lobby"

        # Recreate same-ID room `lobby` inside World B to prove `backstage:lobby` slug MUST NOT resurrect orphan!
        await db.execute_write(
            """
            INSERT INTO rooms (id, place_id, name, description, created_at)
            VALUES ('lobby', 'wb_plaza', 'B世界新大堂', '重建的同名大堂', ?)
            """,
            (wb_created_at,),
        )

        # Switch to World B and build prompt
        await db.set_config("active_world_id", "world_b")
        caplog.clear()
        with caplog.at_level(logging.INFO):
            composed = await composer.build(
                character_id="char_a",
                channel="phone",
                room_key="phone:group",
                dry_run=True,
            )

        static_prefix, live_blocks = split_system_like_aether_8320(composed.system_prompt)
        current_state_blocks = [b for b in live_blocks if b.startswith("<current_state>")]
        assert len(current_state_blocks) == 1
        current_state_text = current_state_blocks[0]

        for forbidden in (
            "WORLD_A_LIVE_ROOM_BACKSTAGE_SECRET",
            "WORLD_A_ORPHAN_NULL_ROOM_BACKSTAGE_SECRET",
            "WORLD_A_TAGGED_BACKSTAGE_SECRET",
            "STALE_WORLD_B_CREATED_AT_BACKSTAGE_SECRET",
            "WORLD_A_FLOOD_BACKSTAGE_SECRET_0",
            "WORLD_A_FLOOD_BACKSTAGE_SECRET_11",
        ):
            assert forbidden not in composed.system_prompt

        assert "WORLD_B_LIVE_BACKSTAGE_MUST_KEEP" in current_state_text
        assert "SHARED_PHONE_GROUP_PEER_MUST_KEEP" in current_state_text
        assert "WORLD_B_LIVE_BACKSTAGE_MUST_KEEP" not in static_prefix
        assert any(
            "Excluded cross-world/orphan unread peer dynamic" in rec.message
            and "orphan_null_room_id" in rec.message
            for rec in caplog.records
        )
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 19. Codex R3 P1-R3-03: Caller-supplied history NEVER resurrects `room_id IS NULL`
#     orphan `room:lobby` when another world recreates a room with the same slug
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_p1_r3_03_caller_supplied_history_blocks_null_room_id_orphan_on_recreated_slug(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    env = await _init_env(tmp_path)
    db: Database = env["db"]
    timeline: TimelineService = env["timeline"]
    composer: PromptComposer = env["composer"]

    try:
        now = utc_now_iso()
        wb_created_at = "2026-06-01T00:00:00Z"
        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO worlds (id, name, badge_char, subtitle, created_at, updated_at)
                VALUES ('world_b', '星海学园', '星', '另一个世界', ?, ?)
                """,
                (wb_created_at, wb_created_at),
            )
            # World A creates room `lobby`
            await conn.execute(
                """
                INSERT INTO rooms (id, place_id, name, description, created_at)
                VALUES ('lobby', 'home', 'A世界旧大堂', '旧世界大堂', ?)
                """,
                (now,),
            )
            # Legacy World A message in `room:lobby` WITHOUT `metadata.world_id`
            seq_orphan = await db.next_timeline_seq(conn)
            cur = await conn.execute(
                """
                INSERT INTO timeline_messages (
                  seq, channel, room_key, room_id, sender_type, sender_id,
                  visible_char_ids_json, content, attachments_json,
                  metadata_json, created_at
                )
                VALUES (?, 'in_person', 'room:lobby', 'lobby', 'user', 'user',
                        '["char_a"]', 'WORLD_A_LEGACY_LOBBY_ORPHAN_SECRET', '[]', NULL, ?)
                """,
                (seq_orphan, now),
            )
            orphan_msg_id = int(cur.lastrowid)

        # Delete World A's `lobby` room -> ON DELETE SET NULL clears `room_id` while `room_key='room:lobby'` remains!
        await db.execute_write("DELETE FROM rooms WHERE id = 'lobby'")
        orphan_check = await db.fetchone(
            "SELECT id, room_id, room_key, metadata_json FROM timeline_messages WHERE id = ?",
            (orphan_msg_id,),
        )
        assert orphan_check is not None
        assert orphan_check["room_id"] is None
        assert orphan_check["room_key"] == "room:lobby"
        assert orphan_check["metadata_json"] is None

        # World B creates a brand-new room reusing the exact same `id='lobby'`
        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO town_places (id, name, description, world_id, created_at)
                VALUES ('wb_hotel', '星海旅馆', '星海旅馆描述', 'world_b', ?)
                """,
                (wb_created_at,),
            )
            await conn.execute(
                """
                INSERT INTO rooms (id, place_id, name, description, created_at)
                VALUES ('lobby', 'wb_hotel', 'B世界新大堂', '新世界大堂', ?)
                """,
                (wb_created_at,),
            )

        # Switch active world to World B and write one genuine World B message in the new `lobby`
        await db.set_config("active_world_id", "world_b")
        legit_wb_msg = await timeline.append_message(
            channel="in_person",
            room_key="room:lobby",
            room_id="lobby",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="WORLD_B_NEW_LOBBY_LEGIT_MESSAGE",
        )
        assert legit_wb_msg["room_id"] == "lobby"

        # Case A: Caller passes raw DB rows from `timeline.list_messages(...)`
        db_list_rows = await timeline.list_messages(character_id="char_a", limit=50)
        assert any(
            m["id"] == orphan_msg_id and m["room_id"] is None and m["room_key"] == "room:lobby"
            for m in db_list_rows
        )

        # Case B: Combine real DB rows + stale snapshot spoofing `room_id='lobby'` for orphan_msg_id +
        # synthetic caller-supplied rows (null room_id, omitted room_id, backstage null room_id,
        # mismatched world_created_at, and valid matching world_created_at)
        stale_spoof_row = {
            "id": orphan_msg_id,
            "seq": seq_orphan,
            "channel": "in_person",
            "room_key": "room:lobby",
            "room_id": "lobby",  # stale snapshot claiming room_id='lobby' while DB row has NULL!
            "sender_type": "user",
            "sender_id": "user",
            "visible_char_ids": ["char_a"],
            "content": "STALE_SNAPSHOT_SPOOFED_LOBBY_SECRET",
            "attachments": [],
            "created_at": now,
        }
        caller_history = [
            *db_list_rows,
            stale_spoof_row,
            {
                "id": 91001,
                "seq": 91001,
                "channel": "in_person",
                "room_key": "room:lobby",
                "room_id": None,
                "sender_type": "user",
                "sender_id": "user",
                "visible_char_ids": ["char_a"],
                "content": "SYNTH_NULL_ROOM_ID_LOBBY_SECRET",
                "attachments": [],
                "created_at": now,
            },
            {
                "id": 91002,
                "seq": 91002,
                "channel": "in_person",
                "room_key": "room:lobby",
                # room_id key omitted entirely -> MUST still fail-closed instead of resolving slug!
                "sender_type": "user",
                "sender_id": "user",
                "visible_char_ids": ["char_a"],
                "content": "SYNTH_OMITTED_ROOM_ID_LOBBY_SECRET",
                "attachments": [],
                "created_at": now,
            },
            {
                "id": 91003,
                "seq": 91003,
                "channel": "backstage",
                "room_key": "backstage:lobby",
                "room_id": None,
                "sender_type": "character",
                "sender_id": "char_a",
                "visible_char_ids": ["char_a"],
                "content": "SYNTH_BACKSTAGE_NULL_ROOM_ID_LOBBY_SECRET",
                "attachments": [],
                "created_at": now,
            },
            {
                "id": 91004,
                "seq": 91004,
                "channel": "in_person",
                "room_key": "room:lobby",
                "room_id": None,
                "metadata": {
                    "world_id": "world_b",
                    "world_created_at": "2020-01-01T00:00:00Z",
                },
                "sender_type": "user",
                "sender_id": "user",
                "visible_char_ids": ["char_a"],
                "content": "SYNTH_MISMATCHED_WORLD_CREATED_AT_SECRET",
                "attachments": [],
                "created_at": now,
            },
            {
                "id": 91005,
                "seq": 91005,
                "channel": "in_person",
                "room_key": "room:archived_wb_room",
                "room_id": None,
                "metadata": {
                    "world_id": "world_b",
                    "world_created_at": wb_created_at,
                },
                "sender_type": "user",
                "sender_id": "user",
                "visible_char_ids": ["char_a"],
                "content": "SYNTH_MATCHING_WORLD_CREATED_AT_KEEP",
                "attachments": [],
                "created_at": now,
            },
        ]

        caplog.clear()
        with caplog.at_level(logging.INFO):
            composed = await composer.build(
                character_id="char_a",
                channel="in_person",
                room_id="lobby",
                room_key="room:lobby",
                history_messages=caller_history,
                dry_run=True,
            )

        rendered = "\n".join(_extract_message_text(m) for m in composed.messages)
        for forbidden in (
            "WORLD_A_LEGACY_LOBBY_ORPHAN_SECRET",
            "STALE_SNAPSHOT_SPOOFED_LOBBY_SECRET",
            "SYNTH_NULL_ROOM_ID_LOBBY_SECRET",
            "SYNTH_OMITTED_ROOM_ID_LOBBY_SECRET",
            "SYNTH_BACKSTAGE_NULL_ROOM_ID_LOBBY_SECRET",
            "SYNTH_MISMATCHED_WORLD_CREATED_AT_SECRET",
        ):
            assert forbidden not in rendered
            assert forbidden not in composed.system_prompt

        assert "WORLD_B_NEW_LOBBY_LEGIT_MESSAGE" in rendered
        assert "SYNTH_MATCHING_WORLD_CREATED_AT_KEEP" in rendered
        assert any("orphan_null_room_id" in rec.message for rec in caplog.records)
        assert any("metadata.world_created_at" in rec.message for rec in caplog.records)
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 20. Codex R4 P1-R4-01: Ordinary shared phone DM/group with incidental
#     World A `room_id` (and no world/scene metadata) survives switch to World B
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_p1_r4_01_shared_phone_proactive_dm_with_incidental_room_id_survives_world_switch(
    tmp_path: Path,
) -> None:
    env = await _init_env(tmp_path)
    db: Database = env["db"]
    timeline: TimelineService = env["timeline"]
    composer: PromptComposer = env["composer"]

    try:
        now = utc_now_iso()
        wb_created_at = "2026-06-15T00:00:00Z"
        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT OR IGNORE INTO characters
                  (id, name, aliases_json, short_bio, persona_text, sort_order, enabled, created_at, updated_at)
                VALUES
                  ('char_b', '苏晚晴', '[]', '室友', '你是苏晚晴', 1, 1, ?, ?)
                """,
                (now, now),
            )
            await conn.execute(
                """
                INSERT INTO worlds (id, name, badge_char, subtitle, created_at, updated_at)
                VALUES ('world_b', '星海学园', '星', '另一个世界', ?, ?)
                """,
                (wb_created_at, wb_created_at),
            )
            await conn.execute(
                """
                INSERT INTO town_places (id, name, description, world_id, created_at)
                VALUES ('wb_plaza', '星海广场', '广场', 'world_b', ?)
                """,
                (wb_created_at,),
            )
            await conn.execute(
                """
                INSERT INTO rooms (id, place_id, name, description, created_at)
                VALUES ('wb_cafe', 'wb_plaza', '星海咖啡馆', '明亮咖啡馆', ?)
                """,
                (wb_created_at,),
            )
            await conn.execute(
                """
                INSERT INTO directed_scenes
                  (scene_id, world_id, initiator_id, target_id, transport, directive, status, created_at, updated_at)
                VALUES
                  ('scene_wa_r4_01', 'tide_town', 'char_a', 'char_b', 'phone', '世界A定向', 'completed', ?, ?)
                """,
                (now, now),
            )

        async def _insert_raw_msg(
            *,
            channel: str,
            room_key: str,
            room_id: str | None,
            sender_type: str,
            sender_id: str,
            visible_char_ids: list[str],
            content: str,
            metadata_json: str | None = None,
            reply_to_message_id: int | None = None,
        ) -> int:
            async with db.write_transaction() as conn:
                seq = await db.next_timeline_seq(conn)
                cur = await conn.execute(
                    """
                    INSERT INTO timeline_messages (
                      seq, channel, room_key, room_id, sender_type, sender_id,
                      visible_char_ids_json, content, attachments_json,
                      reply_to_message_id, metadata_json, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, '[]', ?, ?, ?)
                    """,
                    (
                        seq,
                        channel,
                        room_key,
                        room_id,
                        sender_type,
                        sender_id,
                        json.dumps(visible_char_ids, ensure_ascii=False),
                        content,
                        reply_to_message_id,
                        metadata_json,
                        now,
                    ),
                )
                return int(cur.lastrowid)

        # 1. Production-shape proactive DM: metadata=None, incidental room_id pointing to World A room!
        proactive_dm_id = await _insert_raw_msg(
            channel="phone",
            room_key="phone:dm:char_a",
            room_id="cafe_window",
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="PROACTIVE_DM_WITH_WORLD_A_ROOM_ID_KEEP",
            metadata_json=None,
        )
        # 2. Ordinary shared phone group peer msg carrying incidental World A room_id
        await _insert_raw_msg(
            channel="phone",
            room_key="phone:group",
            room_id="home_living",
            sender_type="character",
            sender_id="char_b",
            visible_char_ids=["char_a", "char_b"],
            content="SHARED_GROUP_WITH_WORLD_A_ROOM_ID_KEEP",
            metadata_json=None,
        )
        # 3. User reply quoting the proactive DM (must retain its inline quote in World B!)
        await _insert_raw_msg(
            channel="phone",
            room_key="phone:dm:char_a",
            room_id=None,
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="USER_QUOTING_PROACTIVE_DM_KEEP",
            metadata_json=None,
            reply_to_message_id=proactive_dm_id,
        )
        # 4. Negative controls: World A directed report, phone:peer:*, and World A in_person room msg
        await _insert_raw_msg(
            channel="phone",
            room_key="phone:dm:char_a",
            room_id=None,
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="WORLD_A_DIRECTED_REPORT_MUST_BLOCK",
            metadata_json=json.dumps(
                {
                    "directed_scene_id": "scene_wa_r4_01",
                    "directed_report": True,
                    "world_id": "tide_town",
                },
                ensure_ascii=False,
            ),
        )
        await _insert_raw_msg(
            channel="phone",
            room_key="phone:peer:scene_wa_r4_01",
            room_id=None,
            sender_type="character",
            sender_id="char_b",
            visible_char_ids=["char_a", "char_b"],
            content="WORLD_A_PEER_PHONE_MUST_BLOCK",
            metadata_json=None,
        )
        await _insert_raw_msg(
            channel="in_person",
            room_key="room:cafe_window",
            room_id="cafe_window",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="WORLD_A_ROOM_MSG_MUST_BLOCK",
            metadata_json=None,
        )

        # Switch active world to World B
        await db.set_config("active_world_id", "world_b")

        # Path A: Default TimelineService DB path in PromptComposer.build()
        wb_dm = await composer.build(
            character_id="char_a",
            channel="phone",
            room_key="phone:dm:char_a",
            dry_run=True,
        )
        dm_static, _ = split_system_like_aether_8320(wb_dm.system_prompt)
        dm_rendered = "\n".join(_extract_message_text(m) for m in wb_dm.messages)
        assert "PROACTIVE_DM_WITH_WORLD_A_ROOM_ID_KEEP" in dm_rendered
        assert "[回复 林小雨「PROACTIVE_DM_WITH_WORLD_A_ROOM_ID_KEEP」]" in dm_rendered
        assert "USER_QUOTING_PROACTIVE_DM_KEEP" in dm_rendered
        assert "SHARED_GROUP_WITH_WORLD_A_ROOM_ID_KEEP" in dm_rendered
        for forbidden in (
            "WORLD_A_DIRECTED_REPORT_MUST_BLOCK",
            "WORLD_A_PEER_PHONE_MUST_BLOCK",
            "WORLD_A_ROOM_MSG_MUST_BLOCK",
        ):
            assert forbidden not in dm_rendered
            assert forbidden not in wb_dm.system_prompt

        # Unread peer dynamics in phone:group must ALSO preserve ordinary shared group msg with World A room_id
        wb_group = await composer.build(
            character_id="char_a",
            channel="phone",
            room_key="phone:group",
            dry_run=True,
        )
        group_static, group_live = split_system_like_aether_8320(wb_group.system_prompt)
        assert group_static == dm_static, "Shared phone world check must keep static_prefix byte-identical"
        group_current_state = "\n".join(b for b in group_live if b.startswith("<current_state>"))
        assert "SHARED_GROUP_WITH_WORLD_A_ROOM_ID_KEEP" in group_current_state

        # Path B: Caller-supplied history_messages (DB rows + synthetic proactive DM with deleted/unknown room_id)
        raw_dm_rows = await timeline.list_messages(
            room_key="phone:dm:char_a",
            character_id="char_a",
            limit=50,
        )
        caller_rows = [
            *raw_dm_rows,
            {
                "id": 777001,
                "seq": 777001,
                "channel": "phone",
                "room_key": "phone:dm:char_a",
                "room_id": "deleted_world_a_room_xyz",
                "sender_type": "character",
                "sender_id": "char_a",
                "visible_char_ids": ["char_a"],
                "content": "SYNTH_PROACTIVE_DM_DELETED_ROOM_KEEP",
                "attachments": [],
                "created_at": now,
            },
        ]
        wb_caller = await composer.build(
            character_id="char_a",
            channel="phone",
            room_key="phone:dm:char_a",
            history_messages=caller_rows,
            dry_run=True,
        )
        caller_static, _ = split_system_like_aether_8320(wb_caller.system_prompt)
        assert caller_static == dm_static
        caller_rendered = "\n".join(_extract_message_text(m) for m in wb_caller.messages)
        assert "PROACTIVE_DM_WITH_WORLD_A_ROOM_ID_KEEP" in caller_rendered
        assert "[回复 林小雨「PROACTIVE_DM_WITH_WORLD_A_ROOM_ID_KEEP」]" in caller_rendered
        assert "SYNTH_PROACTIVE_DM_DELETED_ROOM_KEEP" in caller_rendered
        assert "WORLD_A_DIRECTED_REPORT_MUST_BLOCK" not in caller_rendered
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 21. Codex R4 P1-R4-03B: Secondary model contexts (`turn_orchestrator` image
#     intent / reply_to & `post_turn_decision` recent context) strictly filter
#     cross-world directed reports while preserving ordinary proactive DMs
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_p1_r4_03b_secondary_contexts_filter_cross_world_report_and_keep_proactive_dm(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = await _init_env(tmp_path)
    db: Database = env["db"]
    settings: Settings = env["settings"]
    timeline: TimelineService = env["timeline"]
    composer: PromptComposer = env["composer"]

    try:
        now = utc_now_iso()
        wb_created_at = "2026-06-20T00:00:00Z"
        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT OR IGNORE INTO characters
                  (id, name, aliases_json, short_bio, persona_text, sort_order, enabled, created_at, updated_at)
                VALUES
                  ('char_b', '苏晚晴', '[]', '室友', '你是苏晚晴', 1, 1, ?, ?)
                """,
                (now, now),
            )
            await conn.execute(
                """
                INSERT INTO worlds (id, name, badge_char, subtitle, created_at, updated_at)
                VALUES ('world_b', '星海学园', '星', '另一个世界', ?, ?)
                """,
                (wb_created_at, wb_created_at),
            )
            await conn.execute(
                """
                INSERT INTO town_places (id, name, description, world_id, created_at)
                VALUES ('wb_plaza', '星海广场', '广场', 'world_b', ?)
                """,
                (wb_created_at,),
            )
            await conn.execute(
                """
                INSERT INTO rooms (id, place_id, name, description, created_at)
                VALUES ('wb_room', 'wb_plaza', '画室', '安静画室', ?)
                """,
                (wb_created_at,),
            )
            await conn.execute(
                """
                INSERT INTO directed_scenes
                  (scene_id, world_id, initiator_id, target_id, transport, directive, status, created_at, updated_at)
                VALUES
                  ('scene_wa_r4_03b', 'tide_town', 'char_a', 'char_b', 'phone', '世界A传话', 'completed', ?, ?)
                """,
                (now, now),
            )

        async def _insert_dm(
            *,
            sender_type: str,
            sender_id: str,
            content: str,
            room_id: str | None = None,
            metadata_json: str | None = None,
        ) -> int:
            async with db.write_transaction() as conn:
                seq = await db.next_timeline_seq(conn)
                cur = await conn.execute(
                    """
                    INSERT INTO timeline_messages (
                      seq, channel, room_key, room_id, sender_type, sender_id,
                      visible_char_ids_json, content, attachments_json,
                      metadata_json, created_at
                    )
                    VALUES (?, 'phone', 'phone:dm:char_a', ?, ?, ?, '["char_a"]', ?, '[]', ?, ?)
                    """,
                    (seq, room_id, sender_type, sender_id, content, metadata_json, now),
                )
                return int(cur.lastrowid)

        # 1. Ordinary shared proactive DM carrying incidental World A room_id (MUST survive in World B!)
        proactive_dm_id = await _insert_dm(
            sender_type="character",
            sender_id="char_a",
            room_id="cafe_window",
            content="PROACTIVE_DM_PHOTO_OUTFIT_KEEP 我换了浅蓝连衣裙，待会拍一张发给你呀",
            metadata_json=None,
        )
        # 2. Five newer World A directed reports in the same shared DM (more than limit=4 so
        #    filtering MUST happen before slicing to avoid starving PROACTIVE_DM_PHOTO_OUTFIT_KEEP!)
        report_from_a_id = await _insert_dm(
            sender_type="character",
            sender_id="char_a",
            content="REPORT_FROM_A 我刚在潮汐小镇拍了一张自拍汇报",
            metadata_json=json.dumps(
                {
                    "directed_scene_id": "scene_wa_r4_03b",
                    "directed_report": True,
                    "world_id": "tide_town",
                },
                ensure_ascii=False,
            ),
        )
        await _insert_dm(
            sender_type="character",
            sender_id="char_a",
            content="REPORT_FROM_A_SCENE_ONLY 潮汐小镇无world_id定向汇报",
            metadata_json=json.dumps(
                {"directed_scene_id": "scene_wa_r4_03b", "directed_report": True},
                ensure_ascii=False,
            ),
        )
        for idx in range(3):
            await _insert_dm(
                sender_type="character",
                sender_id="char_a",
                content=f"REPORT_FROM_A_EXTRA_{idx} 潮汐小镇定向汇报补条",
                metadata_json=json.dumps(
                    {
                        "directed_scene_id": "scene_wa_r4_03b",
                        "directed_report": True,
                        "world_id": "tide_town",
                    },
                    ensure_ascii=False,
                ),
            )

        # Switch to World B, then user replies in phone:dm:char_a directly quoting REPORT_FROM_A!
        await db.set_config("active_world_id", "world_b")
        user_reply_msg = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="照片呢？发来看看",
            reply_to_message_id=report_from_a_id,
        )
        assert isinstance(user_reply_msg.get("reply_to"), dict)
        assert user_reply_msg["reply_to"]["id"] == report_from_a_id

        char_reply_msg = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="好呀，马上发给你～",
        )

        # [STUB] Minimal stubs strictly for external LLM / decision / image-gen endpoints
        class _StubDecisionClient:
            def __init__(self) -> None:
                self.calls: list[dict[str, Any]] = []

            async def has_active_decision_route(self, purpose: str = "decision_default") -> bool:
                return True

            async def decide(self, **kwargs: Any) -> dict[str, Any]:
                self.calls.append(dict(kwargs))
                return {
                    "trace_id": "stub_r4_03b",
                    "answers": {
                        "img_gen": {"noul": 0.92},
                        "img_mode": {"choice": "selfie"},
                        "mem_curate": {"noul": 0.1},
                        "curate_kind": {"choice": "none"},
                    },
                }

        class _StubImageGenService:
            def get_raw_config(self) -> dict[str, Any]:
                return {"enabled": True}

        class _StubLLM:
            pass

        dc_stub = _StubDecisionClient()
        orch = TurnOrchestrator(
            db=db,
            settings=settings,
            llm_client=_StubLLM(),
            prompt_composer=composer,
            timeline_service=timeline,
            decision_client=dc_stub,
            image_gen_service=_StubImageGenService(),
        )

        # --- Sub-test 1: TurnOrchestrator._load_recent_room_messages_for_image_intent ---
        img_recent = await orch._load_recent_room_messages_for_image_intent(
            room_key="phone:dm:char_a",
            visible_char_ids=["char_a"],
            exclude_message_id=int(user_reply_msg["id"]),
            reply_to=user_reply_msg["reply_to"],
            limit=4,
        )
        img_recent_text = "\n".join(str(m.get("content") or "") for m in img_recent)
        assert "PROACTIVE_DM_PHOTO_OUTFIT_KEEP" in img_recent_text
        for secret in (
            "REPORT_FROM_A",
            "REPORT_FROM_A_SCENE_ONLY",
            "REPORT_FROM_A_EXTRA_0",
            "REPORT_FROM_A_EXTRA_1",
            "REPORT_FROM_A_EXTRA_2",
        ):
            assert secret not in img_recent_text

        # Positive control: quoting the ordinary proactive DM (with World A room_id) MUST survive!
        proactive_quote = {
            "id": proactive_dm_id,
            "seq": 1,
            "sender_type": "character",
            "sender_id": "char_a",
            "sender_name": "林小雨",
            "excerpt": "PROACTIVE_DM_PHOTO_OUTFIT_KEEP",
            "recalled": False,
        }
        sanitized_ok, _ = await orch._sanitize_reply_to_for_active_world(
            proactive_quote,
            room_key="phone:dm:char_a",
            visible_char_ids=["char_a"],
            context_label="test_positive_proactive",
        )
        assert sanitized_ok is not None
        assert sanitized_ok["id"] == proactive_dm_id

        # --- Sub-test 2: End-to-end _schedule_room_post_turn_bundle -> image intent, reply_to, & decision state ---
        from app.chat import turn_orchestrator as to_mod

        detect_calls: list[dict[str, Any]] = []
        resolve_calls: list[dict[str, Any]] = []
        gen_calls: list[dict[str, Any]] = []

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
            return "selfie", "selfie:test_spy"

        def _spy_resolve(
            mode: str,
            user_text: str,
            reply_items: list[dict[str, Any]],
            room_chars: list[dict[str, Any]] | None = None,
            *,
            reply_to: dict[str, Any] | None = None,
            preferred_target_char_id: str | None = None,
        ) -> dict[str, Any] | None:
            resolve_calls.append({"mode": mode, "reply_to": reply_to})
            return {
                "message_id": reply_items[-1]["message_id"],
                "character_id": reply_items[-1]["character_id"],
                "companion_char_ids": [],
                "mode": mode,
            }

        async def _spy_generate(**kwargs: Any) -> dict[str, Any]:
            gen_calls.append(dict(kwargs))
            return {"ok": True}

        monkeypatch.setattr(to_mod, "detect_chat_image_intent", _spy_detect)
        monkeypatch.setattr(to_mod, "resolve_chat_image_target", _spy_resolve)
        monkeypatch.setattr(to_mod, "generate_image_for_message", _spy_generate)

        bundle_outcome = {
            "character_id": "char_a",
            "character_name": "林小雨",
            "content": "好呀，马上发给你～",
            "saved_msg": char_reply_msg,
            "trigger_message_id": int(user_reply_msg["id"]),
            "user_text": str(user_reply_msg["content"]),
            "is_followup": False,
            "aborted": False,
            "silent": False,
        }
        orch._schedule_room_post_turn_bundle(
            room_key="phone:dm:char_a",
            room_char_ids=["char_a"],
            outcomes=[bundle_outcome],
            user_text_override=str(user_reply_msg["content"]),
            channel="phone",
            allow_auto_image=True,
            reply_to=user_reply_msg["reply_to"],
        )
        await orch.flush_post_turn_tasks(timeout=5.0)

        assert len(detect_calls) == 1
        detect_ctx = "\n".join(str(m.get("content") or "") for m in detect_calls[0]["recent_messages"])
        assert "PROACTIVE_DM_PHOTO_OUTFIT_KEEP" in detect_ctx
        assert "REPORT_FROM_A" not in detect_ctx

        assert len(resolve_calls) == 1
        assert resolve_calls[0]["reply_to"] is None, "Cross-world reply_to must be stripped before resolve_chat_image_target"
        assert len(gen_calls) == 1
        assert gen_calls[0].get("reply_to") is None, "Cross-world reply_to must be stripped before generate_image_for_message"

        assert len(dc_stub.calls) == 1
        bundle_state = str(dc_stub.calls[0]["state"])
        assert "PROACTIVE_DM_PHOTO_OUTFIT_KEEP" in bundle_state
        assert "REPORT_FROM_A" not in bundle_state

        # --- Sub-test 3: evaluate_post_turn_decisions fallback DB load (recent_messages=None) ---
        dc_fallback = _StubDecisionClient()
        await evaluate_post_turn_decisions(
            dc_fallback,
            db=db,
            room_key="phone:dm:char_a",
            channel="phone",
            user_text="照片呢？发来看看",
            reply_items=[
                {"character_id": "char_a", "character_name": "林小雨", "content": "好呀，马上发给你～"}
            ],
            recent_messages=None,
            target_char_ids=["char_a"],
            check_curation=True,
            trigger_message_id=int(user_reply_msg["id"]),
        )
        assert len(dc_fallback.calls) == 1
        fallback_state = str(dc_fallback.calls[0]["state"])
        assert "PROACTIVE_DM_PHOTO_OUTFIT_KEEP" in fallback_state
        assert "REPORT_FROM_A" not in fallback_state
        assert "REPORT_FROM_A_SCENE_ONLY" not in fallback_state

        # --- Sub-test 4: evaluate_post_turn_decisions caller-supplied unfiltered recent_messages ---
        raw_unfiltered = await timeline.list_messages(
            room_key="phone:dm:char_a",
            character_id="char_a",
            limit=50,
        )
        dc_caller = _StubDecisionClient()
        await evaluate_post_turn_decisions(
            dc_caller,
            db=db,
            room_key="phone:dm:char_a",
            channel="phone",
            user_text="照片呢？发来看看",
            reply_items=[
                {"character_id": "char_a", "character_name": "林小雨", "content": "好呀，马上发给你～"}
            ],
            recent_messages=raw_unfiltered,
            target_char_ids=["char_a"],
            check_curation=True,
            trigger_message_id=int(user_reply_msg["id"]),
        )
        assert len(dc_caller.calls) == 1
        caller_state = str(dc_caller.calls[0]["state"])
        assert "PROACTIVE_DM_PHOTO_OUTFIT_KEEP" in caller_state
        assert "REPORT_FROM_A" not in caller_state
        assert "REPORT_FROM_A_SCENE_ONLY" not in caller_state
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 22. Codex R4 P2-R4-01: `_render_unread_peer_dynamics` zero-starvation
#     pagination past 350+ newer cross-world backstage rows (live & NULL room_id)
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_p2_r4_01_unread_peer_dynamics_no_starvation_past_350_cross_world_backstage(
    tmp_path: Path,
) -> None:
    env = await _init_env(tmp_path)
    db: Database = env["db"]
    composer: PromptComposer = env["composer"]

    try:
        now = utc_now_iso()
        wb_created_at = "2026-06-25T00:00:00Z"
        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT OR IGNORE INTO characters
                  (id, name, aliases_json, short_bio, persona_text, sort_order, enabled, created_at, updated_at)
                VALUES
                  ('char_b', '苏晚晴', '[]', '室友', '你是苏晚晴', 1, 1, ?, ?)
                """,
                (now, now),
            )
            await conn.execute(
                """
                INSERT INTO worlds (id, name, badge_char, subtitle, created_at, updated_at)
                VALUES ('world_b', '星海学园', '星', '另一个世界', ?, ?)
                """,
                (wb_created_at, wb_created_at),
            )
            await conn.execute(
                """
                INSERT INTO town_places (id, name, description, world_id, created_at)
                VALUES ('wb_plaza', '星海广场', '广场', 'world_b', ?)
                """,
                (wb_created_at,),
            )
            await conn.execute(
                """
                INSERT INTO rooms (id, place_id, name, description, created_at)
                VALUES ('wb_terrace', 'wb_plaza', '观星露台', '露台', ?)
                """,
                (wb_created_at,),
            )

            # 1. Insert 1 legitimate World B unread backstage message FIRST (lowest seq)
            seq_wb = await db.next_timeline_seq(conn)
            await conn.execute(
                """
                INSERT INTO timeline_messages (
                  seq, channel, room_key, room_id, sender_type, sender_id,
                  visible_char_ids_json, content, attachments_json,
                  metadata_json, created_at
                )
                VALUES (?, 'backstage', 'backstage:wb_terrace', 'wb_terrace',
                        'character', 'char_b', '["char_a", "char_b"]',
                        'WORLD_B_UNREAD_BACKSTAGE_ZERO_STARVATION_KEEP', '[]', ?, ?)
                """,
                (
                    seq_wb,
                    json.dumps(
                        {"world_id": "world_b", "world_created_at": wb_created_at},
                        ensure_ascii=False,
                    ),
                    now,
                ),
            )

            # 2. Insert 350 NEWER World A backstage messages in a live World A room
            for idx in range(350):
                seq_wa = await db.next_timeline_seq(conn)
                await conn.execute(
                    """
                    INSERT INTO timeline_messages (
                      seq, channel, room_key, room_id, sender_type, sender_id,
                      visible_char_ids_json, content, attachments_json,
                      metadata_json, created_at
                    )
                    VALUES (?, 'backstage', 'backstage:home_living', 'home_living',
                            'character', 'char_b', '["char_a", "char_b"]',
                            ?, '[]', NULL, ?)
                    """,
                    (seq_wa, f"WORLD_A_LIVE_FLOOD_{idx}", now),
                )

        # Switch to World B -> Phase 1: SQL room-world pre-filter immediately recalls World B survivor!
        await db.set_config("active_world_id", "world_b")
        phase1 = await composer.build(
            character_id="char_a",
            channel="phone",
            room_key="phone:dm:char_a",
            dry_run=True,
        )
        p1_static, p1_live = split_system_like_aether_8320(phase1.system_prompt)
        p1_current_state = "\n".join(b for b in p1_live if b.startswith("<current_state>"))
        assert "WORLD_B_UNREAD_BACKSTAGE_ZERO_STARVATION_KEEP" in p1_current_state
        assert "WORLD_B_UNREAD_BACKSTAGE_ZERO_STARVATION_KEEP" not in p1_static
        assert "WORLD_A_LIVE_FLOOD_0" not in phase1.system_prompt
        assert "WORLD_A_LIVE_FLOOD_349" not in phase1.system_prompt

        # Phase 2: Insert ANOTHER 350 newer World A backstage messages with `room_id IS NULL`
        # (cannot be skipped by `tp.world_id` SQL pre-filter -> forces >7 cursor pages past old max_pages=8!)
        wa_meta = json.dumps({"world_id": "tide_town"}, ensure_ascii=False)
        async with db.write_transaction() as conn:
            for idx in range(350):
                seq_null = await db.next_timeline_seq(conn)
                await conn.execute(
                    """
                    INSERT INTO timeline_messages (
                      seq, channel, room_key, room_id, sender_type, sender_id,
                      visible_char_ids_json, content, attachments_json,
                      metadata_json, created_at
                    )
                    VALUES (?, 'backstage', 'backstage:wa_deleted', NULL,
                            'character', 'char_b', '["char_a", "char_b"]',
                            ?, '[]', ?, ?)
                    """,
                    (seq_null, f"WORLD_A_NULL_ROOM_FLOOD_{idx}", wa_meta, now),
                )

        phase2 = await composer.build(
            character_id="char_a",
            channel="phone",
            room_key="phone:dm:char_a",
            dry_run=True,
        )
        p2_static, p2_live = split_system_like_aether_8320(phase2.system_prompt)
        assert p2_static == p1_static, "Unread peer dynamics pagination must preserve static_prefix byte-stability"
        p2_current_state = "\n".join(b for b in p2_live if b.startswith("<current_state>"))
        assert "WORLD_B_UNREAD_BACKSTAGE_ZERO_STARVATION_KEEP" in p2_current_state
        assert "WORLD_A_NULL_ROOM_FLOOD_0" not in phase2.system_prompt
        assert "WORLD_A_NULL_ROOM_FLOOD_349" not in phase2.system_prompt
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 23. Codex R5 P1-R5-02: `_collect_pending_user_turn_text` & `_resolve_trigger_user_context`
#     enforce active-world incarnation & orphan `room_id IS NULL` boundary while keeping
#     ordinary shared phone messages exempt
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_p1_r5_02_pending_user_turn_and_trigger_context_world_boundary(
    tmp_path: Path,
) -> None:
    env = await _init_env(tmp_path)
    db: Database = env["db"]
    settings: Settings = env["settings"]
    timeline: TimelineService = env["timeline"]
    composer: PromptComposer = env["composer"]

    try:
        wa_created = "2026-07-01T00:00:00.000000Z"
        wb_created = "2026-07-02T00:00:00.000000Z"

        # 1. Create World A with rooms `alpha_hall` and `orphan_only_hall`, activate World A.
        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO worlds (id, name, badge_char, subtitle, created_at, updated_at)
                VALUES ('world_a_r5', '世界Alpha', '阿', '旧世界', ?, ?)
                """,
                (wa_created, wa_created),
            )
            await conn.execute(
                """
                INSERT INTO town_places (id, name, description, world_id, created_at)
                VALUES ('wa_plaza_r5', 'Alpha广场', '旧世界广场', 'world_a_r5', ?)
                """,
                (wa_created,),
            )
            await conn.execute(
                """
                INSERT INTO rooms (id, place_id, name, description, created_at)
                VALUES
                  ('alpha_hall', 'wa_plaza_r5', 'Alpha大厅', '旧世界大厅', ?),
                  ('orphan_only_hall', 'wa_plaza_r5', '孤儿测试厅', '仅旧世界有发言', ?)
                """,
                (wa_created, wa_created),
            )
        await db.set_config("active_world_id", "world_a_r5")

        # Write two old World A user messages in `room:alpha_hall`:
        # (a) legacy untagged row (`metadata_json = NULL`) and (b) modern tagged row via append_message
        async with db.write_transaction() as conn:
            seq_legacy = await db.next_timeline_seq(conn)
            cur = await conn.execute(
                """
                INSERT INTO timeline_messages (
                  seq, channel, room_key, room_id, sender_type, sender_id,
                  visible_char_ids_json, content, attachments_json,
                  metadata_json, created_at
                )
                VALUES (?, 'in_person', 'room:alpha_hall', 'alpha_hall',
                        'user', 'user', '["char_a"]',
                        'ALPHA_OLD_USER_LEGACY_ORPHAN', '[]', NULL, ?)
                """,
                (seq_legacy, wa_created),
            )
            alpha_legacy_id = int(cur.lastrowid)

        alpha_tagged = await timeline.append_message(
            channel="in_person",
            room_key="room:alpha_hall",
            room_id="alpha_hall",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="ALPHA_OLD_USER_TAGGED",
        )
        alpha_orphan_only = await timeline.append_message(
            channel="in_person",
            room_key="room:orphan_only_hall",
            room_id="orphan_only_hall",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="ALPHA_ORPHAN_ONLY_SECRET",
        )

        # Ordinary shared phone DM user messages written in World A (MUST survive across world switch!)
        phone_dm_wa_1 = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="SHARED_PHONE_MSG_1",
        )
        phone_dm_wa_2 = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="SHARED_PHONE_MSG_2",
        )
        assert phone_dm_wa_1["metadata"] is None
        assert phone_dm_wa_2["metadata"] is None

        # 2. Delete World A rooms `alpha_hall` and `orphan_only_hall` -> ON DELETE SET NULL orphans room_id=NULL!
        async with db.write_transaction() as conn:
            await conn.execute("DELETE FROM rooms WHERE id IN ('alpha_hall', 'orphan_only_hall')")

        orphan_rows = await db.fetchall(
            "SELECT id, room_id FROM timeline_messages WHERE id IN (?, ?, ?)",
            (alpha_legacy_id, int(alpha_tagged["id"]), int(alpha_orphan_only["id"])),
        )
        assert len(orphan_rows) == 3
        assert all(r["room_id"] is None for r in orphan_rows)

        # 3. Create World B, activate World B, recreate SAME slugs `alpha_hall` & `orphan_only_hall`!
        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO worlds (id, name, badge_char, subtitle, created_at, updated_at)
                VALUES ('world_b_r5', '世界Beta', '贝', '新世界', ?, ?)
                """,
                (wb_created, wb_created),
            )
            await conn.execute(
                """
                INSERT INTO town_places (id, name, description, world_id, created_at)
                VALUES ('wb_plaza_r5', 'Beta广场', '新世界广场', 'world_b_r5', ?)
                """,
                (wb_created,),
            )
            await conn.execute(
                """
                INSERT INTO rooms (id, place_id, name, description, created_at)
                VALUES
                  ('alpha_hall', 'wb_plaza_r5', 'Beta复用大厅', '复用同名slug', ?),
                  ('orphan_only_hall', 'wb_plaza_r5', 'Beta复用空厅', '无新发言', ?)
                """,
                (wb_created, wb_created),
            )
        await db.set_config("active_world_id", "world_b_r5")

        # Write two contiguous new World B user messages in `room:alpha_hall`
        beta_msg_1 = await timeline.append_message(
            channel="in_person",
            room_key="room:alpha_hall",
            room_id="alpha_hall",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="BETA_NEW_USER_1",
        )
        beta_msg_2 = await timeline.append_message(
            channel="in_person",
            room_key="room:alpha_hall",
            room_id="alpha_hall",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="BETA_NEW_USER_2",
        )
        # Also write one more shared phone DM user message in World B
        await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="SHARED_PHONE_MSG_3",
        )

        class _StubLLM:
            pass

        orch = TurnOrchestrator(
            db=db,
            settings=settings,
            llm_client=_StubLLM(),
            prompt_composer=composer,
            timeline_service=timeline,
        )

        # (A) `_collect_pending_user_turn_text` in reused slug `room:alpha_hall`:
        # MUST stop at orphan/cross-world boundary and NEVER merge ALPHA_OLD_USER_*!
        pending_beta = await orch._collect_pending_user_turn_text(
            "room:alpha_hall",
            fallback="FALLBACK_UNUSED",
            visible_char_ids=["char_a"],
        )
        assert pending_beta == "BETA_NEW_USER_1\nBETA_NEW_USER_2"
        assert "ALPHA_OLD_USER_LEGACY_ORPHAN" not in pending_beta
        assert "ALPHA_OLD_USER_TAGGED" not in pending_beta

        # (B) `_collect_pending_user_turn_text` in reused slug with ONLY old-world orphan:
        pending_orphan_only = await orch._collect_pending_user_turn_text(
            "room:orphan_only_hall",
            fallback="CLEAN_FALLBACK",
            visible_char_ids=["char_a"],
        )
        assert pending_orphan_only == "CLEAN_FALLBACK"
        assert "ALPHA_ORPHAN_ONLY_SECRET" not in pending_orphan_only

        # (C) `_resolve_trigger_user_context`:
        # (C1) Fallback (trigger_message_id=None) in orphan-only reused room returns empty, never leaks old world
        fb_txt, fb_mid, fb_atts = await orch._resolve_trigger_user_context(
            char_id="char_a",
            room_key="room:orphan_only_hall",
            trigger_message_id=None,
            merged_from_superseded=False,
        )
        assert (fb_txt, fb_mid, fb_atts) == ("", None, [])

        # (C2) Explicit cross-world/orphan trigger_message_id is strictly blocked
        exp_blk_txt, exp_blk_mid, exp_blk_atts = await orch._resolve_trigger_user_context(
            char_id="char_a",
            room_key="room:alpha_hall",
            trigger_message_id=alpha_legacy_id,
            merged_from_superseded=True,
        )
        assert (exp_blk_txt, exp_blk_mid, exp_blk_atts) == ("", None, [])

        # (C3) Explicit active-world trigger with merged_from_superseded=True merges only World B rows
        ok_txt, ok_mid, _ok_atts = await orch._resolve_trigger_user_context(
            char_id="char_a",
            room_key="room:alpha_hall",
            trigger_message_id=int(beta_msg_2["id"]),
            merged_from_superseded=True,
        )
        assert ok_mid == int(beta_msg_2["id"])
        assert ok_txt == "BETA_NEW_USER_1\nBETA_NEW_USER_2"
        assert "ALPHA_OLD_USER" not in ok_txt

        # (C4) Fallback (trigger_message_id=None) in `room:alpha_hall` returns newest active-world row
        fb_b_txt, fb_b_mid, _ = await orch._resolve_trigger_user_context(
            char_id="char_a",
            room_key="room:alpha_hall",
            trigger_message_id=None,
            merged_from_superseded=False,
        )
        assert fb_b_mid == int(beta_msg_2["id"])
        assert fb_b_txt == "BETA_NEW_USER_2"

        # (D) Positive control: ordinary shared phone DM messages STILL aggregate seamlessly across worlds!
        pending_phone = await orch._collect_pending_user_turn_text(
            "phone:dm:char_a",
            fallback="PHONE_FALLBACK",
            visible_char_ids=["char_a"],
        )
        assert pending_phone == "SHARED_PHONE_MSG_1\nSHARED_PHONE_MSG_2\nSHARED_PHONE_MSG_3"
        assert int(beta_msg_1["id"]) > 0
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 24. Codex R5 P1-R5-03: In-person turn transactional world-incarnation guard
#     prevents deleted + same-ID recreated world pollution while keeping shared
#     phone DMs exempt
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_p1_r5_03_in_person_turn_world_incarnation_guard_and_shared_phone_exempt(
    tmp_path: Path,
) -> None:
    from app.world.world_service import WorldService

    env = await _init_env(tmp_path)
    db: Database = env["db"]
    settings: Settings = env["settings"]
    timeline: TimelineService = env["timeline"]
    composer: PromptComposer = env["composer"]

    try:
        t_alpha_1 = "2026-07-01T00:00:00.111111Z"
        t_beta = "2026-07-02T00:00:00.222222Z"
        t_alpha_2 = "2026-07-03T00:00:00.333333Z"
        t_alpha_3 = "2026-07-04T00:00:00.444444Z"

        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO worlds (id, name, badge_char, subtitle, created_at, updated_at)
                VALUES
                  ('world_alpha_r5', '世界Alpha', '阿', '第一世', ?, ?),
                  ('world_beta_r5', '世界Beta', '贝', '中转世界', ?, ?)
                """,
                (t_alpha_1, t_alpha_1, t_beta, t_beta),
            )
            await conn.execute(
                """
                INSERT INTO town_places (id, name, description, world_id, created_at)
                VALUES
                  ('alpha_plaza_r5', 'Alpha广场', '广场', 'world_alpha_r5', ?),
                  ('beta_plaza_r5', 'Beta广场', '广场', 'world_beta_r5', ?)
                """,
                (t_alpha_1, t_beta),
            )
            await conn.execute(
                """
                INSERT INTO rooms (id, place_id, name, description, created_at)
                VALUES
                  ('alpha_hall_r5', 'alpha_plaza_r5', 'Alpha大厅', '老世界大厅', ?),
                  ('beta_hall_r5', 'beta_plaza_r5', 'Beta大厅', '中转大厅', ?)
                """,
                (t_alpha_1, t_beta),
            )
            await conn.execute(
                "UPDATE character_states SET room_id = 'alpha_hall_r5', input_epoch = 5 WHERE character_id = 'char_a'"
            )
        await db.set_config("active_world_id", "world_alpha_r5")
        await db.set_config("user_room_id", "alpha_hall_r5")

        # Initial user prompt in old World Alpha (T1)
        old_user_msg = await timeline.append_message(
            channel="in_person",
            room_key="room:alpha_hall_r5",
            room_id="alpha_hall_r5",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="旧Alpha世界里的当面开场白",
        )
        assert (old_user_msg.get("metadata") or {}).get("world_id") == "world_alpha_r5"
        assert (old_user_msg.get("metadata") or {}).get("world_created_at") == t_alpha_1

        # Record baseline cursors & epoch before the turn
        await timeline.update_read_cursor("char_a", "room:alpha_hall_r5", 1, spoke=False)
        await timeline.update_read_cursor("char_a", "global", 1, spoke=False)

        # [STUB: External LLM / post-turn hooks]
        llm_in_flight = asyncio.Event()
        release_llm = asyncio.Event()
        llm_call_count = 0
        next_llm_reply = "OLD_ALPHA_STALE_REPLY_MUST_NOT_PERSIST"

        class _GatedStreamingLLM:
            async def stream_chat(self, **kwargs: Any) -> Any:
                nonlocal llm_call_count
                llm_call_count += 1
                reply_text = next_llm_reply

                async def _gen() -> Any:
                    yield {"type": "content_delta", "delta": reply_text, "trace_id": f"tr_r5_{llm_call_count}"}
                    llm_in_flight.set()
                    await release_llm.wait()
                    yield {"type": "done", "trace_id": f"tr_r5_{llm_call_count}"}

                return _gen()

        class _SpyStateService:
            def __init__(self) -> None:
                self.calls: list[Any] = []

            async def settle_interaction(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
                self.calls.append((args, kwargs))
                return {"ok": True}

        class _SpyScheduleService:
            def __init__(self) -> None:
                self.calls: list[Any] = []

            async def revise_from_interaction(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
                self.calls.append((args, kwargs))
                return {"revised": False}

        class _SpyMemoryRetriever:
            def __init__(self) -> None:
                self.reinforce_calls: list[Any] = []
                self.curate_calls: list[Any] = []

            async def reinforce_memories(self, *args: Any, **kwargs: Any) -> None:
                self.reinforce_calls.append((args, kwargs))

            async def reinforce_recalled_memories(self, *args: Any, **kwargs: Any) -> None:
                self.reinforce_calls.append((args, kwargs))

            async def curate_from_user_feedback(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
                self.curate_calls.append((args, kwargs))
                return {"applied": False}

        class _SpyMemorySummarizer:
            def __init__(self) -> None:
                self.calls: list[Any] = []

            async def summarize_character_batch(self, *args: Any, **kwargs: Any) -> None:
                self.calls.append((args, kwargs))

        class _SpyTTSService:
            def __init__(self) -> None:
                self.calls: list[Any] = []

            async def get_public_config(self) -> dict[str, Any]:
                return {"enabled": False, "has_api_key": False}

            async def synthesize(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
                self.calls.append((args, kwargs))
                return {"asset_id": "aud_unused"}

        state_spy = _SpyStateService()
        sched_spy = _SpyScheduleService()
        mem_spy = _SpyMemoryRetriever()
        summ_spy = _SpyMemorySummarizer()
        tts_spy = _SpyTTSService()

        orch = TurnOrchestrator(
            db=db,
            settings=settings,
            llm_client=_GatedStreamingLLM(),
            prompt_composer=composer,
            timeline_service=timeline,
            state_service=state_spy,
            schedule_service=sched_spy,
            memory_retriever=mem_spy,
            memory_summarizer=summ_spy,
            tts_service=tts_spy,
            burst_delay_fn=lambda _: 0.0,
        )
        post_turn_scheduled_calls: list[dict[str, Any]] = []
        orig_schedule_post_turn = orch._schedule_post_turn

        def _spy_schedule_post_turn(*args: Any, **kwargs: Any) -> Any:
            post_turn_scheduled_calls.append({"args": args, "kwargs": dict(kwargs)})
            return orig_schedule_post_turn(*args, **kwargs)

        orch._schedule_post_turn = _spy_schedule_post_turn  # type: ignore[method-assign]
        world_svc = WorldService(db, settings)

        # ---- Phase A: Start real in-person `_execute_single_character_turn` in old World Alpha ----
        outcome_stale: dict[str, Any] = {}
        events_stale: list[dict[str, Any]] = []

        async def _run_stale_turn() -> None:
            async for evt in orch._execute_single_character_turn(
                char_id="char_a",
                channel="in_person",
                room_key="room:alpha_hall_r5",
                room_id="alpha_hall_r5",
                visible_char_ids=["char_a"],
                extra_dynamic=None,
                cancel_event=None,
                is_followup=False,
                outcome=outcome_stale,
                trigger_message_id=int(old_user_msg["id"]),
            ):
                events_stale.append(evt)

        turn_task = asyncio.create_task(_run_stale_turn())
        await asyncio.wait_for(llm_in_flight.wait(), timeout=3.0)

        # While old World Alpha LLM stream is suspended:
        # Switch to World Beta -> Delete old World Alpha -> Recreate SAME world_id & room_id (new created_at T2) -> Activate new World Alpha!
        await db.set_config("active_world_id", "world_beta_r5")
        await db.set_config("user_room_id", "beta_hall_r5")
        await world_svc.delete_world("world_alpha_r5")

        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO worlds (id, name, badge_char, subtitle, created_at, updated_at)
                VALUES ('world_alpha_r5', '世界Alpha', '阿', '第二世重建', ?, ?)
                """,
                (t_alpha_2, t_alpha_2),
            )
            await conn.execute(
                """
                INSERT INTO town_places (id, name, description, world_id, created_at)
                VALUES ('alpha_plaza_r5', 'Alpha广场', '重建广场', 'world_alpha_r5', ?)
                """,
                (t_alpha_2,),
            )
            await conn.execute(
                """
                INSERT INTO rooms (id, place_id, name, description, created_at)
                VALUES ('alpha_hall_r5', 'alpha_plaza_r5', 'Alpha大厅', '重建大厅', ?)
                """,
                (t_alpha_2,),
            )
            await conn.execute(
                "UPDATE character_states SET room_id = 'alpha_hall_r5' WHERE character_id = 'char_a'"
            )
        await db.set_config("active_world_id", "world_alpha_r5")
        await db.set_config("user_room_id", "alpha_hall_r5")

        epoch_before_release_row = await db.fetchone(
            "SELECT input_epoch FROM character_states WHERE character_id = 'char_a'"
        )
        epoch_before_release = int(epoch_before_release_row["input_epoch"])

        # Release the old LLM stream -> transactional incarnation guard MUST reject & cleanly abort!
        release_llm.set()
        await asyncio.wait_for(turn_task, timeout=3.0)
        await orch.flush_post_turn_tasks(timeout=2.0)

        assert outcome_stale.get("aborted") is True
        assert outcome_stale.get("abort_reason") == "stale_world_incarnation"
        assert outcome_stale.get("saved_msg") is None
        assert not any(e.get("type") == "character_done" for e in events_stale), (
            f"Stale world reply must NEVER emit character_done: {events_stale}"
        )
        assert any(
            e.get("type") == "superseded" and e.get("reason") == "stale_world_incarnation"
            for e in events_stale
        )

        # Verify ZERO stale messages persisted into new World Alpha's `room:alpha_hall_r5`
        persisted_alpha = await db.fetchall(
            "SELECT id, content, metadata_json FROM timeline_messages WHERE room_key = 'room:alpha_hall_r5'"
        )
        assert persisted_alpha == [], f"New World Alpha must stay completely unpolluted, got {persisted_alpha}"

        # Verify read cursors & input_epoch were NOT advanced
        cur_room = await db.fetchone(
            "SELECT last_seen_seq, last_spoke_at FROM character_read_cursors "
            "WHERE character_id = 'char_a' AND scope_key = 'room:alpha_hall_r5'"
        )
        cur_global = await db.fetchone(
            "SELECT last_seen_seq, last_spoke_at FROM character_read_cursors "
            "WHERE character_id = 'char_a' AND scope_key = 'global'"
        )
        assert int(cur_room["last_seen_seq"]) == 1
        assert cur_room["last_spoke_at"] is None
        assert int(cur_global["last_seen_seq"]) == 1
        assert cur_global["last_spoke_at"] is None

        epoch_after_release_row = await db.fetchone(
            "SELECT input_epoch FROM character_states WHERE character_id = 'char_a'"
        )
        assert int(epoch_after_release_row["input_epoch"]) == epoch_before_release

        # Verify ZERO post-turn / memory / schedule / TTS hooks were triggered
        assert post_turn_scheduled_calls == []
        assert state_spy.calls == []
        assert sched_spy.calls == []
        assert mem_spy.reinforce_calls == []
        assert mem_spy.curate_calls == []
        assert summ_spy.calls == []
        assert tts_spy.calls == []

        # ---- Phase B: Direct TimelineService.append_message transactional guard verification ----
        with pytest.raises(AppError) as stale_exc:
            await timeline.append_message(
                channel="in_person",
                room_key="room:alpha_hall_r5",
                room_id="alpha_hall_r5",
                sender_type="character",
                sender_id="char_a",
                visible_char_ids=["char_a"],
                content="DIRECT_STALE_INCARNATION_MUST_FAIL",
                bump_epoch_for=["char_a"],
                expected_world_id="world_alpha_r5",
                expected_world_created_at=t_alpha_1,
            )
        assert stale_exc.value.code == "ERR_STALE_WORLD_INCARNATION"
        assert stale_exc.value.status_code == 409
        epoch_after_direct_fail = await db.fetchone(
            "SELECT input_epoch FROM character_states WHERE character_id = 'char_a'"
        )
        assert int(epoch_after_direct_fail["input_epoch"]) == epoch_before_release

        # Matching new incarnation (T2) succeeds and stamps verified (world_alpha_r5, t_alpha_2)
        fresh_alpha_msg = await timeline.append_message(
            channel="in_person",
            room_key="room:alpha_hall_r5",
            room_id="alpha_hall_r5",
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="FRESH_ALPHA_T2_OK",
            expected_world_id="world_alpha_r5",
            expected_world_created_at=t_alpha_2,
        )
        assert fresh_alpha_msg["metadata"]["world_id"] == "world_alpha_r5"
        assert fresh_alpha_msg["metadata"]["world_created_at"] == t_alpha_2

        # ---- Phase C: Pre-LLM abort when room no longer exists before generation starts ----
        calls_before_missing = llm_call_count
        outcome_missing: dict[str, Any] = {}
        events_missing: list[dict[str, Any]] = []
        async for evt in orch._execute_single_character_turn(
            char_id="char_a",
            channel="in_person",
            room_key="room:nonexistent_deleted_room_r5",
            room_id="nonexistent_deleted_room_r5",
            visible_char_ids=["char_a"],
            extra_dynamic=None,
            cancel_event=None,
            is_followup=False,
            outcome=outcome_missing,
        ):
            events_missing.append(evt)
        assert llm_call_count == calls_before_missing, "Must abort BEFORE calling LLM when room is gone"
        assert outcome_missing.get("aborted") is True
        assert outcome_missing.get("abort_reason") == "stale_world_incarnation"
        assert not any(e.get("type") == "character_done" for e in events_missing)

        # ---- Phase D: Positive control — ordinary shared phone DM remains 100% exempt ----
        # Even across world switch + delete + same-ID recreate while streaming!
        dm_user_msg = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="手机私聊问候",
        )
        llm_in_flight.clear()
        release_llm.clear()
        next_llm_reply = "SHARED_PHONE_DM_REPLY_SURVIVES_WORLD_RECREATE"
        outcome_phone: dict[str, Any] = {}
        events_phone: list[dict[str, Any]] = []

        async def _run_phone_turn() -> None:
            async for evt in orch._execute_single_character_turn(
                char_id="char_a",
                channel="phone",
                room_key="phone:dm:char_a",
                room_id=None,
                visible_char_ids=["char_a"],
                extra_dynamic=None,
                cancel_event=None,
                is_followup=False,
                outcome=outcome_phone,
                trigger_message_id=int(dm_user_msg["id"]),
            ):
                events_phone.append(evt)

        phone_task = asyncio.create_task(_run_phone_turn())
        await asyncio.wait_for(llm_in_flight.wait(), timeout=3.0)

        # Switch to World Beta, delete World Alpha, recreate World Alpha (T3) during phone DM stream!
        await db.set_config("active_world_id", "world_beta_r5")
        await world_svc.delete_world("world_alpha_r5")
        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO worlds (id, name, badge_char, subtitle, created_at, updated_at)
                VALUES ('world_alpha_r5', '世界Alpha', '阿', '第三世重建', ?, ?)
                """,
                (t_alpha_3, t_alpha_3),
            )
        await db.set_config("active_world_id", "world_alpha_r5")

        release_llm.set()
        await asyncio.wait_for(phone_task, timeout=3.0)
        await orch.flush_post_turn_tasks(timeout=2.0)

        assert outcome_phone.get("aborted") is False
        assert isinstance(outcome_phone.get("saved_msg"), dict)
        assert outcome_phone["saved_msg"]["content"] == "SHARED_PHONE_DM_REPLY_SURVIVES_WORLD_RECREATE"
        assert outcome_phone["saved_msg"]["metadata"] is None
        assert any(e.get("type") == "character_done" for e in events_phone)

        cur_phone = await db.fetchone(
            "SELECT last_seen_seq, last_spoke_at FROM character_read_cursors "
            "WHERE character_id = 'char_a' AND scope_key = 'phone:dm:char_a'"
        )
        assert cur_phone is not None
        assert int(cur_phone["last_seen_seq"]) == int(outcome_phone["saved_msg"]["seq"])
        assert cur_phone["last_spoke_at"] is not None

        # Direct append_message on ordinary shared phone DM with incidental room_id & stale expected_world_id MUST also stay exempt
        exempt_dm = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            room_id="beta_hall_r5",
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="EXEMPT_ORDINARY_SHARED_DM_WITH_INCIDENTAL_ROOM",
            expected_world_id="world_alpha_r5",
            expected_world_created_at=t_alpha_1,
        )
        assert exempt_dm["metadata"] is None
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 25. Codex R6 P1-R6-01: start_regenerate() validates target + burst siblings
#     against active world incarnation (blocking room_id=NULL orphan reuse of
#     same room_key slug) and propagates origin world incarnation
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_p1_r6_01_start_regenerate_blocks_orphan_and_cross_world_and_guards_siblings(
    tmp_path: Path,
) -> None:
    env = await _init_env(tmp_path)
    db: Database = env["db"]
    settings: Settings = env["settings"]
    timeline: TimelineService = env["timeline"]
    composer: PromptComposer = env["composer"]

    try:
        t_alpha = "2026-08-01T00:00:00.111111Z"
        t_beta = "2026-08-02T00:00:00.222222Z"

        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO worlds (id, name, badge_char, subtitle, created_at, updated_at)
                VALUES
                  ('world_alpha_r6_01', '世界Alpha', '阿', 'R6-01世界A', ?, ?),
                  ('world_beta_r6_01', '世界Beta', '贝', 'R6-01世界B', ?, ?)
                """,
                (t_alpha, t_alpha, t_beta, t_beta),
            )
            await conn.execute(
                """
                INSERT INTO town_places (id, name, description, world_id, created_at)
                VALUES
                  ('alpha_plaza_r6_01', 'Alpha广场', '广场', 'world_alpha_r6_01', ?),
                  ('beta_plaza_r6_01', 'Beta广场', '广场', 'world_beta_r6_01', ?)
                """,
                (t_alpha, t_beta),
            )
            await conn.execute(
                """
                INSERT INTO rooms (id, place_id, name, description, created_at)
                VALUES
                  ('alpha_hall', 'alpha_plaza_r6_01', 'Alpha大厅', '世界A原大厅', ?),
                  ('alpha_study_r6_01', 'alpha_plaza_r6_01', 'Alpha书房', '世界A未删书房', ?),
                  ('beta_lobby_r6_01', 'beta_plaza_r6_01', 'Beta大堂', '世界B大堂', ?)
                """,
                (t_alpha, t_alpha, t_beta),
            )
            await conn.execute(
                "UPDATE character_states SET room_id = 'alpha_hall' WHERE character_id = 'char_a'"
            )
        await db.set_config("active_world_id", "world_alpha_r6_01")
        await db.set_config("user_room_id", "alpha_hall")

        # 1. Write World A messages in `alpha_hall` (both user + character reply + legacy untagged reply)
        alpha_user_msg = await timeline.append_message(
            channel="in_person",
            room_key="room:alpha_hall",
            room_id="alpha_hall",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="ALPHA_HALL_USER_OPENING_R601",
        )
        alpha_char_msg = await timeline.append_message(
            channel="in_person",
            room_key="room:alpha_hall",
            room_id="alpha_hall",
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="ALPHA_HALL_CHAR_REPLY_R601",
        )
        alpha_legacy_char_msg = await timeline.append_message(
            channel="in_person",
            room_key="room:alpha_hall",
            room_id="alpha_hall",
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="ALPHA_HALL_LEGACY_UNTAGGED_REPLY_R601",
        )
        # Also write an orphan burst sibling sharing a burst_group_id that World B will later use
        alpha_orphan_burst_sibling = await timeline.append_message(
            channel="in_person",
            room_key="room:alpha_hall",
            room_id="alpha_hall",
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="ALPHA_ORPHAN_BURST_SIBLING_MUST_NOT_RECALL",
            metadata={"burst_group_id": "burst_shared_slug_r601", "burst_index": 0, "burst_total": 2},
        )
        # Also write a message in World A's non-deleted `alpha_study_r6_01`
        alpha_study_reply = await timeline.append_message(
            channel="in_person",
            room_key="room:alpha_study_r6_01",
            room_id="alpha_study_r6_01",
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="ALPHA_STUDY_STILL_EXISTS_REPLY_R601",
        )
        # And write an ordinary shared phone DM while in World A (positive control)
        dm_user_msg = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="SHARED_DM_USER_PROMPT_R601",
        )
        dm_char_msg = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="SHARED_DM_OLD_REPLY_R601",
        )

        # Strip metadata_json on `alpha_legacy_char_msg` to cover pre-world_id legacy orphan rows too
        async with db.write_transaction() as conn:
            await conn.execute(
                "UPDATE timeline_messages SET metadata_json = NULL WHERE id = ?",
                (int(alpha_legacy_char_msg["id"]),),
            )
            # Overwrite-delete `alpha_hall` in World A -> ON DELETE SET NULL leaves `room_id = NULL`
            await conn.execute("DELETE FROM rooms WHERE id = 'alpha_hall'")
            # Create brand-new `alpha_hall` with the EXACT same slug in World B
            await conn.execute(
                """
                INSERT INTO rooms (id, place_id, name, description, created_at)
                VALUES ('alpha_hall', 'beta_plaza_r6_01', 'Beta同名大厅', '世界B复用slug', ?)
                """,
                (t_beta,),
            )
            await conn.execute(
                "UPDATE character_states SET room_id = 'alpha_hall' WHERE character_id = 'char_a'"
            )
        await db.set_config("active_world_id", "world_beta_r6_01")
        await db.set_config("user_room_id", "alpha_hall")

        # Confirm old World A rows truly became `room_id IS NULL` orphans
        for oid in (
            int(alpha_user_msg["id"]),
            int(alpha_char_msg["id"]),
            int(alpha_legacy_char_msg["id"]),
            int(alpha_orphan_burst_sibling["id"]),
        ):
            chk = await db.fetchone(
                "SELECT room_id, room_key, recalled_at FROM timeline_messages WHERE id = ?",
                (oid,),
            )
            assert chk is not None
            assert chk["room_id"] is None
            assert chk["room_key"] == "room:alpha_hall"
            assert chk["recalled_at"] is None

        # [STUB: External LLM]
        llm_calls: list[dict[str, Any]] = []
        llm_in_flight = asyncio.Event()
        release_llm = asyncio.Event()
        release_llm.set()
        next_reply_text = "SHOULD_NOT_BE_CALLED_FOR_ORPHAN"

        class _RegenGatedLLM:
            async def stream_chat(self, **kwargs: Any) -> Any:
                llm_calls.append(dict(kwargs))
                reply = next_reply_text

                async def _gen() -> Any:
                    yield {"type": "content_delta", "delta": reply, "trace_id": f"tr_r601_{len(llm_calls)}"}
                    llm_in_flight.set()
                    await release_llm.wait()
                    yield {"type": "done", "trace_id": f"tr_r601_{len(llm_calls)}"}

                return _gen()

        orch = TurnOrchestrator(
            db=db,
            settings=settings,
            llm_client=_RegenGatedLLM(),
            prompt_composer=composer,
            timeline_service=timeline,
            burst_delay_fn=lambda _: 0.0,
        )

        # 2. Exact Codex R6-01 reproduction: start_regenerate on old Alpha orphan replies & user msg
        #    MUST raise 409 ERR_CROSS_WORLD_MESSAGE, recall ZERO rows, call LLM 0 times, and create ZERO World B replies!
        for blocked_id in (
            int(alpha_char_msg["id"]),
            int(alpha_legacy_char_msg["id"]),
            int(alpha_user_msg["id"]),
            int(alpha_study_reply["id"]),
        ):
            with pytest.raises(AppError) as exc_info:
                await orch.start_regenerate(blocked_id)
            assert exc_info.value.code == "ERR_CROSS_WORLD_MESSAGE"
            assert exc_info.value.status_code == 409

        assert llm_calls == [], f"Cross-world/orphan regenerate must make ZERO LLM calls, got {len(llm_calls)}"

        # Original Alpha messages MUST remain un-recalled, and World B has ZERO rows in room:alpha_hall
        for untouched_id in (
            int(alpha_user_msg["id"]),
            int(alpha_char_msg["id"]),
            int(alpha_legacy_char_msg["id"]),
            int(alpha_orphan_burst_sibling["id"]),
            int(alpha_study_reply["id"]),
        ):
            row = await db.fetchone(
                "SELECT recalled_at, room_id FROM timeline_messages WHERE id = ?",
                (untouched_id,),
            )
            assert row is not None and row["recalled_at"] is None

        beta_rows_after_block = await db.fetchall(
            "SELECT id, content FROM timeline_messages WHERE room_key = 'room:alpha_hall' AND room_id = 'alpha_hall'"
        )
        assert beta_rows_after_block == [], (
            f"World B must have ZERO replacement messages after blocked orphan regenerate, got {beta_rows_after_block}"
        )

        # 3. Burst sibling world check + origin_world propagation during mid-regenerate world switch
        beta_user_msg = await timeline.append_message(
            channel="in_person",
            room_key="room:alpha_hall",
            room_id="alpha_hall",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="BETA_HALL_USER_MSG_R601",
        )
        beta_burst_reply = await timeline.append_message(
            channel="in_person",
            room_key="room:alpha_hall",
            room_id="alpha_hall",
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="BETA_HALL_BURST_REPLY_R601",
            metadata={"burst_group_id": "burst_shared_slug_r601", "burst_index": 1, "burst_total": 2},
        )
        assert beta_user_msg["metadata"]["world_id"] == "world_beta_r6_01"
        assert beta_burst_reply["metadata"]["world_id"] == "world_beta_r6_01"

        llm_in_flight.clear()
        release_llm.clear()
        next_reply_text = "STALE_BETA_REGEN_REPLACEMENT_MUST_NOT_PERSIST"

        regen_run, regen_q = await orch.start_regenerate(int(beta_burst_reply["id"]))
        # First event on queue is `regenerating` -> assert orphan sibling was NEVER recalled!
        first_evt = await asyncio.wait_for(regen_q.get(), timeout=3.0)
        assert first_evt is not None and first_evt["type"] == "regenerating"
        assert int(beta_burst_reply["id"]) in first_evt["recalled_ids"]
        assert int(alpha_orphan_burst_sibling["id"]) not in first_evt["recalled_ids"], (
            f"Orphan sibling from World A must NEVER be recalled with World B burst group: {first_evt}"
        )
        orphan_mid = await db.fetchone(
            "SELECT recalled_at FROM timeline_messages WHERE id = ?",
            (int(alpha_orphan_burst_sibling["id"]),),
        )
        assert orphan_mid is not None and orphan_mid["recalled_at"] is None

        # Wait until replacement LLM is mid-stream, then switch active world to World A!
        await asyncio.wait_for(llm_in_flight.wait(), timeout=3.0)
        await db.set_config("active_world_id", "world_alpha_r6_01")
        await db.set_config("user_room_id", "alpha_study_r6_01")
        release_llm.set()

        regen_events: list[dict[str, Any]] = [first_evt]
        while True:
            evt = await asyncio.wait_for(regen_q.get(), timeout=3.0)
            if evt is None:
                break
            regen_events.append(evt)
        await asyncio.wait_for(regen_run.done_event.wait(), timeout=3.0)

        assert any(
            e.get("type") == "superseded" and e.get("reason") == "stale_world_incarnation"
            for e in regen_events
        ), f"Expected stale_world_incarnation abort when active world switched during regen: {regen_events}"
        assert not any(e.get("type") == "character_done" for e in regen_events)
        # Zero stale replacement persisted, and original World B reply restored cleanly!
        stale_persisted = await db.fetchall(
            "SELECT id FROM timeline_messages WHERE content = ?",
            ("STALE_BETA_REGEN_REPLACEMENT_MUST_NOT_PERSIST",),
        )
        assert stale_persisted == []
        restored_beta = await db.fetchone(
            "SELECT recalled_at FROM timeline_messages WHERE id = ?",
            (int(beta_burst_reply["id"]),),
        )
        assert restored_beta is not None and restored_beta["recalled_at"] is None

        # 4. Positive control: ordinary shared phone DM created in World A can be regenerated in World B
        await db.set_config("active_world_id", "world_beta_r6_01")
        release_llm.set()
        next_reply_text = "SHARED_DM_REGEN_OK_ACROSS_WORLDS_R601"
        dm_run, dm_q = await orch.start_regenerate(int(dm_char_msg["id"]))
        dm_events: list[dict[str, Any]] = []
        while True:
            evt = await asyncio.wait_for(dm_q.get(), timeout=3.0)
            if evt is None:
                break
            dm_events.append(evt)
        await asyncio.wait_for(dm_run.done_event.wait(), timeout=3.0)

        done_evts = [e for e in dm_events if e.get("type") == "character_done"]
        assert len(done_evts) == 1
        saved_dm_regen = await timeline.get_message(int(done_evts[0]["message_id"]))
        assert saved_dm_regen is not None
        assert saved_dm_regen["content"] == "SHARED_DM_REGEN_OK_ACROSS_WORLDS_R601"
        assert saved_dm_regen["metadata"] is None
        assert dm_user_msg["id"] > 0
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 26. Codex R6 P1-R6-02: Active world switch three-layer closed-loop guard
#     (PromptComposer.build pin+abort, TurnOrchestrator pre-LLM & multi-speaker
#     propagation, TimelineService transactional active_world_id guard) with
#     ordinary shared phone DM exemption and byte-stable static_prefix
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_p1_r6_02_active_world_switch_three_layer_guard_and_shared_phone_exempt(
    tmp_path: Path,
) -> None:
    env = await _init_env(tmp_path)
    db: Database = env["db"]
    settings: Settings = env["settings"]
    timeline: TimelineService = env["timeline"]
    composer: PromptComposer = env["composer"]

    try:
        t_alpha = "2026-08-10T00:00:00.111111Z"
        t_beta = "2026-08-11T00:00:00.222222Z"
        now = utc_now_iso()

        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO worlds (id, name, badge_char, subtitle, created_at, updated_at)
                VALUES
                  ('world_alpha_r6_02', '世界Alpha', '阿', 'R6-02世界A', ?, ?),
                  ('world_beta_r6_02', '世界Beta', '贝', 'R6-02世界B', ?, ?)
                """,
                (t_alpha, t_alpha, t_beta, t_beta),
            )
            await conn.execute(
                """
                INSERT INTO town_places (id, name, description, world_id, created_at)
                VALUES
                  ('alpha_plaza_r6_02', 'Alpha广场', '广场', 'world_alpha_r6_02', ?),
                  ('beta_plaza_r6_02', 'Beta广场', '广场', 'world_beta_r6_02', ?)
                """,
                (t_alpha, t_beta),
            )
            await conn.execute(
                """
                INSERT INTO rooms (id, place_id, name, description, created_at)
                VALUES
                  ('alpha_hall_r6_02', 'alpha_plaza_r6_02', 'Alpha大厅', '世界A大厅', ?),
                  ('beta_hall_r6_02', 'beta_plaza_r6_02', 'Beta大厅', '世界B大厅', ?)
                """,
                (t_alpha, t_beta),
            )
            await conn.execute(
                """
                INSERT OR IGNORE INTO characters
                  (id, name, aliases_json, short_bio, persona_text, sort_order, enabled, created_at, updated_at)
                VALUES
                  ('char_b', '苏晚', '["晚晚"]', '咖啡师朋友', '你是{{char}}，小镇上的咖啡师。', 1, 1, ?, ?)
                """,
                (now, now),
            )
            await conn.execute(
                """
                INSERT OR IGNORE INTO character_states
                  (character_id, room_id, activity_text, mood_updated_at, updated_at)
                VALUES
                  ('char_b', 'alpha_hall_r6_02', '整理手冲壶', ?, ?)
                """,
                (now, now),
            )
            await conn.execute(
                "UPDATE character_states SET room_id = 'beta_hall_r6_02', input_epoch = 3 WHERE character_id = 'char_a'"
            )
        await db.set_config("phone_debounce_enabled", False)

        # Seed World B private history FIRST while World B is active
        await db.set_config("active_world_id", "world_beta_r6_02")
        await db.set_config("user_room_id", "beta_hall_r6_02")
        await timeline.append_message(
            channel="in_person",
            room_key="room:beta_hall_r6_02",
            room_id="beta_hall_r6_02",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="WORLD_B_PRIVATE_TEXT",
        )
        await timeline.append_message(
            channel="in_person",
            room_key="room:beta_hall_r6_02",
            room_id="beta_hall_r6_02",
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="WORLD_B_PRIVATE_REPLY_SECRET",
        )

        # Activate World A and place char_a in alpha_hall_r6_02
        async with db.write_transaction() as conn:
            await conn.execute(
                "UPDATE character_states SET room_id = 'alpha_hall_r6_02' WHERE character_id = 'char_a'"
            )
        await db.set_config("active_world_id", "world_alpha_r6_02")
        await db.set_config("user_room_id", "alpha_hall_r6_02")

        # Verify static_prefix is 100% byte-identical with vs without expected_world_id
        composed_plain = await composer.build(
            character_id="char_a",
            channel="in_person",
            room_id="alpha_hall_r6_02",
            room_key="room:alpha_hall_r6_02",
            dry_run=True,
        )
        composed_pinned = await composer.build(
            character_id="char_a",
            channel="in_person",
            room_id="alpha_hall_r6_02",
            room_key="room:alpha_hall_r6_02",
            dry_run=True,
            expected_world_id="world_alpha_r6_02",
            expected_world_created_at=t_alpha,
        )
        assert (
            split_system_like_aether_8320(composed_pinned.system_prompt)[0]
            == split_system_like_aether_8320(composed_plain.system_prompt)[0]
        )

        # [STUB: External LLM]
        llm_calls: list[dict[str, Any]] = []
        llm_in_flight = asyncio.Event()
        release_llm = asyncio.Event()
        release_llm.set()
        next_llm_reply = "DEFAULT_REPLY"

        class _SpyGatedLLM:
            async def stream_chat(self, **kwargs: Any) -> Any:
                llm_calls.append(
                    {
                        "character_id": kwargs.get("character_id"),
                        "system_prompt": kwargs.get("system_prompt", ""),
                        "messages": list(kwargs.get("messages") or []),
                    }
                )
                reply = next_llm_reply

                async def _gen() -> Any:
                    yield {"type": "content_delta", "delta": reply, "trace_id": f"tr_r602_{len(llm_calls)}"}
                    llm_in_flight.set()
                    await release_llm.wait()
                    yield {"type": "done", "trace_id": f"tr_r602_{len(llm_calls)}"}

                return _gen()

        orch = TurnOrchestrator(
            db=db,
            settings=settings,
            llm_client=_SpyGatedLLM(),
            prompt_composer=composer,
            timeline_service=timeline,
            burst_delay_fn=lambda _: 0.0,
        )
        post_turn_calls: list[dict[str, Any]] = []
        orig_schedule_post_turn = orch._schedule_post_turn

        def _spy_post_turn(*args: Any, **kwargs: Any) -> Any:
            post_turn_calls.append({"args": args, "kwargs": dict(kwargs)})
            return orig_schedule_post_turn(*args, **kwargs)

        orch._schedule_post_turn = _spy_post_turn  # type: ignore[method-assign]

        # ---- Scenario A: Switch World A -> World B AFTER character_start & BEFORE PromptComposer.build() ----
        orig_build = composer.build
        build_kwargs_seen: list[dict[str, Any]] = []
        switch_before_build = False
        switch_after_build = False
        char_start_seen = asyncio.Event()

        async def _hooked_build(*args: Any, **kwargs: Any) -> Any:
            build_kwargs_seen.append(dict(kwargs))
            if switch_before_build:
                # Confirm character_start was already emitted, then switch to World B right before real build()!
                await asyncio.wait_for(char_start_seen.wait(), timeout=3.0)
                await db.set_config("active_world_id", "world_beta_r6_02")
                await db.set_config("user_room_id", "beta_hall_r6_02")
            result = await orig_build(*args, **kwargs)
            if switch_after_build:
                await db.set_config("active_world_id", "world_beta_r6_02")
                await db.set_config("user_room_id", "beta_hall_r6_02")
            return result

        composer.build = _hooked_build  # type: ignore[method-assign]
        switch_before_build = True
        next_llm_reply = "WORLD_A_SHOULD_NEVER_GENERATE_FROM_WORLD_B"

        run_a, q_a = await orch.start_send_turn(
            channel="in_person",
            room_key="room:alpha_hall_r6_02",
            room_id="alpha_hall_r6_02",
            visible_char_ids=["char_a"],
            content="World A 当面提问（build前切世界）",
        )
        events_a: list[dict[str, Any]] = []
        while True:
            evt = await asyncio.wait_for(q_a.get(), timeout=3.0)
            if evt is None:
                break
            events_a.append(evt)
            if evt.get("type") == "character_start":
                char_start_seen.set()
        await asyncio.wait_for(run_a.done_event.wait(), timeout=3.0)
        await orch.flush_post_turn_tasks(timeout=2.0)

        assert build_kwargs_seen, "Expected PromptComposer.build to be invoked"
        assert build_kwargs_seen[-1].get("expected_world_id") == "world_alpha_r6_02"
        assert build_kwargs_seen[-1].get("expected_world_created_at") == t_alpha
        assert any(e.get("type") == "character_start" for e in events_a)
        assert any(
            e.get("type") == "superseded" and e.get("reason") == "stale_world_incarnation"
            for e in events_a
        ), f"Expected superseded(stale_world_incarnation), got {events_a}"
        assert not any(e.get("type") == "character_done" for e in events_a)
        assert not any(e.get("type") == "error" for e in events_a)
        assert llm_calls == [], f"LLM must NEVER be invoked after pre-build world switch, got {llm_calls}"

        alpha_char_rows_a = await db.fetchall(
            "SELECT id, content FROM timeline_messages "
            "WHERE room_key = 'room:alpha_hall_r6_02' AND sender_type = 'character'"
        )
        assert alpha_char_rows_a == [], f"World A must have ZERO character replies, got {alpha_char_rows_a}"

        # Direct PromptComposer.build check while World B is active:
        # - dry_run=False -> raises 409 ERR_STALE_WORLD_INCARNATION
        # - dry_run=True  -> pins World A and NEVER leaks WORLD_B_PRIVATE_TEXT
        composer.build = orig_build  # type: ignore[method-assign]
        with pytest.raises(AppError) as build_exc:
            await composer.build(
                character_id="char_a",
                channel="in_person",
                room_id="alpha_hall_r6_02",
                room_key="room:alpha_hall_r6_02",
                dry_run=False,
                expected_world_id="world_alpha_r6_02",
                expected_world_created_at=t_alpha,
            )
        assert build_exc.value.code == "ERR_STALE_WORLD_INCARNATION"
        assert build_exc.value.status_code == 409

        dry_pinned = await composer.build(
            character_id="char_a",
            channel="in_person",
            room_id="alpha_hall_r6_02",
            room_key="room:alpha_hall_r6_02",
            dry_run=True,
            expected_world_id="world_alpha_r6_02",
            expected_world_created_at=t_alpha,
        )
        dry_serialized = dry_pinned.system_prompt + "\n" + "\n".join(
            _extract_message_text(m) for m in dry_pinned.messages
        )
        assert "WORLD_B_PRIVATE_TEXT" not in dry_serialized
        assert "WORLD_B_PRIVATE_REPLY_SECRET" not in dry_serialized

        # ---- Scenario B: Switch World A -> World B AFTER PromptComposer.build() & BEFORE LLM dispatch ----
        await db.set_config("active_world_id", "world_alpha_r6_02")
        await db.set_config("user_room_id", "alpha_hall_r6_02")
        switch_before_build = False
        switch_after_build = True
        composer.build = _hooked_build  # type: ignore[method-assign]

        run_b, q_b = await orch.start_send_turn(
            channel="in_person",
            room_key="room:alpha_hall_r6_02",
            room_id="alpha_hall_r6_02",
            visible_char_ids=["char_a"],
            content="World A 当面提问（build后LLM前切世界）",
        )
        events_b: list[dict[str, Any]] = []
        while True:
            evt = await asyncio.wait_for(q_b.get(), timeout=3.0)
            if evt is None:
                break
            events_b.append(evt)
        await asyncio.wait_for(run_b.done_event.wait(), timeout=3.0)
        await orch.flush_post_turn_tasks(timeout=2.0)

        assert any(
            e.get("type") == "superseded" and e.get("reason") == "stale_world_incarnation"
            for e in events_b
        ), f"Expected pre-LLM superseded(stale_world_incarnation), got {events_b}"
        assert not any(e.get("type") == "character_done" for e in events_b)
        assert llm_calls == [], "Pre-LLM active-world guard must block with ZERO LLM calls"

        # ---- Scenario C: Switch World A -> World B DURING LLM streaming (Layer 3 write-tx guard) ----
        composer.build = orig_build  # type: ignore[method-assign]
        switch_after_build = False
        await db.set_config("active_world_id", "world_alpha_r6_02")
        await db.set_config("user_room_id", "alpha_hall_r6_02")
        await timeline.update_read_cursor("char_a", "room:alpha_hall_r6_02", 1, spoke=False)
        post_turn_calls.clear()

        llm_in_flight.clear()
        release_llm.clear()
        next_llm_reply = "MID_STREAM_WORLD_SWITCH_MUST_BE_BLOCKED_IN_TX"

        run_c, q_c = await orch.start_send_turn(
            channel="in_person",
            room_key="room:alpha_hall_r6_02",
            room_id="alpha_hall_r6_02",
            visible_char_ids=["char_a"],
            content="World A 当面提问（LLM流式中切世界）",
        )
        await asyncio.wait_for(llm_in_flight.wait(), timeout=3.0)
        # LLM prompt sent for World A MUST NEVER contain WORLD_B_PRIVATE_TEXT
        assert len(llm_calls) == 1
        sent_to_llm = llm_calls[0]["system_prompt"] + "\n" + "\n".join(
            _extract_message_text(m) for m in llm_calls[0]["messages"]
        )
        assert "WORLD_B_PRIVATE_TEXT" not in sent_to_llm

        # Switch active_world_id to World B WITHOUT deleting World A or alpha_hall_r6_02!
        await db.set_config("active_world_id", "world_beta_r6_02")
        await db.set_config("user_room_id", "beta_hall_r6_02")
        epoch_before_tx_block = int(
            (
                await db.fetchone(
                    "SELECT input_epoch FROM character_states WHERE character_id = 'char_a'"
                )
            )["input_epoch"]
        )
        release_llm.set()

        events_c: list[dict[str, Any]] = []
        while True:
            evt = await asyncio.wait_for(q_c.get(), timeout=3.0)
            if evt is None:
                break
            events_c.append(evt)
        await asyncio.wait_for(run_c.done_event.wait(), timeout=3.0)
        await orch.flush_post_turn_tasks(timeout=2.0)

        assert any(
            e.get("type") == "superseded" and e.get("reason") == "stale_world_incarnation"
            for e in events_c
        ), f"Expected write-tx ERR_STALE_WORLD_INCARNATION abort, got {events_c}"
        assert not any(e.get("type") == "character_done" for e in events_c)

        alpha_char_rows_c = await db.fetchall(
            "SELECT id, content FROM timeline_messages "
            "WHERE room_key = 'room:alpha_hall_r6_02' AND sender_type = 'character'"
        )
        assert alpha_char_rows_c == [], f"World A must still have ZERO character replies, got {alpha_char_rows_c}"
        cur_c = await db.fetchone(
            "SELECT last_seen_seq, last_spoke_at FROM character_read_cursors "
            "WHERE character_id = 'char_a' AND scope_key = 'room:alpha_hall_r6_02'"
        )
        assert int(cur_c["last_seen_seq"]) == 1 and cur_c["last_spoke_at"] is None
        assert post_turn_calls == []

        # Direct TimelineService.append_message transactional check while World B is active
        with pytest.raises(AppError) as tx_exc:
            await timeline.append_message(
                channel="in_person",
                room_key="room:alpha_hall_r6_02",
                room_id="alpha_hall_r6_02",
                sender_type="character",
                sender_id="char_a",
                visible_char_ids=["char_a"],
                content="DIRECT_SWITCHED_WORLD_APPEND_MUST_FAIL",
                bump_epoch_for=["char_a"],
                expected_world_id="world_alpha_r6_02",
                expected_world_created_at=t_alpha,
            )
        assert tx_exc.value.code == "ERR_STALE_WORLD_INCARNATION"
        assert tx_exc.value.status_code == 409
        assert (tx_exc.value.detail or {}).get("reason") == "active_world_switched"
        epoch_after_tx_block = int(
            (
                await db.fetchone(
                    "SELECT input_epoch FROM character_states WHERE character_id = 'char_a'"
                )
            )["input_epoch"]
        )
        assert epoch_after_tx_block == epoch_before_tx_block

        # ---- Scenario D: Multi-speaker sequential turn shares pinned origin world across speakers ----
        await db.set_config("active_world_id", "world_alpha_r6_02")
        await db.set_config("user_room_id", "alpha_hall_r6_02")
        await db.set_config("multi_char_reply_mode", "sequential")
        async with db.write_transaction() as conn:
            await conn.execute(
                "UPDATE character_states SET room_id = 'alpha_hall_r6_02' WHERE character_id IN ('char_a', 'char_b')"
            )

        calls_before_seq = len(llm_calls)
        release_llm.set()
        next_llm_reply = "FIRST_SPEAKER_WORLD_A_OK"

        async def _switch_before_char_b_build(*args: Any, **kwargs: Any) -> Any:
            if kwargs.get("character_id") == "char_b":
                await db.set_config("active_world_id", "world_beta_r6_02")
                await db.set_config("user_room_id", "beta_hall_r6_02")
            return await orig_build(*args, **kwargs)

        composer.build = _switch_before_char_b_build  # type: ignore[method-assign]
        run_seq, q_seq = await orch.start_send_turn(
            channel="in_person",
            room_key="room:alpha_hall_r6_02",
            room_id="alpha_hall_r6_02",
            visible_char_ids=["char_a", "char_b"],
            content="两位都在大厅里吗？",
        )
        events_seq: list[dict[str, Any]] = []
        while True:
            evt = await asyncio.wait_for(q_seq.get(), timeout=3.0)
            if evt is None:
                break
            events_seq.append(evt)
        await asyncio.wait_for(run_seq.done_event.wait(), timeout=3.0)
        await orch.flush_post_turn_tasks(timeout=2.0)

        done_seq_chars = [e["character_id"] for e in events_seq if e.get("type") == "character_done"]
        assert done_seq_chars == ["char_a"], f"Only char_a should finish before switch, got {done_seq_chars}"
        assert any(
            e.get("type") == "superseded"
            and e.get("reason") == "stale_world_incarnation"
            and e.get("character_id") == "char_b"
            for e in events_seq
        )
        assert len(llm_calls) == calls_before_seq + 1, "char_b must abort with ZERO LLM call"

        # ---- Scenario E: Positive control — ordinary shared phone DM survives world switch unimpeded ----
        composer.build = orig_build  # type: ignore[method-assign]
        await db.set_config("active_world_id", "world_alpha_r6_02")
        await db.set_config("user_room_id", "home_living")
        dm_build_switched = False

        async def _dm_switch_build(*args: Any, **kwargs: Any) -> Any:
            nonlocal dm_build_switched
            # Ordinary shared phone DM must NOT receive expected_world_id!
            assert kwargs.get("expected_world_id") is None
            if not dm_build_switched:
                dm_build_switched = True
                await db.set_config("active_world_id", "world_beta_r6_02")
            return await orig_build(*args, **kwargs)

        composer.build = _dm_switch_build  # type: ignore[method-assign]
        llm_in_flight.clear()
        release_llm.clear()
        next_llm_reply = "ORDINARY_SHARED_DM_SURVIVES_MID_BUILD_AND_STREAM_SWITCH"

        dm_run, dm_q = await orch.start_send_turn(
            channel="phone",
            room_key="phone:dm:char_a",
            room_id=None,
            visible_char_ids=["char_a"],
            content="手机私聊切世界测试",
        )
        await asyncio.wait_for(llm_in_flight.wait(), timeout=3.0)
        # Switch world AGAIN while phone DM LLM stream is in flight!
        await db.set_config("active_world_id", "world_alpha_r6_02")
        release_llm.set()

        dm_events: list[dict[str, Any]] = []
        while True:
            evt = await asyncio.wait_for(dm_q.get(), timeout=3.0)
            if evt is None:
                break
            dm_events.append(evt)
        await asyncio.wait_for(dm_run.done_event.wait(), timeout=3.0)
        await orch.flush_post_turn_tasks(timeout=2.0)

        dm_done = [e for e in dm_events if e.get("type") == "character_done"]
        assert len(dm_done) == 1, f"Ordinary shared phone DM must complete across world switches: {dm_events}"
        saved_dm = await timeline.get_message(int(dm_done[0]["message_id"]))
        assert saved_dm is not None
        assert saved_dm["content"] == "ORDINARY_SHARED_DM_SURVIVES_MID_BUILD_AND_STREAM_SWITCH"
        assert saved_dm["metadata"] is None
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 27. Codex R7 P1-R7-01: Regenerating a world-tagged `phone:dm:*` directed
#     report MUST keep world guard + expected_world_id + immutable provenance
#     metadata (and never downgrade to an untagged ordinary shared phone DM)
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_p1_r7_01_directed_report_phone_dm_regenerate_preserves_world_guard_and_provenance(
    tmp_path: Path,
) -> None:
    """[STUB: External LLM] Verify P1-R7-01 end-to-end on real SQLite + WorldService."""
    from app.world.world_service import WorldService

    env = await _init_env(tmp_path)
    db: Database = env["db"]
    settings: Settings = env["settings"]
    timeline: TimelineService = env["timeline"]
    composer: PromptComposer = env["composer"]

    try:
        t_alpha = "2026-09-01T00:00:00.111111Z"
        t_beta = "2026-09-02T00:00:00.222222Z"
        now = utc_now_iso()

        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO worlds (id, name, badge_char, subtitle, created_at, updated_at)
                VALUES
                  ('world_a', '世界A', '甲', 'R7-01世界A', ?, ?),
                  ('world_b', '世界B', '乙', 'R7-01世界B', ?, ?)
                """,
                (t_alpha, t_alpha, t_beta, t_beta),
            )
            await conn.execute(
                """
                INSERT INTO town_places (id, name, description, world_id, created_at)
                VALUES
                  ('place_a_r701', 'A广场', '世界A广场', 'world_a', ?),
                  ('place_b_r701', 'B广场', '世界B广场', 'world_b', ?)
                """,
                (t_alpha, t_beta),
            )
            await conn.execute(
                """
                INSERT INTO rooms (id, place_id, name, description, created_at)
                VALUES
                  ('room_a_r701', 'place_a_r701', 'A厅', '世界A大厅', ?),
                  ('room_a_cafe_r701', 'place_a_r701', 'A咖啡馆', '世界A咖啡馆', ?),
                  ('room_b_r701', 'place_b_r701', 'B厅', '世界B大厅', ?),
                  ('room_b_cafe_r701', 'place_b_r701', 'B咖啡馆', '世界B咖啡馆', ?)
                """,
                (t_alpha, t_alpha, t_beta, t_beta),
            )
            await conn.execute(
                """
                INSERT OR IGNORE INTO characters
                  (id, name, aliases_json, short_bio, persona_text, sort_order, enabled, created_at, updated_at)
                VALUES
                  ('char_b', '苏晚', '["晚晚"]', '咖啡师朋友', '你是{{char}}，小镇上的咖啡师。', 1, 1, ?, ?)
                """,
                (now, now),
            )
            await conn.execute(
                """
                INSERT OR IGNORE INTO character_states
                  (character_id, room_id, activity_text, mood_updated_at, updated_at)
                VALUES
                  ('char_b', 'room_a_r701', '整理咖啡豆', ?, ?)
                """,
                (now, now),
            )
            await conn.execute(
                """
                INSERT INTO directed_scenes
                  (scene_id, world_id, initiator_id, target_id, transport, room_id,
                   directive, status, report_status, report_policy, created_at, updated_at)
                VALUES
                  ('scene_r7_01', 'world_a', 'char_a', 'char_b', 'in_person', 'room_a_r701',
                   '去问问苏晚咖啡豆到了没', 'completed', 'sent', 'always', ?, ?)
                """,
                (t_alpha, t_alpha),
            )
            await conn.execute(
                "UPDATE character_states SET room_id = 'room_a_r701' WHERE character_id = 'char_a'"
            )
        await db.set_config("phone_debounce_enabled", False)
        await db.set_config("phone_casual_mode", True)

        world_svc = WorldService(db, settings)
        await world_svc.activate_world("world_a")
        # Place user and char_a in different rooms in World A so phone DM is allowed
        await db.set_config("user_room_id", "room_a_r701")
        await db.execute_write(
            "UPDATE character_states SET room_id = 'room_a_cafe_r701' WHERE character_id = 'char_a'"
        )

        # Seed a World A directed report on `phone:dm:char_a`
        report_msg = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            room_id=None,
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="WORLD_A_DIRECTED_REPORT_ORIGINAL_R701",
            metadata={
                "world_id": "world_a",
                "world_created_at": t_alpha,
                "directed_scene_id": "scene_r7_01",
                "directed_report": True,
            },
        )
        # Also seed an ordinary untagged shared phone DM reply as positive control
        shared_dm_user = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            room_id=None,
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="SHARED_DM_USER_MSG_R701",
        )
        shared_dm_reply = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            room_id=None,
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="SHARED_DM_REPLY_ORIG_R701",
        )
        assert shared_dm_user["metadata"] is None
        assert shared_dm_reply["metadata"] is None

        # [STUB: External LLM]
        llm_calls: list[dict[str, Any]] = []
        llm_in_flight = asyncio.Event()
        release_llm = asyncio.Event()
        release_llm.set()
        next_reply = "STALE_DIRECTED_REPORT_REPLACEMENT_MUST_NOT_PERSIST"

        class _GatedReportLLM:
            async def stream_chat(self, **kwargs: Any) -> Any:
                llm_calls.append(dict(kwargs))
                reply_text = next_reply

                async def _gen() -> Any:
                    yield {"type": "content_delta", "delta": reply_text, "trace_id": f"tr_r701_{len(llm_calls)}"}
                    llm_in_flight.set()
                    await release_llm.wait()
                    yield {"type": "done", "trace_id": f"tr_r701_{len(llm_calls)}"}

                return _gen()

        build_kwargs_log: list[dict[str, Any]] = []
        orig_build = composer.build

        async def _spy_build(*args: Any, **kwargs: Any) -> Any:
            build_kwargs_log.append(dict(kwargs))
            return await orig_build(*args, **kwargs)

        composer.build = _spy_build  # type: ignore[method-assign]

        orch = TurnOrchestrator(
            db=db,
            settings=settings,
            llm_client=_GatedReportLLM(),
            prompt_composer=composer,
            timeline_service=timeline,
            burst_delay_fn=lambda _: 0.0,
        )

        # ---- Subcase 1: Switch World A -> World B mid-stream during directed report regenerate ----
        llm_in_flight.clear()
        release_llm.clear()
        next_reply = "STALE_DIRECTED_REPORT_REPLACEMENT_MUST_NOT_PERSIST"

        regen_run, regen_q = await orch.start_regenerate(int(report_msg["id"]))
        await asyncio.wait_for(llm_in_flight.wait(), timeout=3.0)

        assert build_kwargs_log, "PromptComposer.build must have been invoked"
        assert build_kwargs_log[-1].get("expected_world_id") == "world_a", (
            f"PromptComposer.build MUST receive expected_world_id='world_a', got {build_kwargs_log[-1]}"
        )
        assert build_kwargs_log[-1].get("expected_world_created_at") == t_alpha

        # Switch active world to World B mid-stream via real WorldService
        await world_svc.activate_world("world_b")
        release_llm.set()

        regen_events: list[dict[str, Any]] = []
        while True:
            evt = await asyncio.wait_for(regen_q.get(), timeout=3.0)
            if evt is None:
                break
            regen_events.append(evt)
        await asyncio.wait_for(regen_run.done_event.wait(), timeout=3.0)
        await orch.flush_post_turn_tasks(timeout=2.0)

        assert any(
            e.get("type") == "superseded" and e.get("reason") == "stale_world_incarnation"
            for e in regen_events
        ), f"Expected stale_world_incarnation abort on directed report regenerate, got {regen_events}"
        assert not any(e.get("type") == "character_done" for e in regen_events)

        # Replacement MUST NOT be persisted (especially not as an untagged shared DM!)
        stale_rows = await db.fetchall(
            "SELECT id, metadata_json FROM timeline_messages WHERE content = ?",
            ("STALE_DIRECTED_REPORT_REPLACEMENT_MUST_NOT_PERSIST",),
        )
        assert stale_rows == [], f"Stale directed report replacement must NOT persist, got {stale_rows}"

        # Original World A report MUST be restored with original metadata intact
        restored_orig = await timeline.get_message(int(report_msg["id"]))
        assert restored_orig is not None
        assert restored_orig["recalled_at"] is None
        assert restored_orig["metadata"]["world_id"] == "world_a"
        assert restored_orig["metadata"]["directed_scene_id"] == "scene_r7_01"
        assert restored_orig["metadata"]["directed_report"] is True

        # ---- Subcase 2: Same-world normal regenerate preserves immutable provenance (including multi-burst) ----
        await world_svc.activate_world("world_a")
        await db.set_config("user_room_id", "room_a_r701")
        await db.execute_write(
            "UPDATE character_states SET room_id = 'room_a_cafe_r701' WHERE character_id = 'char_a'"
        )
        release_llm.set()
        next_reply = "REGEN_REPORT_BUBBLE_1_R701\n|||\nREGEN_REPORT_BUBBLE_2_R701"

        ok_run, ok_q = await orch.start_regenerate(int(report_msg["id"]))
        ok_events: list[dict[str, Any]] = []
        while True:
            evt = await asyncio.wait_for(ok_q.get(), timeout=3.0)
            if evt is None:
                break
            ok_events.append(evt)
        await asyncio.wait_for(ok_run.done_event.wait(), timeout=3.0)
        await orch.flush_post_turn_tasks(timeout=2.0)

        done_evts = [e for e in ok_events if e.get("type") == "character_done"]
        assert len(done_evts) == 2, f"Expected 2 burst replacement bubbles, got {done_evts}"
        for d_evt in done_evts:
            saved_rep = await timeline.get_message(int(d_evt["message_id"]))
            assert saved_rep is not None
            assert isinstance(saved_rep["metadata"], dict), f"metadata must not be NULL: {saved_rep}"
            assert saved_rep["metadata"].get("world_id") == "world_a"
            assert saved_rep["metadata"].get("world_created_at") == t_alpha
            assert saved_rep["metadata"].get("directed_scene_id") == "scene_r7_01"
            assert saved_rep["metadata"].get("directed_report") is True

        # Switch to World B: regenerated directed report MUST be isolated and rejected for regenerate in World B
        await world_svc.activate_world("world_b")
        await db.set_config("user_room_id", "room_b_r701")
        await db.execute_write(
            "UPDATE character_states SET room_id = 'room_b_cafe_r701' WHERE character_id = 'char_a'"
        )
        with pytest.raises(AppError) as xw_exc:
            await orch.start_regenerate(int(done_evts[0]["message_id"]))
        assert xw_exc.value.code == "ERR_CROSS_WORLD_MESSAGE"
        assert xw_exc.value.status_code == 409

        # ---- Subcase 3: Positive control — ordinary untagged shared phone DM stays exempt ----
        llm_in_flight.clear()
        release_llm.clear()
        next_reply = "SHARED_DM_REGEN_STILL_EXEMPT_R701"
        dm_run, dm_q = await orch.start_regenerate(int(shared_dm_reply["id"]))
        await asyncio.wait_for(llm_in_flight.wait(), timeout=3.0)
        assert build_kwargs_log[-1].get("expected_world_id") is None
        await world_svc.activate_world("world_a")
        release_llm.set()

        dm_events: list[dict[str, Any]] = []
        while True:
            evt = await asyncio.wait_for(dm_q.get(), timeout=3.0)
            if evt is None:
                break
            dm_events.append(evt)
        await asyncio.wait_for(dm_run.done_event.wait(), timeout=3.0)
        dm_done = [e for e in dm_events if e.get("type") == "character_done"]
        assert len(dm_done) == 1
        saved_dm = await timeline.get_message(int(dm_done[0]["message_id"]))
        assert saved_dm is not None
        assert saved_dm["content"] == "SHARED_DM_REGEN_STILL_EXEMPT_R701"
        assert saved_dm["metadata"] is None
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 28. Codex R7 P1-R7-02:
#     (A) Queued World A regenerate re-validates AFTER admission_lock and BEFORE
#         draining so it returns 409 ERR_CROSS_WORLD_MESSAGE without cancelling
#         World B's active ordinary phone generation.
#     (B) `_atomic_recall_messages_for_regenerate` verifies active world +
#         candidate row incarnation inside the SQLite write transaction so a
#         concurrent switch causes ZERO recalls, ZERO input_epoch bumps, and
#         ZERO bridge summary invalidations.
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_p1_r7_02_regenerate_pre_drain_revalidation_and_tx_recall_world_guard(
    tmp_path: Path,
) -> None:
    """[STUB: External LLM] Verify P1-R7-02 (A) pre-drain guard & (B) tx recall guard."""
    from app.world.world_service import WorldService

    env = await _init_env(tmp_path)
    db: Database = env["db"]
    settings: Settings = env["settings"]
    timeline: TimelineService = env["timeline"]
    composer: PromptComposer = env["composer"]

    try:
        t_alpha = "2026-09-05T00:00:00.111111Z"
        t_beta = "2026-09-06T00:00:00.222222Z"
        now = utc_now_iso()

        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO worlds (id, name, badge_char, subtitle, created_at, updated_at)
                VALUES
                  ('world_a_r702', '世界A', '甲', 'R7-02世界A', ?, ?),
                  ('world_b_r702', '世界B', '乙', 'R7-02世界B', ?, ?)
                """,
                (t_alpha, t_alpha, t_beta, t_beta),
            )
            await conn.execute(
                """
                INSERT INTO town_places (id, name, description, world_id, created_at)
                VALUES
                  ('place_a_r702', 'A广场', '世界A广场', 'world_a_r702', ?),
                  ('place_b_r702', 'B广场', '世界B广场', 'world_b_r702', ?)
                """,
                (t_alpha, t_beta),
            )
            await conn.execute(
                """
                INSERT INTO rooms (id, place_id, name, description, created_at)
                VALUES
                  ('room_a_r702', 'place_a_r702', 'A厅', '世界A大厅', ?),
                  ('room_a_cafe_r702', 'place_a_r702', 'A咖啡馆', '世界A咖啡馆', ?),
                  ('room_b_r702', 'place_b_r702', 'B厅', '世界B大厅', ?),
                  ('room_b_cafe_r702', 'place_b_r702', 'B咖啡馆', '世界B咖啡馆', ?)
                """,
                (t_alpha, t_alpha, t_beta, t_beta),
            )
            await conn.execute(
                """
                INSERT OR IGNORE INTO characters
                  (id, name, aliases_json, short_bio, persona_text, sort_order, enabled, created_at, updated_at)
                VALUES
                  ('char_b', '苏晚', '["晚晚"]', '咖啡师朋友', '你是{{char}}，小镇上的咖啡师。', 1, 1, ?, ?)
                """,
                (now, now),
            )
            await conn.execute(
                """
                INSERT INTO directed_scenes
                  (scene_id, world_id, initiator_id, target_id, transport, room_id,
                   directive, status, report_status, report_policy, created_at, updated_at)
                VALUES
                  ('scene_r7_02', 'world_a_r702', 'char_a', 'char_b', 'in_person', 'room_a_r702',
                   '确认咖啡机修好了没', 'completed', 'sent', 'always', ?, ?)
                """,
                (t_alpha, t_alpha),
            )
            await conn.execute(
                "UPDATE character_states SET room_id = 'room_a_r702', input_epoch = 7 WHERE character_id = 'char_a'"
            )
        await db.set_config("phone_debounce_enabled", False)

        world_svc = WorldService(db, settings)
        await world_svc.activate_world("world_a_r702")

        # Seed World A directed report on `phone:dm:char_a` (for Part A)
        report_a = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            room_id=None,
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="WORLD_A_REPORT_QUEUED_R702",
            metadata={
                "world_id": "world_a_r702",
                "world_created_at": t_alpha,
                "directed_scene_id": "scene_r7_02",
                "directed_report": True,
            },
        )
        # Seed World A in-person reply in `room:room_a_r702` (for Part B)
        await timeline.append_message(
            channel="in_person",
            room_key="room:room_a_r702",
            room_id="room_a_r702",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="WORLD_A_ROOM_USER_R702",
        )
        in_person_a = await timeline.append_message(
            channel="in_person",
            room_key="room:room_a_r702",
            room_id="room_a_r702",
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="WORLD_A_ROOM_REPLY_R702",
        )

        # Record WS broadcasts to verify Part B emits ZERO message.recalled / message.restored
        ws_events: list[tuple[str, dict[str, Any]]] = []

        class _SpyWSHub:
            async def broadcast(self, event_type: str, payload: dict[str, Any]) -> None:
                ws_events.append((event_type, dict(payload)))

        # [STUB: External LLM]
        llm_calls: list[dict[str, Any]] = []
        world_b_llm_started = asyncio.Event()
        release_world_b_llm = asyncio.Event()

        class _WorldBGatedLLM:
            async def stream_chat(self, **kwargs: Any) -> Any:
                llm_calls.append(dict(kwargs))

                async def _gen() -> Any:
                    yield {"type": "content_delta", "delta": "WORLD_B_ACTIVE_PHONE_OK_R702", "trace_id": "tr_r702_b"}
                    world_b_llm_started.set()
                    await release_world_b_llm.wait()
                    yield {"type": "done", "trace_id": "tr_r702_b"}

                return _gen()

        orch = TurnOrchestrator(
            db=db,
            settings=settings,
            llm_client=_WorldBGatedLLM(),
            prompt_composer=composer,
            timeline_service=timeline,
            ws_hub=_SpyWSHub(),
            burst_delay_fn=lambda _: 0.0,
        )

        # ---- Part A: Queued World A regenerate waiting on admission_lock MUST NOT drain World B active run ----
        pre_lock_validated = asyncio.Event()
        orig_validate = orch._validate_regenerate_target_world_ownership
        validate_calls = 0

        async def _tracking_validate(*args: Any, **kwargs: Any) -> Any:
            nonlocal validate_calls
            validate_calls += 1
            res = await orig_validate(*args, **kwargs)
            if validate_calls == 1:
                pre_lock_validated.set()
            return res

        orch._validate_regenerate_target_world_ownership = _tracking_validate  # type: ignore[method-assign]

        admission_lock = orch._get_room_regenerate_admission_lock("phone:dm:char_a")
        await admission_lock.acquire()
        try:
            stale_regen_task = asyncio.create_task(orch.start_regenerate(int(report_a["id"])))
            await asyncio.wait_for(pre_lock_validated.wait(), timeout=3.0)
            # Yield so stale_regen_task advances past the disabled pre-check and blocks on admission_lock
            for _ in range(5):
                await asyncio.sleep(0)
            assert not stale_regen_task.done()

            # Switch to World B while stale_regen_task is queued on admission_lock!
            await world_svc.activate_world("world_b_r702")
            # Place user and char_a in separate rooms in World B so World B phone DM is valid
            await db.set_config("user_room_id", "room_b_r702")
            await db.execute_write(
                "UPDATE character_states SET room_id = 'room_b_cafe_r702' WHERE character_id = 'char_a'"
            )

            # Start a legitimate World B ordinary phone DM generation in the same room_key `phone:dm:char_a`
            world_b_run, world_b_q = await orch.start_send_turn(
                channel="phone",
                room_key="phone:dm:char_a",
                room_id=None,
                visible_char_ids=["char_a"],
                content="World B 普通手机私聊（不得被过期重生成误杀）",
            )
            await asyncio.wait_for(world_b_llm_started.wait(), timeout=3.0)
            assert not world_b_run.cancel_event.is_set()
        finally:
            admission_lock.release()

        # Queued World A regenerate MUST fail immediately with 409 ERR_CROSS_WORLD_MESSAGE WITHOUT draining!
        with pytest.raises(AppError) as queued_exc:
            await asyncio.wait_for(stale_regen_task, timeout=3.0)
        assert queued_exc.value.code == "ERR_CROSS_WORLD_MESSAGE"
        assert queued_exc.value.status_code == 409

        # World B's active ordinary phone DM generation MUST STILL be alive & uncancelled!
        assert not world_b_run.cancel_event.is_set(), "World B active phone run must NOT be cancelled!"
        assert not world_b_run.stopped
        assert not world_b_run.finished

        # Let World B's phone generation complete cleanly
        release_world_b_llm.set()
        wb_events: list[dict[str, Any]] = []
        while True:
            evt = await asyncio.wait_for(world_b_q.get(), timeout=3.0)
            if evt is None:
                break
            wb_events.append(evt)
        await asyncio.wait_for(world_b_run.done_event.wait(), timeout=3.0)
        await orch.flush_post_turn_tasks(timeout=2.0)

        wb_done = [e for e in wb_events if e.get("type") == "character_done"]
        assert len(wb_done) == 1, f"World B active phone run should finish cleanly, got {wb_events}"
        assert wb_done[0]["content"] == "WORLD_B_ACTIVE_PHONE_OK_R702"

        # Original World A report MUST remain untouched
        rep_after_a = await db.fetchone(
            "SELECT recalled_at FROM timeline_messages WHERE id = ?",
            (int(report_a["id"]),),
        )
        assert rep_after_a is not None and rep_after_a["recalled_at"] is None

        # ---- Part B: World switch at the exact entry of `_atomic_recall_messages_for_regenerate` ----
        orch._validate_regenerate_target_world_ownership = orig_validate  # type: ignore[method-assign]
        await world_svc.activate_world("world_a_r702")

        # Seed a bridge summary for char_a covering `in_person_a["seq"]` to verify ZERO summary invalidation
        summary_key = bridge_summary_config_key("char_a")
        summary_payload = {
            "character_id": "char_a",
            "world_id": "world_a_r702",
            "upto_seq": int(in_person_a["seq"]) + 5,
            "anchor_seq": int(in_person_a["seq"]) + 6,
            "max_group_seq": int(in_person_a["seq"]) + 5,
            "summary_text": "BRIDGE_SUMMARY_MUST_SURVIVE_STALE_RECALL_R702",
            "updated_at": now,
        }
        await db.set_config(summary_key, summary_payload)
        ws_events.clear()
        calls_before_b = len(llm_calls)
        epoch_before_b = int(
            (
                await db.fetchone(
                    "SELECT input_epoch FROM character_states WHERE character_id = 'char_a'"
                )
            )["input_epoch"]
        )

        # Hook `_atomic_recall_messages_for_regenerate` to switch to World B RIGHT before the tx starts
        # (simulating a world switch winning SQLite `_write_lock` right as recall enters write_transaction).
        orig_atomic_recall = orch._atomic_recall_messages_for_regenerate
        switched_on_recall_entry = False

        async def _racing_atomic_recall(*args: Any, **kwargs: Any) -> Any:
            nonlocal switched_on_recall_entry
            if not switched_on_recall_entry:
                switched_on_recall_entry = True
                await world_svc.activate_world("world_b_r702")
            return await orig_atomic_recall(*args, **kwargs)

        orch._atomic_recall_messages_for_regenerate = _racing_atomic_recall  # type: ignore[method-assign]

        with pytest.raises(AppError) as recall_tx_exc:
            await orch.start_regenerate(int(in_person_a["id"]))
        assert recall_tx_exc.value.code == "ERR_STALE_WORLD_INCARNATION"
        assert recall_tx_exc.value.status_code == 409
        assert switched_on_recall_entry is True

        # Verify ZERO recalls, ZERO input_epoch bump, ZERO bridge summary invalidation, ZERO WS recall/restore, ZERO LLM
        row_after_b = await db.fetchone(
            "SELECT recalled_at FROM timeline_messages WHERE id = ?",
            (int(in_person_a["id"]),),
        )
        assert row_after_b is not None and row_after_b["recalled_at"] is None

        epoch_after_b = int(
            (
                await db.fetchone(
                    "SELECT input_epoch FROM character_states WHERE character_id = 'char_a'"
                )
            )["input_epoch"]
        )
        assert epoch_after_b == epoch_before_b, (
            f"input_epoch MUST NOT increment on rejected tx recall: {epoch_before_b} -> {epoch_after_b}"
        )

        summary_after_b = await db.get_config(summary_key, None)
        assert isinstance(summary_after_b, dict)
        assert summary_after_b.get("summary_text") == "BRIDGE_SUMMARY_MUST_SURVIVE_STALE_RECALL_R702"

        recalled_or_restored_ws = [
            et for et, _ in ws_events if et in ("message.recalled", "message.restored")
        ]
        assert recalled_or_restored_ws == [], f"Unexpected WS events: {recalled_or_restored_ws}"
        assert len(llm_calls) == calls_before_b
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 29. Codex R7 P1-R7-03: Concurrent `WorldService.activate_world(world_b)`
#     during `_verify_active_world_incarnation` right before LLM dispatch MUST
#     close the async race window with 0 LLM calls and emit
#     `superseded(reason="stale_world_incarnation")`
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_p1_r7_03_pre_llm_world_verify_closes_concurrent_activate_world_race(
    tmp_path: Path,
) -> None:
    """[STUB: External LLM] Verify P1-R7-03 single-query + sync generation barrier."""
    from app.db.database import get_world_switch_generation
    from app.world.world_service import WorldService

    env = await _init_env(tmp_path)
    db: Database = env["db"]
    settings: Settings = env["settings"]
    timeline: TimelineService = env["timeline"]
    composer: PromptComposer = env["composer"]

    try:
        t_alpha = "2026-09-10T00:00:00.111111Z"
        t_beta = "2026-09-11T00:00:00.222222Z"

        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO worlds (id, name, badge_char, subtitle, created_at, updated_at)
                VALUES
                  ('world_a_r703', '世界A', '甲', 'R7-03世界A', ?, ?),
                  ('world_b_r703', '世界B', '乙', 'R7-03世界B', ?, ?)
                """,
                (t_alpha, t_alpha, t_beta, t_beta),
            )
            await conn.execute(
                """
                INSERT INTO town_places (id, name, description, world_id, created_at)
                VALUES
                  ('place_a_r703', 'A广场', '世界A广场', 'world_a_r703', ?),
                  ('place_b_r703', 'B广场', '世界B广场', 'world_b_r703', ?)
                """,
                (t_alpha, t_beta),
            )
            await conn.execute(
                """
                INSERT INTO rooms (id, place_id, name, description, created_at)
                VALUES
                  ('room_a_r703', 'place_a_r703', 'A厅', '世界A大厅', ?),
                  ('room_b_r703', 'place_b_r703', 'B厅', '世界B大厅', ?)
                """,
                (t_alpha, t_beta),
            )
            await conn.execute(
                "UPDATE character_states SET room_id = 'room_a_r703' WHERE character_id = 'char_a'"
            )

        world_svc = WorldService(db, settings)
        await world_svc.activate_world("world_a_r703")

        # [STUB: External LLM]
        llm_calls: list[dict[str, Any]] = []

        class _ZeroCallSpyLLM:
            async def stream_chat(self, **kwargs: Any) -> Any:
                llm_calls.append(dict(kwargs))

                async def _gen() -> Any:
                    yield {"type": "content_delta", "delta": "MUST_NEVER_CALL_LLM_R703", "trace_id": "tr_r703"}
                    yield {"type": "done", "trace_id": "tr_r703"}

                return _gen()

        orch = TurnOrchestrator(
            db=db,
            settings=settings,
            llm_client=_ZeroCallSpyLLM(),
            prompt_composer=composer,
            timeline_service=timeline,
            burst_delay_fn=lambda _: 0.0,
        )

        # Track PromptComposer.build completion so we ONLY arm the race hook on the
        # FINAL pre-LLM `_verify_active_world_incarnation` call (right after prompt build!).
        orig_build = composer.build
        prompt_built = False

        async def _mark_build(*args: Any, **kwargs: Any) -> Any:
            nonlocal prompt_built
            res = await orig_build(*args, **kwargs)
            prompt_built = True
            return res

        composer.build = _mark_build  # type: ignore[method-assign]

        orig_fetchone = db.fetchone
        race_mode: str = "after_sql_before_return"
        race_triggered = False
        verify_sql_count = 0
        gen_observed_before: int | None = None
        gen_observed_after: int | None = None

        async def _racing_fetchone(sql: str, params: Any = ()) -> Any:
            nonlocal race_triggered, verify_sql_count, gen_observed_before, gen_observed_after
            is_verify_query = prompt_built and "active_world_json" in sql
            if is_verify_query:
                verify_sql_count += 1
            if is_verify_query and not race_triggered:
                race_triggered = True
                gen_observed_before = get_world_switch_generation(db)
                if race_mode == "before_sql":
                    await world_svc.activate_world("world_b_r703")
                    gen_observed_after = get_world_switch_generation(db)
                    return await orig_fetchone(sql, params)
                # Worst-case WAL snapshot race: SQLite read ALREADY returns World A,
                # and concurrent `WorldService.activate_world("world_b_r703")` runs BEFORE
                # `fetchone` returns to `_verify_active_world_incarnation`!
                stale_world_a_row = await orig_fetchone(sql, params)
                await world_svc.activate_world("world_b_r703")
                gen_observed_after = get_world_switch_generation(db)
                return stale_world_a_row
            return await orig_fetchone(sql, params)

        db.fetchone = _racing_fetchone  # type: ignore[method-assign]

        # ---- Ordering 1: Worst-case snapshot race (SQL sees World A, activate_world runs mid-await) ----
        run_1, q_1 = await orch.start_send_turn(
            channel="in_person",
            room_key="room:room_a_r703",
            room_id="room_a_r703",
            visible_char_ids=["char_a"],
            content="当面聊最终校验并发切世界（快照竞态）",
        )
        events_1: list[dict[str, Any]] = []
        while True:
            evt = await asyncio.wait_for(q_1.get(), timeout=3.0)
            if evt is None:
                break
            events_1.append(evt)
        await asyncio.wait_for(run_1.done_event.wait(), timeout=3.0)
        await orch.flush_post_turn_tasks(timeout=2.0)

        assert race_triggered is True, "Pre-LLM _verify_active_world_incarnation must have executed"
        assert verify_sql_count == 1, (
            f"_verify_active_world_incarnation must use a SINGLE SQLite query, got {verify_sql_count}"
        )
        assert gen_observed_before is not None and gen_observed_after is not None
        assert gen_observed_after > gen_observed_before, (
            f"WorldService.activate_world must bump generation: {gen_observed_before} -> {gen_observed_after}"
        )
        assert llm_calls == [], f"Expected 0 LLM calls on concurrent world switch, got {len(llm_calls)}"
        assert any(
            e.get("type") == "superseded" and e.get("reason") == "stale_world_incarnation"
            for e in events_1
        ), f"Expected superseded(stale_world_incarnation), got {events_1}"
        assert not any(e.get("type") == "character_done" for e in events_1)

        char_rows_1 = await orig_fetchone(
            "SELECT COUNT(*) AS cnt FROM timeline_messages WHERE room_key = 'room:room_a_r703' AND sender_type = 'character'"
        )
        assert int(char_rows_1["cnt"]) == 0

        # ---- Ordering 2: activate_world(world_b) runs BEFORE the single SQLite verify query ----
        db.fetchone = orig_fetchone  # type: ignore[method-assign]
        await world_svc.activate_world("world_a_r703")
        async with db.write_transaction() as conn:
            await conn.execute(
                "UPDATE character_states SET room_id = 'room_a_r703' WHERE character_id = 'char_a'"
            )
        prompt_built = False
        race_mode = "before_sql"
        race_triggered = False
        verify_sql_count = 0
        db.fetchone = _racing_fetchone  # type: ignore[method-assign]

        run_2, q_2 = await orch.start_send_turn(
            channel="in_person",
            room_key="room:room_a_r703",
            room_id="room_a_r703",
            visible_char_ids=["char_a"],
            content="当面聊最终校验并发切世界（查库前切换）",
        )
        events_2: list[dict[str, Any]] = []
        while True:
            evt = await asyncio.wait_for(q_2.get(), timeout=3.0)
            if evt is None:
                break
            events_2.append(evt)
        await asyncio.wait_for(run_2.done_event.wait(), timeout=3.0)
        await orch.flush_post_turn_tasks(timeout=2.0)

        assert race_triggered is True
        assert verify_sql_count == 1
        assert llm_calls == [], f"Expected 0 LLM calls in ordering 2, got {len(llm_calls)}"
        assert any(
            e.get("type") == "superseded" and e.get("reason") == "stale_world_incarnation"
            for e in events_2
        ), f"Expected superseded(stale_world_incarnation), got {events_2}"
        assert not any(e.get("type") == "character_done" for e in events_2)

        char_rows_2 = await orig_fetchone(
            "SELECT COUNT(*) AS cnt FROM timeline_messages WHERE room_key = 'room:room_a_r703' AND sender_type = 'character'"
        )
        assert int(char_rows_2["cnt"]) == 0
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 30. Codex R8 P1-R8-01: Ordinary shared phone user DM regenerate MUST NOT
#     sweep/recall a World A directed report on `phone:dm:*` (provenance-class
#     parity), AND `_atomic_recall_messages_for_regenerate` independently
#     enforces row provenance inside the SQLite write transaction.
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_p1_r8_01_shared_user_dm_regenerate_preserves_world_directed_report(
    tmp_path: Path,
) -> None:
    """[STUB: External LLM] Verify P1-R8-01 provenance-class parity & tx guard."""
    import contextlib
    import functools
    from app.world.world_service import WorldService

    env = await _init_env(tmp_path)
    db: Database = env["db"]
    settings: Settings = env["settings"]
    timeline: TimelineService = env["timeline"]
    composer: PromptComposer = env["composer"]

    try:
        t_alpha = "2026-09-12T00:00:00.111111Z"
        t_beta = "2026-09-13T00:00:00.222222Z"
        now = utc_now_iso()

        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO worlds (id, name, badge_char, subtitle, created_at, updated_at)
                VALUES
                  ('world_a_r801', '世界A', '甲', 'R8-01世界A', ?, ?),
                  ('world_b_r801', '世界B', '乙', 'R8-01世界B', ?, ?)
                """,
                (t_alpha, t_alpha, t_beta, t_beta),
            )
            await conn.execute(
                """
                INSERT INTO town_places (id, name, description, world_id, created_at)
                VALUES
                  ('place_a_r801', 'A广场', '世界A广场', 'world_a_r801', ?),
                  ('place_b_r801', 'B广场', '世界B广场', 'world_b_r801', ?)
                """,
                (t_alpha, t_beta),
            )
            await conn.execute(
                """
                INSERT INTO rooms (id, place_id, name, description, created_at)
                VALUES
                  ('room_a_r801', 'place_a_r801', 'A厅', '世界A大厅', ?),
                  ('room_a_cafe_r801', 'place_a_r801', 'A咖啡馆', '世界A咖啡馆', ?),
                  ('room_b_r801', 'place_b_r801', 'B厅', '世界B大厅', ?),
                  ('room_b_cafe_r801', 'place_b_r801', 'B咖啡馆', '世界B咖啡馆', ?)
                """,
                (t_alpha, t_alpha, t_beta, t_beta),
            )
            await conn.execute(
                """
                INSERT OR IGNORE INTO characters
                  (id, name, aliases_json, short_bio, persona_text, sort_order, enabled, created_at, updated_at)
                VALUES
                  ('char_b', '苏晚', '["晚晚"]', '咖啡师朋友', '你是{{char}}，小镇上的咖啡师。', 1, 1, ?, ?)
                """,
                (now, now),
            )
            await conn.execute(
                """
                INSERT INTO directed_scenes
                  (scene_id, world_id, initiator_id, target_id, transport, room_id,
                   directive, status, report_status, report_policy, created_at, updated_at)
                VALUES
                  ('scene_r8_01', 'world_a_r801', 'char_a', 'char_b', 'in_person', 'room_a_r801',
                   '去问问苏晚手冲豆到了没有', 'completed', 'sent', 'always', ?, ?)
                """,
                (t_alpha, t_alpha),
            )
            await conn.execute(
                "UPDATE character_states SET room_id = 'room_a_cafe_r801' WHERE character_id = 'char_a'"
            )
        await db.set_config("phone_debounce_enabled", False)
        await db.set_config("phone_casual_mode", True)

        world_svc = WorldService(db, settings)
        await world_svc.activate_world("world_a_r801")
        await db.set_config("user_room_id", "room_a_r801")
        await db.execute_write(
            "UPDATE character_states SET room_id = 'room_a_cafe_r801' WHERE character_id = 'char_a'"
        )

        # Seed an ordinary untagged shared user DM followed by a World A directed report on `phone:dm:char_a`.
        shared_user_dm = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            room_id=None,
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="SHARED_USER_DM_R801",
        )
        assert shared_user_dm["metadata"] is None

        report_a = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            room_id=None,
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="WORLD_A_DIRECTED_REPORT_R801",
            metadata={
                "world_id": "world_a_r801",
                "world_created_at": t_alpha,
                "directed_scene_id": "scene_r8_01",
                "directed_report": True,
            },
        )

        # [STUB: External LLM]
        llm_calls: list[dict[str, Any]] = []

        class _SimpleReplyLLM:
            async def stream_chat(self, **kwargs: Any) -> Any:
                llm_calls.append(dict(kwargs))

                async def _gen() -> Any:
                    yield {
                        "type": "content_delta",
                        "delta": "SHARED_DM_REGEN_NEW_REPLY_R801",
                        "trace_id": f"tr_r801_{len(llm_calls)}",
                    }
                    yield {"type": "done", "trace_id": f"tr_r801_{len(llm_calls)}"}

                return _gen()

        orch = TurnOrchestrator(
            db=db,
            settings=settings,
            llm_client=_SimpleReplyLLM(),
            prompt_composer=composer,
            timeline_service=timeline,
            burst_delay_fn=lambda _: 0.0,
        )

        # ---- Subcase 1: Write-lock queued activate_world(World B) + regenerate ordinary shared user DM ----
        # Hold SQLite `_write_lock` so `activate_world(World B)` queues FIRST, then `start_regenerate`
        # queues SECOND; verify World A directed report is NEVER recalled and keeps original metadata.
        regen_reached_bump = asyncio.Event()
        release_regen_bump = asyncio.Event()
        switch_tx_queued = asyncio.Event()
        bump_tx_queued = asyncio.Event()

        orig_bump = timeline.bump_input_epoch
        orig_write_tx = db.write_transaction
        tx_enter_count = 0

        @functools.wraps(orig_bump)
        async def _gated_bump(*args: Any, **kwargs: Any) -> Any:
            regen_reached_bump.set()
            await release_regen_bump.wait()
            return await orig_bump(*args, **kwargs)

        @contextlib.asynccontextmanager
        async def _tracking_write_tx():
            nonlocal tx_enter_count
            tx_enter_count += 1
            if tx_enter_count == 1:
                switch_tx_queued.set()
            elif tx_enter_count == 2:
                bump_tx_queued.set()
            async with orig_write_tx() as conn:
                yield conn

        timeline.bump_input_epoch = _gated_bump  # type: ignore[method-assign]
        await db._write_lock.acquire()
        try:
            regen_task = asyncio.create_task(orch.start_regenerate(int(shared_user_dm["id"])))
            await asyncio.wait_for(regen_reached_bump.wait(), timeout=3.0)

            db.write_transaction = _tracking_write_tx  # type: ignore[method-assign]
            switch_task = asyncio.create_task(world_svc.activate_world("world_b_r801"))
            await asyncio.wait_for(switch_tx_queued.wait(), timeout=3.0)
            await asyncio.sleep(0)

            release_regen_bump.set()
            await asyncio.wait_for(bump_tx_queued.wait(), timeout=3.0)
            await asyncio.sleep(0)
        finally:
            db.write_transaction = orig_write_tx  # type: ignore[method-assign]
            timeline.bump_input_epoch = orig_bump  # type: ignore[method-assign]
            db._write_lock.release()

        await asyncio.wait_for(switch_task, timeout=3.0)
        # Ensure user and char_a remain in separate rooms in World B if needed; note phone check already passed.
        regen_run, regen_q = await asyncio.wait_for(regen_task, timeout=3.0)

        regen_events: list[dict[str, Any]] = []
        while True:
            evt = await asyncio.wait_for(regen_q.get(), timeout=3.0)
            if evt is None:
                break
            regen_events.append(evt)
        await asyncio.wait_for(regen_run.done_event.wait(), timeout=3.0)
        await orch.flush_post_turn_tasks(timeout=2.0)

        done_evts = [e for e in regen_events if e.get("type") == "character_done"]
        assert len(done_evts) == 1, f"Ordinary shared DM regenerate should succeed, got {regen_events}"
        new_shared_reply_id = int(done_evts[0]["message_id"])
        new_shared_reply = await timeline.get_message(new_shared_reply_id)
        assert new_shared_reply is not None
        assert new_shared_reply["content"] == "SHARED_DM_REGEN_NEW_REPLY_R801"
        assert new_shared_reply["metadata"] is None

        # CRITICAL P1-R8-01 assertion: World A directed report MUST be untouched with original metadata!
        report_after = await timeline.get_message(int(report_a["id"]))
        assert report_after is not None
        assert report_after["recalled_at"] is None, (
            f"World A directed report MUST NOT be recalled during ordinary shared user DM regen: {report_after}"
        )
        assert isinstance(report_after["metadata"], dict)
        assert report_after["metadata"].get("world_id") == "world_a_r801"
        assert report_after["metadata"].get("world_created_at") == t_alpha
        assert report_after["metadata"].get("directed_scene_id") == "scene_r8_01"
        assert report_after["metadata"].get("directed_report") is True

        # ---- Subcase 2: Direct `_atomic_recall_messages_for_regenerate(..., world_guarded=False)` ----
        # Even if a caller directly passes a directed report ID with `world_guarded=False`,
        # the SQLite write transaction MUST independently reject it with 409 and ZERO side effects.
        summary_key = bridge_summary_config_key("char_a")
        await db.set_config(
            summary_key,
            {
                "character_id": "char_a",
                "world_id": "world_b_r801",
                "upto_seq": int(report_a["seq"]) + 10,
                "anchor_seq": int(report_a["seq"]) + 11,
                "max_group_seq": int(report_a["seq"]) + 10,
                "summary_text": "BRIDGE_SUMMARY_MUST_SURVIVE_R801",
                "updated_at": now,
            },
        )
        epoch_before = int(
            (
                await db.fetchone(
                    "SELECT input_epoch FROM character_states WHERE character_id = 'char_a'"
                )
            )["input_epoch"]
        )

        with pytest.raises(AppError) as unguarded_exc:
            await orch._atomic_recall_messages_for_regenerate(
                room_key="phone:dm:char_a",
                message_ids=[int(report_a["id"])],
                world_guarded=False,
            )
        assert unguarded_exc.value.code == "ERR_STALE_WORLD_INCARNATION"
        assert unguarded_exc.value.status_code == 409

        report_after_direct = await timeline.get_message(int(report_a["id"]))
        assert report_after_direct is not None and report_after_direct["recalled_at"] is None
        epoch_after = int(
            (
                await db.fetchone(
                    "SELECT input_epoch FROM character_states WHERE character_id = 'char_a'"
                )
            )["input_epoch"]
        )
        assert epoch_after == epoch_before
        summary_after = await db.get_config(summary_key, None)
        assert isinstance(summary_after, dict)
        assert summary_after.get("summary_text") == "BRIDGE_SUMMARY_MUST_SURVIVE_R801"

        # ---- Subcase 3: Direct world-guarded phone recall rejects ordinary shared phone row ----
        with pytest.raises(AppError) as guarded_mix_exc:
            await orch._atomic_recall_messages_for_regenerate(
                room_key="phone:dm:char_a",
                message_ids=[new_shared_reply_id],
                expected_world_id="world_b_r801",
                expected_world_created_at=t_beta,
                world_guarded=True,
            )
        assert guarded_mix_exc.value.code == "ERR_STALE_WORLD_INCARNATION"
        assert guarded_mix_exc.value.status_code == 409

        shared_reply_after = await timeline.get_message(new_shared_reply_id)
        assert shared_reply_after is not None and shared_reply_after["recalled_at"] is None
        epoch_after_mix = int(
            (
                await db.fetchone(
                    "SELECT input_epoch FROM character_states WHERE character_id = 'char_a'"
                )
            )["input_epoch"]
        )
        assert epoch_after_mix == epoch_before

        # ---- Subcase 4: Character burst_group_id sibling provenance-class parity ----
        await world_svc.activate_world("world_a_r801")
        await db.set_config("user_room_id", "room_a_r801")
        await db.execute_write(
            "UPDATE character_states SET room_id = 'room_a_cafe_r801' WHERE character_id = 'char_a'"
        )
        shared_burst_msg = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            room_id=None,
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="SHARED_BURST_MSG_R801",
            metadata={"burst_group_id": "bg_parity_r801"},
        )
        world_burst_report = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            room_id=None,
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="WORLD_A_BURST_REPORT_R801",
            metadata={
                "world_id": "world_a_r801",
                "world_created_at": t_alpha,
                "directed_scene_id": "scene_r8_01",
                "directed_report": True,
                "burst_group_id": "bg_parity_r801",
            },
        )
        burst_run, burst_q = await orch.start_regenerate(int(shared_burst_msg["id"]))
        while True:
            evt = await asyncio.wait_for(burst_q.get(), timeout=3.0)
            if evt is None:
                break
        await asyncio.wait_for(burst_run.done_event.wait(), timeout=3.0)
        await orch.flush_post_turn_tasks(timeout=2.0)

        shared_burst_after = await timeline.get_message(int(shared_burst_msg["id"]))
        world_burst_after = await timeline.get_message(int(world_burst_report["id"]))
        assert shared_burst_after is not None and shared_burst_after["recalled_at"] is not None
        assert world_burst_after is not None and world_burst_after["recalled_at"] is None
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 31. Codex R8 P1-R8-02: No-reply regenerate path MUST validate world
#     incarnation and increment `input_epoch` atomically inside ONE SQLite
#     write transaction so a write-lock-queued `activate_world(World B)`
#     returns 409 and leaves World B's `input_epoch == 0` untouched.
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_p1_r8_02_no_reply_regenerate_world_switch_write_lock_preserves_epoch(
    tmp_path: Path,
) -> None:
    """[STUB: External LLM] Verify P1-R8-02 atomic tx world check in bump_input_epoch."""
    import contextlib
    import functools
    from app.world.world_service import WorldService

    env = await _init_env(tmp_path)
    db: Database = env["db"]
    settings: Settings = env["settings"]
    timeline: TimelineService = env["timeline"]
    composer: PromptComposer = env["composer"]

    try:
        t_alpha = "2026-09-14T00:00:00.111111Z"
        t_beta = "2026-09-15T00:00:00.222222Z"

        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO worlds (id, name, badge_char, subtitle, created_at, updated_at)
                VALUES
                  ('world_a_r802', '世界A', '甲', 'R8-02世界A', ?, ?),
                  ('world_b_r802', '世界B', '乙', 'R8-02世界B', ?, ?)
                """,
                (t_alpha, t_alpha, t_beta, t_beta),
            )
            await conn.execute(
                """
                INSERT INTO town_places (id, name, description, world_id, created_at)
                VALUES
                  ('place_a_r802', 'A广场', '世界A广场', 'world_a_r802', ?),
                  ('place_b_r802', 'B广场', '世界B广场', 'world_b_r802', ?)
                """,
                (t_alpha, t_beta),
            )
            await conn.execute(
                """
                INSERT INTO rooms (id, place_id, name, description, created_at)
                VALUES
                  ('room_a_r802', 'place_a_r802', 'A厅', '世界A大厅', ?),
                  ('room_b_r802', 'place_b_r802', 'B厅', '世界B大厅', ?)
                """,
                (t_alpha, t_beta),
            )
            await conn.execute(
                "UPDATE character_states SET room_id = 'room_a_r802', input_epoch = 0 WHERE character_id = 'char_a'"
            )

        world_svc = WorldService(db, settings)
        await world_svc.activate_world("world_a_r802")
        # Reset input_epoch explicitly to 0 after initial setup so any unwanted bump is unmistakable.
        await db.execute_write(
            "UPDATE character_states SET room_id = 'room_a_r802', input_epoch = 0 WHERE character_id = 'char_a'"
        )

        # Seed a World A in-person user message with ZERO character replies after it (`if not target_char_ids:` path).
        user_msg_a = await timeline.append_message(
            channel="in_person",
            room_key="room:room_a_r802",
            room_id="room_a_r802",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="WORLD_A_NO_REPLY_USER_MSG_R802",
        )
        # Re-zero input_epoch right before the race so World B starts cleanly at input_epoch == 0.
        await db.execute_write(
            "UPDATE character_states SET input_epoch = 0 WHERE character_id = 'char_a'"
        )

        # [STUB: External LLM]
        llm_calls: list[dict[str, Any]] = []

        class _NeverCallLLM:
            async def stream_chat(self, **kwargs: Any) -> Any:
                llm_calls.append(dict(kwargs))

                async def _gen() -> Any:
                    yield {"type": "content_delta", "delta": "MUST_NOT_RUN_R802", "trace_id": "tr_r802"}
                    yield {"type": "done", "trace_id": "tr_r802"}

                return _gen()

        orch = TurnOrchestrator(
            db=db,
            settings=settings,
            llm_client=_NeverCallLLM(),
            prompt_composer=composer,
            timeline_service=timeline,
            burst_delay_fn=lambda _: 0.0,
        )

        regen_reached_bump = asyncio.Event()
        release_regen_bump = asyncio.Event()
        switch_tx_queued = asyncio.Event()
        bump_tx_queued = asyncio.Event()

        orig_bump = timeline.bump_input_epoch
        orig_write_tx = db.write_transaction
        tx_enter_count = 0

        @functools.wraps(orig_bump)
        async def _gated_bump(*args: Any, **kwargs: Any) -> Any:
            regen_reached_bump.set()
            await release_regen_bump.wait()
            return await orig_bump(*args, **kwargs)

        @contextlib.asynccontextmanager
        async def _tracking_write_tx():
            nonlocal tx_enter_count
            tx_enter_count += 1
            if tx_enter_count == 1:
                switch_tx_queued.set()
            elif tx_enter_count == 2:
                bump_tx_queued.set()
            async with orig_write_tx() as conn:
                yield conn

        timeline.bump_input_epoch = _gated_bump  # type: ignore[method-assign]
        await db._write_lock.acquire()
        try:
            regen_task = asyncio.create_task(orch.start_regenerate(int(user_msg_a["id"])))
            await asyncio.wait_for(regen_reached_bump.wait(), timeout=3.0)

            db.write_transaction = _tracking_write_tx  # type: ignore[method-assign]
            switch_task = asyncio.create_task(world_svc.activate_world("world_b_r802"))
            await asyncio.wait_for(switch_tx_queued.wait(), timeout=3.0)
            await asyncio.sleep(0)

            release_regen_bump.set()
            await asyncio.wait_for(bump_tx_queued.wait(), timeout=3.0)
            await asyncio.sleep(0)
        finally:
            db.write_transaction = orig_write_tx  # type: ignore[method-assign]
            timeline.bump_input_epoch = orig_bump  # type: ignore[method-assign]
            db._write_lock.release()

        await asyncio.wait_for(switch_task, timeout=3.0)
        with pytest.raises(AppError) as stale_exc:
            await asyncio.wait_for(regen_task, timeout=3.0)
        assert stale_exc.value.code == "ERR_STALE_WORLD_INCARNATION"
        assert stale_exc.value.status_code == 409

        # CRITICAL P1-R8-02 assertion: World B character's input_epoch MUST remain 0, 0 runs, 0 LLM calls!
        epoch_after = int(
            (
                await db.fetchone(
                    "SELECT input_epoch FROM character_states WHERE character_id = 'char_a'"
                )
            )["input_epoch"]
        )
        assert epoch_after == 0, f"World B char_a input_epoch MUST remain 0, got {epoch_after}"
        assert llm_calls == [], f"Expected 0 LLM calls after stale no-reply regen, got {len(llm_calls)}"
        assert orch._room_runs.get("room:room_a_r802", []) == []

        # Bonus check: `_restore_recalled_messages_for_run` restores a recalled World A message cleanly
        # while skipping `input_epoch + 1` when active world is already World B.
        recalled_now = utc_now_iso()
        await db.execute_write(
            "UPDATE timeline_messages SET recalled_at = ? WHERE id = ?",
            (recalled_now, int(user_msg_a["id"])),
        )
        restored = await orch._restore_recalled_messages_for_run(
            run=None,
            room_key="room:room_a_r802",
            message_ids=[int(user_msg_a["id"])],
            affected_char_ids=["char_a"],
            image_links=[],
            expected_world_id="world_a_r802",
            expected_world_created_at=t_alpha,
        )
        assert len(restored) == 1
        assert int(restored[0]["id"]) == int(user_msg_a["id"])
        assert restored[0]["recalled_at"] is None
        epoch_after_restore = int(
            (
                await db.fetchone(
                    "SELECT input_epoch FROM character_states WHERE character_id = 'char_a'"
                )
            )["input_epoch"]
        )
        assert epoch_after_restore == 0, (
            f"Cross-world restore MUST NOT bump World B input_epoch: got {epoch_after_restore}"
        )
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 32. Codex R8 P1-R8-03 (TurnOrchestrator side): `_generate_single_character_reply`
#     propagates `pre_request_guard` into `stream_chat`, blocks upstream dispatch
#     when `WorldService.activate_world(World B)` runs inside `stream_chat`
#     (simulating route resolution), and yields `superseded` rather than `error`.
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_p1_r8_03_orchestrator_propagates_pre_request_guard_and_yields_superseded(
    tmp_path: Path,
) -> None:
    """[STUB: External LLM] Verify P1-R8-03 pre_request_guard propagation & superseded handling."""
    import inspect
    from app.world.world_service import WorldService

    env = await _init_env(tmp_path)
    db: Database = env["db"]
    settings: Settings = env["settings"]
    timeline: TimelineService = env["timeline"]
    composer: PromptComposer = env["composer"]

    try:
        t_alpha = "2026-09-16T00:00:00.111111Z"
        t_beta = "2026-09-17T00:00:00.222222Z"

        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO worlds (id, name, badge_char, subtitle, created_at, updated_at)
                VALUES
                  ('world_a_r803', '世界A', '甲', 'R8-03世界A', ?, ?),
                  ('world_b_r803', '世界B', '乙', 'R8-03世界B', ?, ?)
                """,
                (t_alpha, t_alpha, t_beta, t_beta),
            )
            await conn.execute(
                """
                INSERT INTO town_places (id, name, description, world_id, created_at)
                VALUES
                  ('place_a_r803', 'A广场', '世界A广场', 'world_a_r803', ?),
                  ('place_b_r803', 'B广场', '世界B广场', 'world_b_r803', ?)
                """,
                (t_alpha, t_beta),
            )
            await conn.execute(
                """
                INSERT INTO rooms (id, place_id, name, description, created_at)
                VALUES
                  ('room_a_r803', 'place_a_r803', 'A厅', '世界A大厅', ?),
                  ('room_a_cafe_r803', 'place_a_r803', 'A咖啡馆', '世界A咖啡馆', ?),
                  ('room_b_r803', 'place_b_r803', 'B厅', '世界B大厅', ?),
                  ('room_b_cafe_r803', 'place_b_r803', 'B咖啡馆', '世界B咖啡馆', ?)
                """,
                (t_alpha, t_alpha, t_beta, t_beta),
            )
            await conn.execute(
                "UPDATE character_states SET room_id = 'room_a_r803' WHERE character_id = 'char_a'"
            )
        await db.set_config("phone_debounce_enabled", False)

        world_svc = WorldService(db, settings)
        await world_svc.activate_world("world_a_r803")
        await db.execute_write(
            "UPDATE character_states SET room_id = 'room_a_r803' WHERE character_id = 'char_a'"
        )

        # [STUB: External LLM] Mirrors production async-generator `LLMClient.stream_chat`:
        # executes async route resolution (where World B activates) BEFORE firing `pre_request_guard()`.
        received_guards: list[Any] = []
        dispatched_requests: list[dict[str, Any]] = []
        switch_target_world: str | None = "world_b_r803"

        class _GuardAwareStreamLLM:
            async def stream_chat(
                self,
                *,
                purpose: str = "chat_main",
                system_prompt: str = "",
                messages: list[dict[str, Any]] | None = None,
                pre_request_guard: Any = None,
                **kwargs: Any,
            ) -> Any:
                received_guards.append(pre_request_guard)

                async def _gen() -> Any:
                    # Simulate async resolve_route() during which active world switches!
                    if switch_target_world is not None:
                        await world_svc.activate_world(switch_target_world)
                    if pre_request_guard is not None:
                        res = pre_request_guard()
                        if inspect.isawaitable(res):
                            await res
                    dispatched_requests.append(
                        {"purpose": purpose, "message_count": len(messages or [])}
                    )
                    yield {
                        "type": "content_delta",
                        "delta": "DISPATCHED_REPLY_R803",
                        "trace_id": f"tr_r803_{len(dispatched_requests)}",
                    }
                    yield {"type": "done", "trace_id": f"tr_r803_{len(dispatched_requests)}"}

                return _gen()

        orch = TurnOrchestrator(
            db=db,
            settings=settings,
            llm_client=_GuardAwareStreamLLM(),
            prompt_composer=composer,
            timeline_service=timeline,
            burst_delay_fn=lambda _: 0.0,
        )

        # ---- Subcase 1: World-guarded in-person turn aborts via pre_request_guard with 0 dispatches ----
        run_1, q_1 = await orch.start_send_turn(
            channel="in_person",
            room_key="room:room_a_r803",
            room_id="room_a_r803",
            visible_char_ids=["char_a"],
            content="世界A当面聊（路由解析期切世界）",
        )
        events_1: list[dict[str, Any]] = []
        while True:
            evt = await asyncio.wait_for(q_1.get(), timeout=3.0)
            if evt is None:
                break
            events_1.append(evt)
        await asyncio.wait_for(run_1.done_event.wait(), timeout=3.0)
        await orch.flush_post_turn_tasks(timeout=2.0)

        assert len(received_guards) == 1
        assert callable(received_guards[0]), (
            "TurnOrchestrator MUST propagate callable pre_request_guard to stream_chat for world-guarded turns"
        )
        assert dispatched_requests == [], (
            f"Upstream dispatch MUST be blocked (0 requests) when world switches before guard, got {dispatched_requests}"
        )
        assert any(
            e.get("type") == "superseded" and e.get("reason") == "stale_world_incarnation"
            for e in events_1
        ), f"Expected superseded(reason='stale_world_incarnation'), got {events_1}"
        assert not any(e.get("type") == "error" for e in events_1), (
            f"MUST NOT yield error event on ERR_STALE_WORLD_INCARNATION, got {events_1}"
        )
        assert not any(e.get("type") == "character_done" for e in events_1)

        char_rows_1 = await db.fetchone(
            "SELECT COUNT(*) AS cnt FROM timeline_messages WHERE room_key = 'room:room_a_r803' AND sender_type = 'character'"
        )
        assert int(char_rows_1["cnt"]) == 0

        # ---- Subcase 2: Positive control — ordinary shared phone DM remains exempt (pre_request_guard=None) ----
        await db.set_config("user_room_id", "room_b_r803")
        await db.execute_write(
            "UPDATE character_states SET room_id = 'room_b_cafe_r803' WHERE character_id = 'char_a'"
        )
        switch_target_world = "world_a_r803"

        run_2, q_2 = await orch.start_send_turn(
            channel="phone",
            room_key="phone:dm:char_a",
            room_id=None,
            visible_char_ids=["char_a"],
            content="普通共享手机私聊正控（保持跨世界豁免）",
        )
        events_2: list[dict[str, Any]] = []
        while True:
            evt = await asyncio.wait_for(q_2.get(), timeout=3.0)
            if evt is None:
                break
            events_2.append(evt)
        await asyncio.wait_for(run_2.done_event.wait(), timeout=3.0)
        await orch.flush_post_turn_tasks(timeout=2.0)

        assert len(received_guards) == 2
        assert received_guards[1] is None, (
            "Ordinary shared phone DM MUST pass pre_request_guard=None to preserve cross-world exemption"
        )
        assert len(dispatched_requests) == 1
        assert any(e.get("type") == "character_done" for e in events_2)
        assert not any(e.get("type") == "error" for e in events_2)
    finally:
        await db.close()

