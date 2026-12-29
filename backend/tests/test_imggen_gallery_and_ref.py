"""Unit & integration tests for Bug #4 chat image intent/auto-mode, NAI director_reference
character reference protocol & safe 400/422 degradation, backend_override strict validation,
and image generation gallery API (pagination, filtering, pinning, attachment stripping).

All external HTTP calls and LLM completions use explicit ``[STUB]`` transports/clients.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import sqlite3
import struct
import zipfile
import zlib
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

import httpx
import pytest

from app.config import AppError, Settings
from app.db.database import Database, utc_now_iso
from app.image_gen.base import ImageGenError
from app.image_gen.chat_image import (
    detect_chat_image_intent,
    generate_for_chat_message,
    generate_image_for_message,
    resolve_chat_image_target,
)
from app.image_gen.nai_native import NaiNativeProvider, _is_nai_v5_model
from app.image_gen.types import ImageGenRequest, NaiNativeConfig

TEST_PASSWORD = "GalleryRefTestPassword!2026"


# ---------------------------------------------------------------------------
# Deterministic PNG / ZIP helpers
# ---------------------------------------------------------------------------


def _make_png(width: int = 16, height: int = 24, rgb: tuple[int, int, int] = (205, 118, 92)) -> bytes:
    """Build a valid minimal RGB PNG with controllable dimensions."""

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    row = bytes([0]) + bytes(rgb) * width
    idat = zlib.compress(row * height, level=0)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def _make_zip(entries: list[tuple[str, bytes]]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries:
            zf.writestr(name, data)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# 1. Bug #4: 0ms intent detection, blacklist, follow-up context & reply_to
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "channel", "expected_mode"),
    [
        ("白桃今天穿啥衣服，拍一张我看看", None, "selfie"),
        ("白桃今天穿啥衣服，拍一张我看看", "phone", "selfie"),
        ("白桃今天穿啥衣服，拍一张我看看", "in_person", "selfie"),
        ("拍一张", "phone", "selfie"),
        ("拍张照", "phone", "selfie"),
        ("拍个照", "phone", "selfie"),
        ("拍一张照", "phone:char_a", "selfie"),
        ("拍一张照片", "phone", "selfie"),
        ("拍照给我", "phone", "selfie"),
        ("发张照", "phone", "selfie"),
        ("发照片", "phone", "selfie"),
        ("发一张照", "phone", "selfie"),
        ("发一张照片", "in_person", "selfie"),
        ("来张照", "phone", "selfie"),
        ("来张照片", "phone", "selfie"),
        ("拍给我看", "in_person", "selfie"),
        ("拍给我看看", "in_person", "selfie"),
        ("照一张", "phone", "selfie"),
        ("发个自拍", "in_person", "selfie"),
        ("拍个自拍", "in_person", "selfie"),
        ("看看你穿了什么", "phone", "selfie"),
        ("今天穿啥呢拍一张", "in_person", "selfie"),
        ("你穿什么裙子呀，快拍给我", "in_person", "selfie"),
        ("对镜拍个照吧", "in_person", "selfie"),
        ("拍个照", "in_person", "scene"),
        ("画一张窗边的咖啡馆", "in_person", "scene"),
    ],
)
def test_bug4_detect_intent_natural_photo_and_channel_modes(
    text: str,
    channel: str | None,
    expected_mode: str,
) -> None:
    mode, reason = detect_chat_image_intent(text, channel=channel)
    assert mode == expected_mode, f"for {text!r} (channel={channel!r}), got {(mode, reason)!r}"
    assert reason.startswith(f"{expected_mode}:")


@pytest.mark.parametrize(
    "text",
    [
        "拍拍头",
        "拍了拍你的肩膀",
        "拍头",
        "拍肩",
        "拍背",
        "拍桌",
        "拍手",
        "拍马屁",
        "拍电影",
        "拍视频",
        "节拍真准",
        "我们真合拍",
        "羽毛球拍",
        "苍蝇拍",
        "你拍照技术真好",
        "穿什么衣服拍电影",
        "生成日程",
        "生成衣橱",
        "重新生成",
        "照片呢",
        "图呢",
        "怎么没发图",
        "忘发照片",
    ],
)
def test_bug4_detect_intent_blacklist_and_contextless_nudges_do_not_false_trigger(text: str) -> None:
    mode, reason = detect_chat_image_intent(text, channel="phone", recent_messages=None)
    assert mode is None, f"false positive for {text!r}: {(mode, reason)!r}"
    assert reason == "no_match"


def test_bug4_detect_intent_followup_nudge_uses_recent_context() -> None:
    # Unrelated context MUST NOT trigger "照片呢"
    unrelated_ctx = [
        {"sender_type": "user", "content": "中午想吃什么呀？"},
        {"sender_type": "character", "content": "想吃番茄炒蛋配米饭！"},
    ]
    assert detect_chat_image_intent("照片呢", channel="phone", recent_messages=unrelated_ctx) == (
        None,
        "no_match",
    )

    # Prior character line mentioning mirror/taking a photo triggers selfie
    selfie_ctx = [
        {"sender_type": "user", "content": "今天穿什么呀"},
        {"sender_type": "character", "content": "我换了白色连衣裙，对着镜子拍了一张发过去啦！"},
        {"sender_type": "user", "content": "照片呢"},  # Current message included at tail must not self-block
    ]
    mode, reason = detect_chat_image_intent("照片呢", channel="phone", recent_messages=selfie_ctx)
    assert mode == "selfie"
    assert reason == "selfie_followup:照片呢"

    # Negative nudge "忘发照片" with context triggers selfie
    mode2, reason2 = detect_chat_image_intent("忘发照片了吧", channel="phone", recent_messages=selfie_ctx)
    assert mode2 == "selfie"
    assert reason2.startswith("selfie_followup:")

    # In-person scene follow-up triggers scene
    scene_ctx = [
        {"sender_type": "user", "content": "帮我画一张现在客厅的画面"},
        {"sender_type": "character", "content": "好呀，画面已经画好了呢"},
    ]
    mode3, reason3 = detect_chat_image_intent("图呢", channel="in_person", recent_messages=scene_ctx)
    assert mode3 == "scene"
    assert reason3 == "scene_followup:图呢"


def test_resolve_chat_image_target_prioritizes_reply_to_when_unmentioned() -> None:
    room_chars = [
        {"id": "char_a", "name": "白桃", "aliases": ["桃桃"]},
        {"id": "char_b", "name": "林汐", "aliases": ["小汐"]},
    ]
    reply_items = [
        {"message_id": 201, "character_id": "char_a", "character_name": "白桃", "content": "穿了针织开衫。"},
        {"message_id": 202, "character_id": "char_b", "character_name": "林汐", "content": "我在旁边看书。"},
    ]

    # Unmentioned user text quoting char_a locks onto char_a solo even though char_b replied later
    reply_to_a = {
        "id": 199,
        "seq": 10,
        "sender_type": "character",
        "sender_id": "char_a",
        "sender_name": "白桃",
        "excerpt": "今天新换了毛衣",
        "has_attachments": False,
        "attachment_count": 0,
        "recalled": False,
        "created_at": utc_now_iso(),
    }
    target = resolve_chat_image_target(
        "selfie", "拍一张我看看", reply_items, room_chars, reply_to=reply_to_a
    )
    assert target == {
        "message_id": 201,
        "character_id": "char_a",
        "companion_char_ids": [],
        "mode": "selfie",
    }

    # Explicit mention overrides reply_to
    target_explicit = resolve_chat_image_target(
        "selfie", "林汐拍一张我看看", reply_items, room_chars, reply_to=reply_to_a
    )
    assert target_explicit is not None and target_explicit["character_id"] == "char_b"

    # Recalled reply_to MUST be ignored (falls back to normal 2A latest responder)
    recalled_quote = {**reply_to_a, "recalled": True, "excerpt": ""}
    target_recalled = resolve_chat_image_target(
        "selfie", "拍一张我看看", reply_items, room_chars, reply_to=recalled_quote
    )
    assert target_recalled is not None and target_recalled["character_id"] == "char_b"


# ---------------------------------------------------------------------------
# 2. NAI Native director_reference_* payload, 400/422 fallback & ReadTimeout guard
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_nai_native_director_reference_payload_contract_and_model_gating() -> None:
    """[STUB] Verify 5 equal-length director_reference_* arrays across native_ai, legacy_openai, and model gates."""
    ref_a = _make_png(12, 18, (220, 120, 140))
    ref_b = _make_png(14, 14, (100, 160, 210))
    out_png = _make_png(20, 28, (90, 180, 130))
    zip_body = _make_zip([("out.png", out_png)])
    b64_out = base64.b64encode(out_png).decode("ascii")

    # Sanity check typed config defaults
    default_cfg = NaiNativeConfig()
    assert default_cfg.enable_char_reference is True
    assert default_cfg.char_reference_strength == 0.85
    assert default_cfg.char_reference_fidelity == 0.6

    # (a) native_ai + nai-diffusion-4-5-full -> bare base64 + 5 equal-length arrays
    captured_native: dict[str, Any] = {}

    def native_handler(request: httpx.Request) -> httpx.Response:
        nonlocal captured_native
        captured_native = json.loads(request.content.decode("utf-8"))
        return httpx.Response(200, content=zip_body, headers={"Content-Type": "application/zip"})

    provider_native = NaiNativeProvider(
        base_url="https://image.novelai.net",
        api_key="nai-ref-key-1",
        protocol_mode="native_ai",
        enable_char_reference=True,
        char_reference_strength=0.85,
        char_reference_fidelity=0.6,
        transport=httpx.MockTransport(native_handler),
    )
    res_native = await provider_native.generate(
        ImageGenRequest(
            prompt="1girl, solo, sunlit room",
            model="nai-diffusion-4-5-full",
            reference_images=[(ref_a, "image/png"), (ref_b, "image/png")],
        )
    )
    params = captured_native["parameters"]
    assert len(params["director_reference_images"]) == 2
    assert all(not img.startswith("data:") for img in params["director_reference_images"])
    assert base64.b64decode(params["director_reference_images"][0]).startswith(b"\x89PNG\r\n\x1a\n")
    assert params["director_reference_strength_values"] == [0.85, 0.85]
    # NovelAI secondary_strength is inverted vs UI fidelity: 1.0 - 0.6 = 0.4
    assert params["director_reference_secondary_strength_values"] == [0.4, 0.4]
    assert params["director_reference_information_extracted"] == [1.0, 1.0]
    assert params["director_reference_descriptions"] == [
        {"caption": {"base_caption": "character", "char_captions": []}, "legacy_uc": False},
        {"caption": {"base_caption": "character", "char_captions": []}, "legacy_uc": False},
    ]
    assert res_native.meta["char_reference_requested"] is True
    assert res_native.meta["char_reference_used"] is True
    assert res_native.meta["char_reference_mode"] == "bare_b64"
    assert res_native.meta["char_reference_degraded"] is False
    assert res_native.meta["char_reference_degrade_reason"] is None

    # (b) legacy_openai + nai-diffusion-5-full -> Data URI prefix
    captured_legacy: dict[str, Any] = {}

    def legacy_handler(request: httpx.Request) -> httpx.Response:
        nonlocal captured_legacy
        captured_legacy = json.loads(request.content.decode("utf-8"))
        return httpx.Response(200, json={"data": [{"b64_json": b64_out}]})

    provider_legacy = NaiNativeProvider(
        base_url="https://relay.example.com/v1",
        api_key="nai-ref-key-2",
        protocol_mode="legacy_openai",
        enable_char_reference=True,
        char_reference_strength=0.9,
        char_reference_fidelity=0.55,
        transport=httpx.MockTransport(legacy_handler),
    )
    res_legacy = await provider_legacy.generate(
        ImageGenRequest(
            prompt="1girl, selfie",
            model="nai-diffusion-5-full",
            reference_images=[(ref_a, "image/png")],
        )
    )
    lparams = captured_legacy["parameters"]
    assert len(lparams["director_reference_images"]) == 1
    assert lparams["director_reference_images"][0].startswith("data:image/png;base64,")
    assert lparams["director_reference_strength_values"] == [0.9]
    # NAI V5 fixes secondary_strength=0 and information_extracted=1 regardless of UI fidelity
    assert lparams["director_reference_secondary_strength_values"] == [0]
    assert lparams["director_reference_information_extracted"] == [1]
    assert type(lparams["director_reference_secondary_strength_values"][0]) is int
    assert type(lparams["director_reference_information_extracted"][0]) is int
    assert res_legacy.meta["char_reference_requested"] is True
    assert res_legacy.meta["char_reference_used"] is True
    assert res_legacy.meta["char_reference_mode"] == "data_uri"
    assert res_legacy.meta["char_reference_degraded"] is False
    assert res_legacy.meta["char_reference_degrade_reason"] is None

    # (c) Unsupported model (nai-diffusion-4-full / nai-diffusion-3) or disabled switch -> zero director_reference_*
    captured_skip: list[dict[str, Any]] = []

    def skip_handler(request: httpx.Request) -> httpx.Response:
        captured_skip.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, content=zip_body)

    provider_disabled = NaiNativeProvider(
        base_url="https://image.novelai.net",
        api_key="nai-ref-key-3",
        enable_char_reference=False,
        transport=httpx.MockTransport(skip_handler),
    )
    res_disabled = await provider_disabled.generate(
        ImageGenRequest(
            prompt="1girl, coffee",
            model="nai-diffusion-4-5-full",
            reference_images=[(ref_a, "image/png")],
        )
    )
    assert not any(k.startswith("director_reference_") for k in captured_skip[-1]["parameters"])
    assert res_disabled.meta["char_reference_requested"] is False
    assert res_disabled.meta["char_reference_used"] is False
    assert res_disabled.meta["char_reference_mode"] == "none"
    assert res_disabled.meta["char_reference_degraded"] is False
    assert res_disabled.meta["char_reference_degrade_reason"] is None
    assert res_disabled.meta["char_reference_padded_size"] is None

    provider_v4 = NaiNativeProvider(
        base_url="https://image.novelai.net",
        api_key="nai-ref-key-4",
        enable_char_reference=True,
        transport=httpx.MockTransport(skip_handler),
    )
    res_v4 = await provider_v4.generate(
        ImageGenRequest(
            prompt="1girl, park",
            model="nai-diffusion-4-full",
            reference_images=[(ref_a, "image/png")],
        )
    )
    assert not any(k.startswith("director_reference_") for k in captured_skip[-1]["parameters"])
    assert res_v4.meta["char_reference_used"] is False
    assert res_v4.meta["char_reference_mode"] == "none"
    assert res_v4.meta["char_reference_degraded"] is False


@pytest.mark.asyncio
async def test_nai_native_director_reference_400_retries_encoding_then_degrades_and_never_retries_read_timeout(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """[STUB] Verify 400/422 retries alternate encoding once then degrades to text-only, while ReadTimeout NEVER retries."""
    ref_png = _make_png(12, 12)
    out_png = _make_png(16, 16)
    zip_body = _make_zip([("out.png", out_png)])

    # Case A: 400 on bare_b64 -> WARNING -> 422 on data_uri -> WARNING -> 200 on pure text-to-image
    attempts_degrade: list[dict[str, Any]] = []

    def degrade_handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        attempts_degrade.append(payload)
        if len(attempts_degrade) == 1:
            return httpx.Response(400, json={"error": "invalid bare base64 director_reference"})
        if len(attempts_degrade) == 2:
            return httpx.Response(422, json={"error": "relay does not support director_reference"})
        return httpx.Response(200, content=zip_body)

    provider_degrade = NaiNativeProvider(
        base_url="https://relay.example.com",
        api_key="nai-degrade-key",
        protocol_mode="native_ai",
        enable_char_reference=True,
        transport=httpx.MockTransport(degrade_handler),
    )
    with caplog.at_level(logging.WARNING, logger="app.image_gen.nai_native"):
        res = await provider_degrade.generate(
            ImageGenRequest(
                prompt="1girl, cozy bedroom",
                model="nai-diffusion-4-5-full",
                reference_images=[(ref_png, "image/png")],
            )
        )

    assert len(attempts_degrade) == 3
    assert not attempts_degrade[0]["parameters"]["director_reference_images"][0].startswith("data:")
    assert attempts_degrade[1]["parameters"]["director_reference_images"][0].startswith("data:image/png;base64,")
    assert not any(k.startswith("director_reference_") for k in attempts_degrade[2]["parameters"])
    assert res.meta["char_reference_requested"] is True
    assert res.meta["char_reference_used"] is False
    assert res.meta["char_reference_mode"] == "degraded_t2i"
    assert res.meta["char_reference_degraded"] is True
    assert isinstance(res.meta["char_reference_degrade_reason"], str)
    # Primary bare_b64 error is preserved rather than masked by the data_uri retry error
    assert res.meta["char_reference_degrade_reason"].startswith("HTTP 400:")
    assert "invalid bare base64 director_reference" in res.meta["char_reference_degrade_reason"]
    assert res.images[0].data == out_png
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) >= 2

    # Case B: ReadTimeout MUST NEVER retry alternate encoding, text-only, or backup site!
    timeout_calls: list[str] = []

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        timeout_calls.append(request.url.host)
        raise httpx.ReadTimeout("upstream timed out after charging")

    provider_timeout = NaiNativeProvider(
        base_url="https://primary.example.com",
        api_key="nai-primary-key",
        enable_fallback=True,
        backup_base_url="https://backup.example.com",
        backup_api_key="nai-backup-key",
        enable_char_reference=True,
        transport=httpx.MockTransport(timeout_handler),
    )
    with pytest.raises(ImageGenError) as exc_info:
        await provider_timeout.generate(
            ImageGenRequest(
                prompt="1girl, lantern",
                model="nai-diffusion-4-5-full",
                reference_images=[(ref_png, "image/png")],
            )
        )
    assert exc_info.value.code == "ERR_NAI_READ_TIMEOUT"
    assert timeout_calls == ["primary.example.com"]


# ---------------------------------------------------------------------------
# 3. Config configured_backends, backend_override strict 400, read_asset_bytes,
#    Gallery API (pagination, filters, PATCH pin, DELETE attachment stripping)
#    & Chat image auto-mode + appearance_tags + ref_image_asset_id E2E
# ---------------------------------------------------------------------------


def test_gallery_api_pin_delete_attachment_strip_and_backend_override(tmp_path: Path) -> None:
    """[STUB] Verify configured_backends, strict backend_override 400, read_asset_bytes,
    gallery pagination/filters, PATCH pinned, and DELETE/clear attachment stripping."""
    fastapi = pytest.importorskip("fastapi")
    testclient_mod = pytest.importorskip("fastapi.testclient")
    FastAPI = fastapi.FastAPI
    Request = fastapi.Request
    JSONResponse = fastapi.responses.JSONResponse
    TestClient = testclient_mod.TestClient

    from app.api import auth as auth_api
    from app.api import image_gen as image_gen_api
    from app.auth.service import AuthService
    from app.chat.timeline_service import TimelineService
    from app.db.crypto import SecretManager
    from app.db.migrations import run_migrations
    from app.image_gen.service import ImageGenConfigError, ImageGenService
    from app.runtime import AppContainer

    pngs = [
        _make_png(16, 20, (210, 100, 90)),
        _make_png(20, 16, (90, 160, 120)),
        _make_png(24, 24, (90, 120, 200)),
        _make_png(18, 22, (180, 150, 90)),
    ]
    call_idx = 0
    nai_calls = 0
    gpt_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_idx, nai_calls, gpt_calls
        chosen = pngs[call_idx % len(pngs)]
        call_idx += 1
        if request.url.path == "/ai/generate-image":
            nai_calls += 1
            return httpx.Response(200, content=_make_zip([("img.png", chosen)]))
        if request.url.path == "/v1/images/generations":
            gpt_calls += 1
            return httpx.Response(
                200, json={"data": [{"b64_json": base64.b64encode(chosen).decode("ascii")}]}
            )
        return httpx.Response(404)

    cfg = Settings(data_dir=tmp_path / "gallery_data", admin_password=TEST_PASSWORD)
    holder: dict[str, Any] = {}

    @asynccontextmanager
    async def lifespan(app: Any) -> AsyncIterator[None]:
        cfg.ensure_data_dirs()
        db = Database(cfg.db_path)
        await db.connect()
        await run_migrations(db)

        now = utc_now_iso()
        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO characters
                  (id, name, aliases_json, short_bio, persona_text, default_routine_json,
                   appearance_tags, sort_order, enabled, created_at, updated_at)
                VALUES
                  ('char_baitao', '白桃', '["桃桃"]', '软糯少女', '人设A', '{}',
                   'white hair, pink eyes', 0, 1, ?, ?),
                  ('char_linxi', '林汐', '["小汐"]', '优雅大小姐', '人设B', '{}',
                   'crimson eyes, black long hair', 1, 1, ?, ?)
                """,
                (now, now, now, now),
            )

        secrets = SecretManager(cfg.secret_path)
        auth_service = AuthService(db=db, settings=cfg)
        await auth_service.ensure_password_initialized()
        timeline_service = TimelineService(db=db, settings=cfg)
        image_gen_service = ImageGenService(
            db=db,
            settings=cfg,
            secrets=secrets,
            transport=httpx.MockTransport(handler),
        )

        # Seed a live phone message and a recalled room message
        live_msg = await timeline_service.append_message(
            channel="phone",
            room_key="phone:char_baitao",
            sender_type="character",
            sender_id="char_baitao",
            visible_char_ids=["char_baitao"],
            content="刚拍好的穿搭照发你啦！",
            attachments=[
                {"id": "img_keep_user_upload", "url": "/api/chat/uploads/img_keep_user_upload", "source": "upload"}
            ],
        )
        recalled_msg = await timeline_service.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="character",
            sender_id="char_linxi",
            visible_char_ids=["char_linxi"],
            content="撤回前的客厅画面",
        )
        await db.execute_write(
            "UPDATE timeline_messages SET recalled_at = ? WHERE id = ?",
            (now, int(recalled_msg["id"])),
        )

        holder.update(
            {
                "db": db,
                "svc": image_gen_service,
                "timeline": timeline_service,
                "live_msg_id": int(live_msg["id"]),
                "recalled_msg_id": int(recalled_msg["id"]),
                "ImageGenConfigError": ImageGenConfigError,
            }
        )
        app.state.container = AppContainer(
            settings=cfg,
            db=db,
            secrets=secrets,
            auth_service=auth_service,
            timeline_service=timeline_service,
            image_gen_service=image_gen_service,
        )
        try:
            yield
        finally:
            await db.close()

    app = FastAPI(lifespan=lifespan)

    @app.exception_handler(AppError)
    async def _handle_app_error(_request: Any, exc: AppError) -> Any:
        return JSONResponse(status_code=exc.status_code, content=exc.to_dict())

    app.include_router(auth_api.router)
    app.include_router(image_gen_api.router)

    with TestClient(app) as client:
        # Unauthenticated PATCH rejected with 401
        assert client.patch("/api/image-gen/assets/gen_0123456789abcdef", json={"pinned": True}).status_code == 401

        login = client.post(
            "/api/auth/login",
            json={"password": TEST_PASSWORD, "device_name": "pytest-gallery", "issue_token": True},
        )
        assert login.status_code == 200
        headers = {"Authorization": f"Bearer {login.json()['token']}"}

        # Initial configured_backends are all False
        cfg0 = client.get("/api/image-gen/config", headers=headers).json()
        assert cfg0["configured_backends"] == {
            "nai_native": False,
            "sta1n": False,
            "gpt_image": False,
            "moss_image": False,
        }
        assert cfg0["nai_native"]["enable_char_reference"] is True
        assert cfg0["nai_native"]["char_reference_strength"] == 0.85
        assert cfg0["nai_native"]["char_reference_fidelity"] == 0.6

        # Configure ONLY nai_native first + update char_reference params
        r_cfg = client.put(
            "/api/image-gen/config",
            headers=headers,
            json={
                "enabled": True,
                "active_backend": "nai_native",
                "nai_native": {
                    "api_key": "nai-gallery-secret-9999",
                    "proxy_url": "",
                    "enable_char_reference": True,
                    "char_reference_strength": 0.78,
                    "char_reference_fidelity": 0.52,
                },
            },
        )
        assert r_cfg.status_code == 200, r_cfg.text
        cfg1 = r_cfg.json()
        assert cfg1["configured_backends"] == {
            "nai_native": True,
            "sta1n": False,
            "gpt_image": False,
            "moss_image": False,
        }
        assert cfg1["nai_native"]["char_reference_strength"] == 0.78
        assert cfg1["nai_native"]["char_reference_fidelity"] == 0.52

        # Validation rejects out-of-range char_reference_* values with 400
        for bad in (
            {"nai_native": {"char_reference_strength": 0.05}},
            {"nai_native": {"char_reference_strength": 1.2}},
            {"nai_native": {"char_reference_fidelity": -0.1}},
            {"nai_native": {"char_reference_fidelity": 1.1}},
            {"nai_native": {"enable_char_reference": "yes"}},
        ):
            bad_r = client.put("/api/image-gen/config", headers=headers, json=bad)
            assert bad_r.status_code == 400, f"Expected 400 for {bad}"

        # Explicit backend_override="gpt_image" while unconfigured MUST raise 400 and NEVER silently switch!
        r_unconf = client.post(
            "/api/image-gen/test",
            headers=headers,
            json={"prompt": "white cardigan flat lay", "backend_override": "gpt_image", "kind": "wardrobe_ref"},
        )
        assert r_unconf.status_code == 400
        assert r_unconf.json()["error"]["code"] == "ERR_IMAGE_GEN_NOT_CONFIGURED"
        assert "GPT Image" in r_unconf.json()["error"]["message"]
        assert nai_calls == 0 and gpt_calls == 0

        # Now also configure gpt_image
        r_cfg2 = client.put(
            "/api/image-gen/config",
            headers=headers,
            json={"gpt_image": {"api_key": "sk-gpt-gallery-8888", "proxy_url": ""}},
        )
        assert r_cfg2.status_code == 200
        assert r_cfg2.json()["configured_backends"] == {
            "nai_native": True,
            "sta1n": False,
            "gpt_image": True,
            "moss_image": False,
        }

        # Create 4 diverse assets (including one attached to live_msg and one linked to recalled_msg)
        live_msg_id = holder["live_msg_id"]
        recalled_msg_id = holder["recalled_msg_id"]

        g1 = client.post(
            "/api/image-gen/test",
            headers=headers,
            json={
                "prompt": "1girl, solo, mirror selfie, cream knit sweater",
                "character_id": "char_baitao",
                "message_id": live_msg_id,
                "kind": "chat_selfie",
            },
        ).json()
        asset_selfie = g1["asset_id"]
        assert g1["kind"] == "chat_selfie"

        # Append generated attachment onto live_msg alongside existing user upload (sync sqlite3 WAL)
        with sqlite3.connect(str(cfg.db_path)) as raw_conn:
            cur_att = json.loads(
                raw_conn.execute(
                    "SELECT attachments_json FROM timeline_messages WHERE id = ?",
                    (live_msg_id,),
                ).fetchone()[0]
            )
            cur_att.append(
                {
                    "id": asset_selfie,
                    "asset_id": asset_selfie,
                    "url": f"/api/image-gen/assets/{asset_selfie}",
                    "source": "generated",
                    "mode": "selfie",
                }
            )
            raw_conn.execute(
                "UPDATE timeline_messages SET attachments_json = ? WHERE id = ?",
                (json.dumps(cur_att, ensure_ascii=False), live_msg_id),
            )
            raw_conn.commit()

        g2 = client.post(
            "/api/image-gen/test",
            headers=headers,
            json={
                "prompt": "1girl, tea table in living room",
                "character_id": "char_linxi",
                "message_id": recalled_msg_id,
                "kind": "chat_scene",
            },
        ).json()
        asset_scene = g2["asset_id"]

        g3 = client.post(
            "/api/image-gen/test",
            headers=headers,
            json={
                "prompt": "no humans, pleated skirt flat lay studio photography",
                "character_id": "char_baitao",
                "backend_override": "gpt_image",
                "kind": "wardrobe_ref",
            },
        ).json()
        asset_wardrobe = g3["asset_id"]
        assert g3["backend"] == "gpt_image"

        g4 = client.post(
            "/api/image-gen/test",
            headers=headers,
            json={"prompt": "standalone test prompt"},
        ).json()
        asset_test = g4["asset_id"]
        assert g4["kind"] == "test"

        # Pagination: limit=2, offset=0 -> has_more=True; offset=2 -> has_more=False
        p1 = client.get("/api/image-gen/history?limit=2&offset=0", headers=headers).json()
        assert len(p1["items"]) == 2
        assert p1["total"] == 4
        assert p1["has_more"] is True
        assert p1["count"] == 4
        assert p1["total_bytes"] == sum(len(p) for p in pngs)

        p2 = client.get("/api/image-gen/history?limit=2&offset=2", headers=headers).json()
        assert len(p2["items"]) == 2
        assert p2["has_more"] is False
        assert {it["id"] for it in p1["items"] + p2["items"]} == {
            asset_selfie,
            asset_scene,
            asset_wardrobe,
            asset_test,
        }

        # Check joined fields on linked items
        all_items = {it["id"]: it for it in p1["items"] + p2["items"]}
        selfie_item = all_items[asset_selfie]
        assert selfie_item["character_name"] == "白桃"
        assert selfie_item["room_key"] == "phone:char_baitao"
        assert selfie_item["message_recalled"] is False
        assert selfie_item["kind"] == "chat_selfie"
        assert selfie_item["asset_url"] == f"/api/image-gen/assets/{asset_selfie}"
        assert selfie_item["byte_size"] == len(pngs[0])

        scene_item = all_items[asset_scene]
        assert scene_item["character_name"] == "林汐"
        assert scene_item["room_key"] == "room:home_living"
        assert scene_item["message_recalled"] is True

        # Multi-facet filters: character_id, kind, backend_type, q (prompt & character_name)
        f_char = client.get("/api/image-gen/history?character_id=char_baitao", headers=headers).json()
        assert {it["id"] for it in f_char["items"]} == {asset_selfie, asset_wardrobe}
        assert f_char["total"] == 2 and f_char["count"] == 4

        f_kind = client.get("/api/image-gen/history?kind=wardrobe_ref", headers=headers).json()
        assert [it["id"] for it in f_kind["items"]] == [asset_wardrobe]

        f_backend = client.get("/api/image-gen/history?backend_type=gpt_image", headers=headers).json()
        assert [it["id"] for it in f_backend["items"]] == [asset_wardrobe]

        f_q_prompt = client.get("/api/image-gen/history?q=pleated+skirt", headers=headers).json()
        assert [it["id"] for it in f_q_prompt["items"]] == [asset_wardrobe]

        f_q_char = client.get("/api/image-gen/history?q=林汐", headers=headers).json()
        assert [it["id"] for it in f_q_char["items"]] == [asset_scene]

        # PATCH /api/image-gen/assets/{id} toggles pinned & returns full joined item
        pin_resp = client.patch(
            f"/api/image-gen/assets/{asset_wardrobe}",
            headers=headers,
            json={"pinned": True},
        )
        assert pin_resp.status_code == 200, pin_resp.text
        assert pin_resp.json()["pinned"] is True
        assert pin_resp.json()["character_name"] == "白桃"

        f_pinned = client.get("/api/image-gen/history?pinned=true", headers=headers).json()
        assert [it["id"] for it in f_pinned["items"]] == [asset_wardrobe]
        f_unpinned = client.get("/api/image-gen/history?pinned=false", headers=headers).json()
        assert f_unpinned["total"] == 3

        assert (
            client.patch("/api/image-gen/assets/gen_0000000000000000", headers=headers, json={"pinned": True}).status_code
            == 404
        )

        # DELETE /api/image-gen/assets/{asset_selfie} removes DB+disk AND strips attachment from timeline_messages!
        del_resp = client.delete(f"/api/image-gen/assets/{asset_selfie}", headers=headers)
        assert del_resp.status_code == 200, del_resp.text
        assert del_resp.json()["deleted"] is True
        assert del_resp.json()["detached_messages"] == 1
        assert not (cfg.generated_images_dir / f"{asset_selfie}.png").exists()

        with sqlite3.connect(str(cfg.db_path)) as raw_conn:
            live_att_after = json.loads(
                raw_conn.execute(
                    "SELECT attachments_json FROM timeline_messages WHERE id = ?",
                    (live_msg_id,),
                ).fetchone()[0]
            )
        att_ids_after = [a["id"] for a in live_att_after]
        assert att_ids_after == ["img_keep_user_upload"], f"expected deleted generated attachment stripped, got {att_ids_after}"

        # DELETE /api/image-gen/assets clears unpinned while keeping pinned asset_wardrobe
        clr_resp = client.delete("/api/image-gen/assets", headers=headers)
        assert clr_resp.status_code == 200
        assert clr_resp.json()["deleted_count"] == 2
        assert clr_resp.json()["kept_pinned"] == 1
        rem = client.get("/api/image-gen/history", headers=headers).json()
        assert [it["id"] for it in rem["items"]] == [asset_wardrobe]


@pytest.mark.asyncio
async def test_service_request_object_backend_override_and_read_asset_bytes(tmp_path: Path) -> None:
    """[STUB] Verify ImageGenService.generate_image(ImageGenRequest, backend_override=..., kind=...)
    strictly errors with ImageGenConfigError when unconfigured and read_asset_bytes works safely."""
    from app.db.crypto import SecretManager
    from app.db.migrations import run_migrations
    from app.image_gen.service import ImageGenConfigError, ImageGenService

    png = _make_png(14, 18, (130, 175, 210))
    zip_body = _make_zip([("out.png", png)])
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        if request.url.path == "/ai/generate-image":
            return httpx.Response(200, content=zip_body)
        return httpx.Response(404)

    cfg = Settings(data_dir=tmp_path / "svc_override_data", admin_password=TEST_PASSWORD)
    cfg.ensure_data_dirs()
    db = Database(cfg.db_path)
    await db.connect()
    try:
        await run_migrations(db)
        svc = ImageGenService(
            db=db,
            settings=cfg,
            secrets=SecretManager(cfg.secret_path),
            transport=httpx.MockTransport(handler),
        )
        await svc.update_config(
            {
                "enabled": True,
                "active_backend": "nai_native",
                "nai_native": {"api_key": "nai-override-key", "proxy_url": ""},
            }
        )

        # Unconfigured explicit backend_override MUST raise ImageGenConfigError (HTTP 400), NEVER fallback!
        with pytest.raises(ImageGenConfigError) as exc_info:
            await svc.generate_image(
                ImageGenRequest(prompt="no humans, knit cardigan", kind="wardrobe_ref"),
                backend_override="gpt_image",
            )
        assert exc_info.value.status_code == 400
        assert "GPT Image" in exc_info.value.message
        assert calls == []

        # Configured backend succeeds via ImageGenRequest + attribute & dict access + read_asset_bytes
        res = await svc.generate_image(
            ImageGenRequest(prompt="1girl, solo, character reference sheet"),
            backend_override="nai_native",
            kind="character_ref",
        )
        assert res["ok"] is True
        assert res.asset_id == res["asset_id"] == res["images"][0]["asset_id"]
        assert res.file_ext == "png"
        assert res.kind == "character_ref"

        loaded = await svc.read_asset_bytes(res.asset_id)
        assert loaded == (png, "image/png")
        assert await svc.read_asset_bytes("../app.secret") is None
        assert await svc.read_asset_bytes("gen_0000000000000000") is None
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_service_gallery_query_pin_and_delete_strips_chat_attachment(tmp_path: Path) -> None:
    """[STUB] Direct async ImageGenService verification of gallery pagination/filters,
    update_asset(pinned=...), and delete_asset / clear_assets stripping linked chat attachments."""
    from app.chat.timeline_service import TimelineService
    from app.db.crypto import SecretManager
    from app.db.migrations import run_migrations
    from app.image_gen.service import ImageGenService

    pngs = [
        _make_png(16, 20, (210, 100, 90)),
        _make_png(20, 16, (90, 160, 120)),
        _make_png(24, 24, (90, 120, 200)),
    ]
    idx = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal idx
        chosen = pngs[idx % len(pngs)]
        idx += 1
        if request.url.path == "/ai/generate-image":
            return httpx.Response(200, content=_make_zip([("out.png", chosen)]))
        if request.url.path == "/v1/images/generations":
            return httpx.Response(
                200, json={"data": [{"b64_json": base64.b64encode(chosen).decode("ascii")}]}
            )
        return httpx.Response(404)

    cfg = Settings(data_dir=tmp_path / "svc_gallery_data", admin_password=TEST_PASSWORD)
    cfg.ensure_data_dirs()
    db = Database(cfg.db_path)
    await db.connect()
    try:
        await run_migrations(db)
        now = utc_now_iso()
        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO characters
                  (id, name, aliases_json, short_bio, persona_text, default_routine_json,
                   sort_order, enabled, created_at, updated_at)
                VALUES
                  ('char_baitao', '白桃', '["桃桃"]', '软糯少女', '人设A', '{}', 0, 1, ?, ?),
                  ('char_linxi', '林汐', '["小汐"]', '优雅大小姐', '人设B', '{}', 1, 1, ?, ?)
                """,
                (now, now, now, now),
            )

        timeline = TimelineService(db=db, settings=cfg)
        svc = ImageGenService(
            db=db,
            settings=cfg,
            secrets=SecretManager(cfg.secret_path),
            transport=httpx.MockTransport(handler),
        )
        pub0 = await svc.get_public_config()
        assert pub0["configured_backends"] == {
            "nai_native": False,
            "sta1n": False,
            "gpt_image": False,
            "moss_image": False,
        }

        pub1 = await svc.update_config(
            {
                "enabled": True,
                "active_backend": "nai_native",
                "nai_native": {
                    "api_key": "nai-key-svc-gallery",
                    "proxy_url": "",
                    "enable_char_reference": True,
                    "char_reference_strength": 0.82,
                    "char_reference_fidelity": 0.58,
                },
                "gpt_image": {"api_key": "sk-gpt-svc-gallery", "proxy_url": ""},
            }
        )
        assert pub1["configured_backends"] == {
            "nai_native": True,
            "sta1n": False,
            "gpt_image": True,
            "moss_image": False,
        }
        assert pub1["nai_native"]["char_reference_strength"] == 0.82
        assert pub1["nai_native"]["char_reference_fidelity"] == 0.58

        msg1 = await timeline.append_message(
            channel="phone",
            room_key="phone:char_baitao",
            sender_type="character",
            sender_id="char_baitao",
            visible_char_ids=["char_baitao"],
            content="自拍发你啦",
            attachments=[{"id": "img_upload_keep", "url": "/api/chat/uploads/img_upload_keep"}],
        )
        msg2 = await timeline.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="character",
            sender_id="char_linxi",
            visible_char_ids=["char_linxi"],
            content="客厅泡茶中",
        )
        await db.execute_write(
            "UPDATE timeline_messages SET recalled_at = ? WHERE id = ?",
            (now, int(msg2["id"])),
        )

        r1 = await svc.generate_image(
            "1girl, mirror selfie, knitted sweater",
            character_id="char_baitao",
            message_id=int(msg1["id"]),
            kind="chat_selfie",
        )
        await timeline.append_message_attachment(
            int(msg1["id"]),
            {
                "id": r1.asset_id,
                "asset_id": r1.asset_id,
                "url": r1.asset_url,
                "source": "generated",
                "mode": "selfie",
            },
        )
        r2 = await svc.generate_image(
            "1girl, living room teacup",
            character_id="char_linxi",
            message_id=int(msg2["id"]),
            kind="chat_scene",
        )
        r3 = await svc.generate_image(
            "no humans, pleated skirt flat lay",
            character_id="char_baitao",
            backend_override="gpt_image",
            kind="wardrobe_ref",
        )

        # Pagination + joined fields
        page1 = await svc.query_history(limit=2, offset=0)
        assert len(page1["items"]) == 2
        assert page1["total"] == 3 and page1["has_more"] is True
        assert page1["count"] == 3 and page1["total_bytes"] == sum(len(p) for p in pngs)

        page2 = await svc.query_history(limit=2, offset=2)
        assert len(page2["items"]) == 1 and page2["has_more"] is False

        by_id = {it["id"]: it for it in page1["items"] + page2["items"]}
        assert by_id[r1.asset_id]["character_name"] == "白桃"
        assert by_id[r1.asset_id]["room_key"] == "phone:char_baitao"
        assert by_id[r1.asset_id]["message_recalled"] is False
        assert by_id[r1.asset_id]["kind"] == "chat_selfie"
        assert by_id[r2.asset_id]["character_name"] == "林汐"
        assert by_id[r2.asset_id]["message_recalled"] is True

        # Filters (character_id, kind, backend_type, q matching prompt & character_name)
        assert {it["id"] for it in (await svc.query_history(character_id="char_baitao"))["items"]} == {
            r1.asset_id,
            r3.asset_id,
        }
        assert [it["id"] for it in (await svc.query_history(kind="wardrobe_ref"))["items"]] == [r3.asset_id]
        assert [it["id"] for it in (await svc.query_history(backend_type="gpt_image"))["items"]] == [r3.asset_id]
        assert [it["id"] for it in (await svc.query_history(q="pleated skirt"))["items"]] == [r3.asset_id]
        assert [it["id"] for it in (await svc.query_history(q="林汐"))["items"]] == [r2.asset_id]

        # Pin via update_asset
        pinned_item = await svc.update_asset(r3.asset_id, pinned=True)
        assert pinned_item["pinned"] is True
        assert [it["id"] for it in (await svc.query_history(pinned=True))["items"]] == [r3.asset_id]
        assert (await svc.query_history(pinned=False))["total"] == 2

        # Delete r1 strips attachment from msg1 while preserving img_upload_keep
        del_res = await svc.delete_asset(r1.asset_id)
        assert del_res["deleted"] is True and del_res["detached_messages"] == 1
        msg1_after = await timeline.get_message(int(msg1["id"]))
        assert msg1_after is not None
        assert [a["id"] for a in msg1_after["attachments"]] == ["img_upload_keep"]

        # clear_assets(include_pinned=False) removes unpinned r2, keeps pinned r3
        clr_res = await svc.clear_assets(include_pinned=False)
        assert clr_res["deleted_count"] == 1 and clr_res["kept_pinned"] == 1
        assert [it["id"] for it in (await svc.query_history())["items"]] == [r3.asset_id]
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_chat_image_auto_mode_appearance_tags_and_character_ref_injection(tmp_path: Path) -> None:
    """[STUB] Verify generate_for_chat_message(mode='auto') detects mirror selfie & phone channel,
    injects character appearance_tags, loads ref_image_asset_id into NAI director_reference, and writes kind."""
    from app.chat.timeline_service import TimelineService
    from app.db.crypto import SecretManager
    from app.db.migrations import run_migrations
    from app.image_gen.service import ImageGenService
    from app.llm.client import LLMResult

    assert generate_for_chat_message is generate_image_for_message

    ref_png = _make_png(14, 20, (240, 210, 220))
    out_png = _make_png(24, 32, (160, 140, 190))
    zip_body = _make_zip([("out.png", out_png)])
    nai_payloads: list[dict[str, Any]] = []

    def nai_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/ai/generate-image":
            nai_payloads.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(200, content=zip_body)
        return httpx.Response(404)

    class _StubLLM:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        async def complete(
            self,
            *,
            purpose: str,
            system_prompt: str,
            messages: list[dict[str, Any]],
            manifest: dict[str, Any] | None = None,
            character_id: str | None = None,
        ) -> LLMResult:
            self.calls.append(
                {
                    "purpose": purpose,
                    "system_prompt": system_prompt,
                    "messages": messages,
                    "manifest": manifest or {},
                    "character_id": character_id,
                }
            )
            mode = (manifest or {}).get("mode", "scene")
            prompt = (
                "1girl, solo, mirror selfie, silver long hair, amber eyes, white cardigan"
                if mode == "selfie"
                else "1girl, solo, silver long hair, amber eyes, reading by sunlit window"
            )
            return LLMResult(
                content=prompt,
                thought_content="",
                raw_reasoning="",
                trace_id="tr_stub",
                provider_id="stub",
                model_id="stub-chat-main",
                latency_ms=5,
            )

    cfg = Settings(data_dir=tmp_path / "auto_mode_data", admin_password=TEST_PASSWORD)
    cfg.ensure_data_dirs()
    char_assets_dir = cfg.data_dir / "character-assets"
    char_assets_dir.mkdir(parents=True, exist_ok=True)
    ref_asset_id = "ca_0123456789abcdef"
    (char_assets_dir / f"{ref_asset_id}.png").write_bytes(ref_png)

    db = Database(cfg.db_path)
    await db.connect()
    try:
        await run_migrations(db)
        now = utc_now_iso()
        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO characters
                  (id, name, aliases_json, short_bio, persona_text, default_routine_json,
                   ref_image_asset_id, ref_image_etag, appearance_tags, sort_order, enabled, created_at, updated_at)
                VALUES
                  ('char_baitao', '白桃', '["桃桃"]', '软糯少女', '银发琥珀眸', '{}',
                   ?, 'etag1234', 'silver long hair, amber eyes, petite build', 0, 1, ?, ?)
                """,
                (ref_asset_id, now, now),
            )
            await conn.execute(
                """
                INSERT INTO character_states
                  (character_id, room_id, activity_text, sleep_state, energy, mood_joy, input_epoch, mood_updated_at, updated_at)
                VALUES ('char_baitao', 'home_living', '照镜子整理衣服', 'awake', 85, 8.0, 1, ?, ?)
                """,
                (now, now),
            )

        secrets = SecretManager(cfg.secret_path)
        timeline = TimelineService(db=db, settings=cfg)
        llm = _StubLLM()
        svc = ImageGenService(
            db=db,
            settings=cfg,
            secrets=secrets,
            transport=httpx.MockTransport(nai_handler),
        )
        await svc.update_config(
            {
                "enabled": True,
                "active_backend": "nai_native",
                "nai_native": {
                    "api_key": "nai-chat-ref-secret",
                    "model": "nai-diffusion-4-5-full",
                    "proxy_url": "",
                    "enable_char_reference": True,
                },
            }
        )

        # (1) In-person message describing a mirror selfie + mode="auto" -> resolves to selfie & chat_selfie!
        mirror_msg = await timeline.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="character",
            sender_id="char_baitao",
            visible_char_ids=["char_baitao"],
            content="我走到穿衣镜前，对镜举起手机拍了一张今天的穿搭给你看～",
        )
        res_mirror = await generate_for_chat_message(
            db=db,
            llm_client=llm,
            image_gen_service=svc,
            timeline_service=timeline,
            ws_hub=None,
            message_id=int(mirror_msg["id"]),
            mode="auto",
        )
        assert res_mirror["mode"] == "selfie"
        assert res_mirror["kind"] == "chat_selfie"
        assert res_mirror["attachment"]["mode"] == "selfie"
        assert "silver long hair, amber eyes, petite build" in llm.calls[-1]["messages"][0]["content"]
        assert "director_reference_images" in nai_payloads[-1]["parameters"]
        assert len(nai_payloads[-1]["parameters"]["director_reference_images"]) == 1

        row_mirror = await db.fetchone(
            "SELECT kind FROM generated_images WHERE id = ?",
            (res_mirror["attachment"]["id"],),
        )
        assert row_mirror is not None and row_mirror["kind"] == "chat_selfie"

        # (2) In-person ordinary message + mode="auto" -> resolves to scene & chat_scene
        scene_msg = await timeline.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="character",
            sender_id="char_baitao",
            visible_char_ids=["char_baitao"],
            content="阳光照进客厅里，我正坐在落地窗边安安静静看书。",
        )
        res_scene = await generate_for_chat_message(
            db=db,
            llm_client=llm,
            image_gen_service=svc,
            timeline_service=timeline,
            ws_hub=None,
            message_id=int(scene_msg["id"]),
            mode="auto",
        )
        assert res_scene["mode"] == "scene"
        assert res_scene["kind"] == "chat_scene"

        # (3) Phone channel message without explicit selfie keywords + mode="auto" -> resolves to selfie
        phone_msg = await timeline.append_message(
            channel="phone",
            room_key="phone:char_baitao",
            sender_type="character",
            sender_id="char_baitao",
            visible_char_ids=["char_baitao"],
            content="刚泡好一杯热牛奶，准备休息啦。",
        )
        res_phone = await generate_for_chat_message(
            db=db,
            llm_client=llm,
            image_gen_service=svc,
            timeline_service=timeline,
            ws_hub=None,
            message_id=int(phone_msg["id"]),
            mode="auto",
        )
        assert res_phone["mode"] == "selfie"
        assert res_phone["kind"] == "chat_selfie"
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 4. Character-reference Pillow pad/WARNING, fidelity inversion, redacted 400
#    logging, params_json persistence, gallery & chat_image status passthrough
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_nai_char_ref_missing_pillow_warns_even_for_png_and_pillow_pads_standard_buckets(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """[STUB] Verify missing Pillow emits WARNING even for PNG input (no silent skip),
    and when Pillow is available, 832x1216 PNG is proportionally padded onto 1024x1536 black PNG
    while fidelity inversion maps e.g. 0.8 -> 0.2."""
    import builtins

    portrait_png = _make_png(832, 1216, (205, 118, 92))
    landscape_png = _make_png(1216, 832, (92, 168, 205))
    square_png = _make_png(800, 800, (120, 190, 140))
    out_png = _make_png(24, 32, (110, 150, 180))
    zip_body = _make_zip([("out.png", out_png)])

    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, content=zip_body, headers={"Content-Type": "application/zip"})

    # Part A: Reverse verification — simulate missing Pillow and ensure PNG still logs WARNING
    real_import = builtins.__import__

    def _block_pil(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "PIL" or name.startswith("PIL."):
            raise ImportError("No module named 'PIL'")
        return real_import(name, *args, **kwargs)

    provider_no_pil = NaiNativeProvider(
        base_url="https://image.novelai.net",
        api_key="nai-pil-test-key",
        enable_char_reference=True,
        char_reference_strength=0.85,
        char_reference_fidelity=0.8,
        transport=httpx.MockTransport(handler),
    )
    with monkeypatch.context() as mp:
        mp.setattr(builtins, "__import__", _block_pil)
        with caplog.at_level(logging.WARNING, logger="app.image_gen.nai_native"):
            res_no_pil = await provider_no_pil.generate(
                ImageGenRequest(
                    prompt="1girl, solo",
                    model="nai-diffusion-4-5-full",
                    reference_images=[(portrait_png, "image/png")],
                )
            )

    no_pil_warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any(
        "Pillow not installed" in msg and "1024x1536" in msg and "image/png" in msg
        for msg in no_pil_warnings
    ), f"expected Pillow missing WARNING for PNG, got: {no_pil_warnings}"
    assert res_no_pil.meta["char_reference_requested"] is True
    assert res_no_pil.meta["char_reference_used"] is True
    assert res_no_pil.meta["char_reference_degraded"] is False
    assert res_no_pil.meta["char_reference_padded_size"] is None
    assert captured[-1]["parameters"]["director_reference_secondary_strength_values"] == [0.2]
    assert base64.b64decode(captured[-1]["parameters"]["director_reference_images"][0]) == portrait_png

    # Part B: When Pillow is installed, verify exact black-canvas padding & INFO size log
    try:
        from PIL import Image  # type: ignore[import-not-found]
    except ImportError:
        return

    caplog.clear()
    provider_with_pil = NaiNativeProvider(
        base_url="https://image.novelai.net",
        api_key="nai-pil-test-key-2",
        enable_char_reference=True,
        char_reference_strength=0.85,
        char_reference_fidelity=0.8,
        transport=httpx.MockTransport(handler),
    )
    with caplog.at_level(logging.INFO, logger="app.image_gen.nai_native"):
        res_portrait = await provider_with_pil.generate(
            ImageGenRequest(
                prompt="1girl, solo",
                model="nai-diffusion-4-5-full",
                reference_images=[(portrait_png, "image/png")],
            )
        )

    assert res_portrait.meta["char_reference_padded_size"] == "1024x1536"
    assert captured[-1]["parameters"]["director_reference_secondary_strength_values"] == [0.2]
    padded_bytes = base64.b64decode(captured[-1]["parameters"]["director_reference_images"][0])
    with Image.open(io.BytesIO(padded_bytes)) as padded_img:
        assert padded_img.format == "PNG"
        assert padded_img.size == (1024, 1536)
        assert padded_img.getpixel((0, 0)) == (0, 0, 0)
        assert padded_img.getpixel((1023, 1535)) == (0, 0, 0)
        assert padded_img.getpixel((512, 768)) == (205, 118, 92)

    info_logs = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
    assert any("832x1216 -> 1024x1536" in msg for msg in info_logs), f"missing size log: {info_logs}"

    # Verify landscape -> 1536x1024 and square -> 1472x1472 buckets + fidelity bounds (1.0 -> 0.0, 0.0 -> 1.0)
    provider_max_fid = NaiNativeProvider(
        base_url="https://image.novelai.net",
        api_key="nai-pil-test-key-3",
        char_reference_fidelity=1.0,
        transport=httpx.MockTransport(handler),
    )
    res_land = await provider_max_fid.generate(
        ImageGenRequest(
            prompt="1girl, landscape",
            model="nai-diffusion-4-5-full",
            reference_images=[(landscape_png, "image/png")],
        )
    )
    assert res_land.meta["char_reference_padded_size"] == "1536x1024"
    assert captured[-1]["parameters"]["director_reference_secondary_strength_values"] == [0.0]

    provider_min_fid = NaiNativeProvider(
        base_url="https://image.novelai.net",
        api_key="nai-pil-test-key-4",
        char_reference_fidelity=0.0,
        transport=httpx.MockTransport(handler),
    )
    res_sq = await provider_min_fid.generate(
        ImageGenRequest(
            prompt="1girl, square",
            model="nai-diffusion-4-5-full",
            reference_images=[(square_png, "image/png")],
        )
    )
    assert res_sq.meta["char_reference_padded_size"] == "1472x1472"
    assert captured[-1]["parameters"]["director_reference_secondary_strength_values"] == [1.0]


@pytest.mark.asyncio
async def test_nai_char_ref_400_retry_and_degrade_logs_redacted_snippet_without_secrets(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """[STUB] Verify upstream 400 retry & degrade emit redacted upstream_snippet in WARNING logs
    and degrade_reason while strictly scrubbing API keys and Bearer/query tokens."""
    ref_png = _make_png(20, 30, (190, 120, 140))
    out_png = _make_png(16, 16, (100, 180, 130))
    zip_body = _make_zip([("out.png", out_png)])

    secret_api_key = "pst-UltraSecretNaiKey99887766"
    secret_body_key = "raw-api-key-leak-5566"
    secret_query_token = "qs-secret-token-7788"
    secret_bearer_2 = "sk-SecondSecretBearer443322"

    attempt = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempt
        attempt += 1
        if attempt == 1:
            return httpx.Response(
                400,
                json={
                    "error": (
                        f"director_reference_images invalid dimensions; "
                        f"auth=Bearer {secret_api_key} "
                        f"url=https://relay.example.com/ai?token={secret_query_token}"
                    ),
                    "api_key": secret_body_key,
                },
            )
        if attempt == 2:
            return httpx.Response(
                400,
                json={
                    "error": (
                        f"relay rejected director_reference data_uri; "
                        f"caller={secret_api_key} Bearer {secret_bearer_2}"
                    )
                },
            )
        return httpx.Response(200, content=zip_body, headers={"Content-Type": "application/zip"})

    provider = NaiNativeProvider(
        base_url="https://relay.example.com",
        api_key=secret_api_key,
        protocol_mode="native_ai",
        enable_char_reference=True,
        transport=httpx.MockTransport(handler),
    )

    with caplog.at_level(logging.WARNING, logger="app.image_gen.nai_native"):
        res = await provider.generate(
            ImageGenRequest(
                prompt="1girl, bedroom",
                model="nai-diffusion-4-5-full",
                reference_images=[(ref_png, "image/png")],
            )
        )

    assert attempt == 3
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    all_warning_text = "\n".join(warnings)

    # Diagnostic snippets MUST appear in _request_site and both fallback WARNING logs
    assert any("retrying once with data_uri" in w and "director_reference_images invalid dimensions" in w for w in warnings)
    assert any("degrading once to pure text-to-image" in w and "relay rejected director_reference data_uri" in w for w in warnings)
    assert any("returned HTTP 400" in w and "director_reference_images invalid dimensions" in w for w in warnings)

    # Zero secret leakage in logs or degrade_reason (primary bare_b64 error preserved)
    degrade_reason = res.meta["char_reference_degrade_reason"]
    assert isinstance(degrade_reason, str)
    assert degrade_reason.startswith("HTTP 400:")
    assert "director_reference_images invalid dimensions" in degrade_reason
    assert "relay rejected director_reference data_uri" not in degrade_reason
    for forbidden in (secret_api_key, secret_body_key, secret_query_token, secret_bearer_2):
        assert forbidden not in all_warning_text, f"secret leaked into WARNING logs: {forbidden}"
        assert forbidden not in degrade_reason, f"secret leaked into degrade_reason: {forbidden}"

    assert res.meta["char_reference_requested"] is True
    assert res.meta["char_reference_used"] is False
    assert res.meta["char_reference_mode"] == "degraded_t2i"
    assert res.meta["char_reference_degraded"] is True


@pytest.mark.asyncio
async def test_service_and_chat_image_persist_and_expose_char_ref_status_and_legacy_compat(
    tmp_path: Path,
) -> None:
    """[STUB] Verify ImageGenService persists char_reference_* into generated_images.params_json,
    exposes them in generate_image/query_history/update_asset (with legacy row compatibility),
    and chat_image passes them through attachments_json, return payload, and WS image_ready."""
    from app.chat.timeline_service import TimelineService
    from app.db.crypto import SecretManager
    from app.db.migrations import run_migrations
    from app.image_gen.service import ImageGenService
    from app.llm.client import LLMResult

    ref_png = _make_png(832, 1216, (235, 200, 210))
    out_png = _make_png(24, 32, (150, 175, 220))
    zip_body = _make_zip([("out.png", out_png)])
    mode_switch = {"degrade": False}

    def nai_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path != "/ai/generate-image":
            return httpx.Response(404)
        payload = json.loads(request.content.decode("utf-8"))
        has_ref = "director_reference_images" in payload.get("parameters", {})
        if mode_switch["degrade"] and has_ref:
            return httpx.Response(
                400,
                json={"error": "upstream rejected director_reference Bearer pst-MaskMeSecret123456"},
            )
        return httpx.Response(200, content=zip_body, headers={"Content-Type": "application/zip"})

    class _StubLLM:
        async def complete(self, **_kwargs: Any) -> LLMResult:
            return LLMResult(
                content="1girl, solo, silver hair, amber eyes, smiling selfie",
                thought_content="",
                raw_reasoning="",
                trace_id="tr_charref",
                provider_id="stub",
                model_id="stub-chat",
                latency_ms=4,
            )

    class _StubWSHub:
        def __init__(self) -> None:
            self.events: list[tuple[str, dict[str, Any]]] = []

        async def broadcast(self, event_type: str, payload: dict[str, Any]) -> None:
            self.events.append((event_type, dict(payload)))

    cfg = Settings(data_dir=tmp_path / "charref_persist_data", admin_password=TEST_PASSWORD)
    cfg.ensure_data_dirs()
    char_assets_dir = cfg.data_dir / "character-assets"
    char_assets_dir.mkdir(parents=True, exist_ok=True)
    ref_asset_id = "ca_fedcba9876543210"
    (char_assets_dir / f"{ref_asset_id}.png").write_bytes(ref_png)

    db = Database(cfg.db_path)
    await db.connect()
    try:
        await run_migrations(db)
        now = utc_now_iso()
        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO characters
                  (id, name, aliases_json, short_bio, persona_text, default_routine_json,
                   ref_image_asset_id, ref_image_etag, appearance_tags, sort_order, enabled, created_at, updated_at)
                VALUES
                  ('char_baitao', '白桃', '["桃桃"]', '软糯少女', '银发琥珀眸', '{}',
                   ?, 'etag_ref_1', 'silver hair, amber eyes', 0, 1, ?, ?)
                """,
                (ref_asset_id, now, now),
            )
            await conn.execute(
                """
                INSERT INTO character_states
                  (character_id, room_id, activity_text, sleep_state, energy, mood_joy, input_epoch, mood_updated_at, updated_at)
                VALUES ('char_baitao', 'home_living', '拍照', 'awake', 90, 8.0, 1, ?, ?)
                """,
                (now, now),
            )
            # Seed a legacy generated_images row with params_json lacking char_reference_* fields
            await conn.execute(
                """
                INSERT INTO generated_images (
                  id, character_id, message_id, kind, backend_type, model_id,
                  prompt, negative_prompt, params_json, file_ext, mime,
                  byte_size, etag, width, height, seed, pinned, created_at
                )
                VALUES (
                  'gen_legacy0000000001', 'char_baitao', NULL, 'chat_scene', 'nai_native', 'nai-diffusion-4-5-full',
                  'legacy prompt', '', '{"raw_prompt":"legacy prompt"}', 'png', 'image/png',
                  123, 'W/"legacy"', 832, 1216, 42, 0, ?
                )
                """,
                (now,),
            )

        timeline = TimelineService(db=db, settings=cfg)
        ws_hub = _StubWSHub()
        svc = ImageGenService(
            db=db,
            settings=cfg,
            secrets=SecretManager(cfg.secret_path),
            transport=httpx.MockTransport(nai_handler),
        )
        await svc.update_config(
            {
                "enabled": True,
                "active_backend": "nai_native",
                "nai_native": {
                    "api_key": "pst-ServiceKeySecret999999",
                    "model": "nai-diffusion-4-5-full",
                    "proxy_url": "",
                    "enable_char_reference": True,
                },
            }
        )

        try:
            import PIL  # noqa: F401
            expected_padded: str | None = "1024x1536"
        except ImportError:
            expected_padded = None

        # (1) Direct ImageGenService.generate_image() success path with reference image
        res_ok = await svc.generate_image(
            "1girl, solo, sunlit desk",
            character_id="char_baitao",
            kind="chat_scene",
            reference_images=[(ref_png, "image/png")],
        )
        assert res_ok["char_reference_used"] is True
        assert res_ok["char_reference_degraded"] is False
        assert res_ok["char_reference_mode"] == "bare_b64"
        assert res_ok["char_reference_degrade_reason"] is None
        assert res_ok["char_reference_padded_size"] == expected_padded

        row_ok = await db.fetchone(
            "SELECT params_json FROM generated_images WHERE id = ?",
            (res_ok.asset_id,),
        )
        assert row_ok is not None
        stored_ok = json.loads(row_ok["params_json"])
        assert stored_ok["char_reference_requested"] is True
        assert stored_ok["char_reference_used"] is True
        assert stored_ok["char_reference_mode"] == "bare_b64"
        assert stored_ok["char_reference_degraded"] is False
        assert stored_ok["char_reference_degrade_reason"] is None
        assert stored_ok["char_reference_padded_size"] == expected_padded

        # update_asset (PATCH pin) MUST also preserve char_reference_* fields
        pinned_ok = await svc.update_asset(res_ok.asset_id, pinned=True)
        assert pinned_ok["char_reference_used"] is True
        assert pinned_ok["char_reference_degraded"] is False
        assert pinned_ok["char_reference_mode"] == "bare_b64"
        assert pinned_ok["char_reference_padded_size"] == expected_padded

        # (2) Degraded 400 path through chat_image.generate_image_for_message -> DB + Gallery + WS
        mode_switch["degrade"] = True
        msg = await timeline.append_message(
            channel="phone",
            room_key="phone:char_baitao",
            sender_type="character",
            sender_id="char_baitao",
            visible_char_ids=["char_baitao"],
            content="刚拍好的自拍发你看看～",
        )
        chat_res = await generate_image_for_message(
            db=db,
            llm_client=_StubLLM(),
            image_gen_service=svc,
            timeline_service=timeline,
            ws_hub=ws_hub,
            message_id=int(msg["id"]),
            mode="selfie",
        )
        degraded_asset_id = chat_res["attachment"]["asset_id"]
        assert chat_res["char_reference_used"] is False
        assert chat_res["char_reference_degraded"] is True
        assert chat_res["char_reference_mode"] == "degraded_t2i"
        assert isinstance(chat_res["char_reference_degrade_reason"], str)
        assert "upstream rejected director_reference" in chat_res["char_reference_degrade_reason"]
        assert "pst-MaskMeSecret123456" not in chat_res["char_reference_degrade_reason"]

        # Attachment on return value, SQLite timeline_messages, and WS message.image_ready
        att_ret = chat_res["attachment"]
        assert att_ret["char_reference_used"] is False
        assert att_ret["char_reference_degraded"] is True
        assert att_ret["char_reference_mode"] == "degraded_t2i"
        assert att_ret["char_reference_degrade_reason"] == chat_res["char_reference_degrade_reason"]

        persisted_msg = await timeline.get_message(int(msg["id"]))
        assert persisted_msg is not None and len(persisted_msg["attachments"]) == 1
        persisted_att = persisted_msg["attachments"][0]
        assert persisted_att["char_reference_used"] is False
        assert persisted_att["char_reference_degraded"] is True
        assert persisted_att["char_reference_mode"] == "degraded_t2i"
        assert persisted_att["char_reference_degrade_reason"] == chat_res["char_reference_degrade_reason"]

        ready_events = [p for ev, p in ws_hub.events if ev == "message.image_ready"]
        assert len(ready_events) == 1
        assert ready_events[0]["char_reference_used"] is False
        assert ready_events[0]["char_reference_degraded"] is True
        assert ready_events[0]["char_reference_mode"] == "degraded_t2i"
        assert ready_events[0]["attachment"]["char_reference_degraded"] is True
        assert ready_events[0]["attachment"]["char_reference_degrade_reason"] == chat_res["char_reference_degrade_reason"]

        row_deg = await db.fetchone(
            "SELECT params_json FROM generated_images WHERE id = ?",
            (degraded_asset_id,),
        )
        assert row_deg is not None
        stored_deg = json.loads(row_deg["params_json"])
        assert stored_deg["char_reference_requested"] is True
        assert stored_deg["char_reference_used"] is False
        assert stored_deg["char_reference_degraded"] is True
        assert stored_deg["char_reference_mode"] == "degraded_t2i"
        assert stored_deg["char_reference_degrade_reason"] == chat_res["char_reference_degrade_reason"]

        # (3) Gallery query returns accurate fields for success, degraded, AND legacy rows
        history = await svc.query_history(limit=20)
        by_id = {it["id"]: it for it in history["items"]}

        assert by_id[res_ok.asset_id]["char_reference_used"] is True
        assert by_id[res_ok.asset_id]["char_reference_degraded"] is False
        assert by_id[res_ok.asset_id]["char_reference_mode"] == "bare_b64"
        assert by_id[res_ok.asset_id]["char_reference_degrade_reason"] is None
        assert by_id[res_ok.asset_id]["char_reference_padded_size"] == expected_padded

        assert by_id[degraded_asset_id]["char_reference_used"] is False
        assert by_id[degraded_asset_id]["char_reference_degraded"] is True
        assert by_id[degraded_asset_id]["char_reference_mode"] == "degraded_t2i"
        assert by_id[degraded_asset_id]["char_reference_degrade_reason"] == chat_res["char_reference_degrade_reason"]
        assert by_id[degraded_asset_id]["char_reference_padded_size"] == expected_padded

        legacy_item = by_id["gen_legacy0000000001"]
        assert legacy_item["char_reference_used"] is None
        assert legacy_item["char_reference_degraded"] is False
        assert legacy_item["char_reference_mode"] is None
        assert legacy_item["char_reference_degrade_reason"] is None
        assert legacy_item["char_reference_padded_size"] is None
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_nai_v5_director_reference_fixed_params_and_strength_range(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """[STUB] Verify NAI V5 director_reference contract: secondary_strength=[0], info_extracted=[1],
    strength allowed in [0.0, 5.0] (clamped above 5.0 / below 0.0), INFO log emitted, while V4.5
    still clamps strength to [0.0, 1.0] and applies inverted fidelity."""
    assert _is_nai_v5_model("nai-diffusion-5-full") is True
    assert _is_nai_v5_model("  NAI-DIFFUSION-5-CURATED ") is True
    assert _is_nai_v5_model("relay/nai-diffusion-5-full") is True
    assert _is_nai_v5_model("nai-diffusion-4-5-full") is False
    assert _is_nai_v5_model("nai-diffusion-4-full") is False
    assert _is_nai_v5_model("") is False

    ref_a = _make_png(16, 24, (210, 130, 150))
    ref_b = _make_png(20, 20, (110, 170, 210))
    out_png = _make_png(20, 28, (90, 180, 130))
    zip_body = _make_zip([("out.png", out_png)])

    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, content=zip_body, headers={"Content-Type": "application/zip"})

    # 1. Default strength=0.85 on nai-diffusion-5-full -> secondary=[0], info_extracted=[1], INFO log
    provider_v5_default = NaiNativeProvider(
        base_url="https://llm-relay.example.com",
        api_key="nai-v5-test-key",
        model="nai-diffusion-5-full",
        protocol_mode="native_ai",
        enable_char_reference=True,
        char_reference_strength=0.85,
        char_reference_fidelity=0.6,
        transport=httpx.MockTransport(handler),
    )
    with caplog.at_level(logging.INFO, logger="app.image_gen.nai_native"):
        res_default = await provider_v5_default.generate(
            ImageGenRequest(
                prompt="1girl, solo, morning light",
                model="nai-diffusion-5-full",
                reference_images=[(ref_a, "image/png")],
            )
        )
    p_default = captured[-1]["parameters"]
    assert p_default["director_reference_strength_values"] == [0.85]
    assert p_default["director_reference_secondary_strength_values"] == [0]
    assert p_default["director_reference_information_extracted"] == [1]
    assert type(p_default["director_reference_secondary_strength_values"][0]) is int
    assert type(p_default["director_reference_information_extracted"][0]) is int
    assert res_default.meta["char_reference_used"] is True
    assert res_default.meta["char_reference_degraded"] is False

    v5_info_logs = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
    assert any(
        "nai-diffusion-5-full" in msg
        and "strength=0.85" in msg
        and "info_extracted=1" in msg
        and "secondary_strength=0" in msg
        for msg in v5_info_logs
    ), f"expected V5 parameter mode INFO log, got: {v5_info_logs}"

    # 2. V5 legal strength=2.5 passes through unchanged across multiple reference images
    provider_v5_mid = NaiNativeProvider(
        base_url="https://llm-relay.example.com",
        api_key="nai-v5-test-key",
        enable_char_reference=True,
        char_reference_strength=2.5,
        char_reference_fidelity=0.8,
        transport=httpx.MockTransport(handler),
    )
    await provider_v5_mid.generate(
        ImageGenRequest(
            prompt="1girl, solo, cafe",
            model="nai-diffusion-5-full",
            reference_images=[(ref_a, "image/png"), (ref_b, "image/png")],
        )
    )
    p_mid = captured[-1]["parameters"]
    assert p_mid["director_reference_strength_values"] == [2.5, 2.5]
    assert p_mid["director_reference_secondary_strength_values"] == [0, 0]
    assert p_mid["director_reference_information_extracted"] == [1, 1]

    # Same provider targeting V4.5 MUST clamp strength to 1.0 and keep inverted fidelity (1 - 0.8 = 0.2)
    await provider_v5_mid.generate(
        ImageGenRequest(
            prompt="1girl, solo, library",
            model="nai-diffusion-4-5-full",
            reference_images=[(ref_a, "image/png")],
        )
    )
    p_v45 = captured[-1]["parameters"]
    assert p_v45["director_reference_strength_values"] == [1.0]
    assert p_v45["director_reference_secondary_strength_values"] == [0.2]
    assert p_v45["director_reference_information_extracted"] == [1.0]

    # 3. V5 strength > 5.0 clamps to 5.0 (both via constructor and direct attribute) & < 0.0 clamps to 0.0
    provider_v5_over = NaiNativeProvider(
        base_url="https://llm-relay.example.com",
        api_key="nai-v5-test-key",
        model="nai-diffusion-5-full",
        char_reference_strength=6.8,
        transport=httpx.MockTransport(handler),
    )
    await provider_v5_over.generate(
        ImageGenRequest(
            prompt="1girl, solo, garden",
            model="nai-diffusion-5-full",
            reference_images=[(ref_a, "image/png")],
        )
    )
    assert captured[-1]["parameters"]["director_reference_strength_values"] == [5.0]
    assert captured[-1]["parameters"]["director_reference_secondary_strength_values"] == [0]
    assert captured[-1]["parameters"]["director_reference_information_extracted"] == [1]

    provider_v5_over.char_reference_strength = 9.9
    await provider_v5_over.generate(
        ImageGenRequest(
            prompt="1girl, solo, rooftop",
            model="nai-diffusion-5-full",
            reference_images=[(ref_a, "image/png")],
        )
    )
    assert captured[-1]["parameters"]["director_reference_strength_values"] == [5.0]

    provider_v5_under = NaiNativeProvider(
        base_url="https://llm-relay.example.com",
        api_key="nai-v5-test-key",
        model="nai-diffusion-5-full",
        char_reference_strength=-0.5,
        transport=httpx.MockTransport(handler),
    )
    await provider_v5_under.generate(
        ImageGenRequest(
            prompt="1girl, solo, hallway",
            model="nai-diffusion-5-full",
            reference_images=[(ref_a, "image/png")],
        )
    )
    assert captured[-1]["parameters"]["director_reference_strength_values"] == [0.0]


@pytest.mark.asyncio
async def test_nai_char_ref_degrade_reason_preserves_bare_b64_primary_error_over_data_uri() -> None:
    """[STUB] When bare_b64 fails with a semantic 400 and data_uri fallback fails with a format 400,
    char_reference_degrade_reason MUST preserve the first bare_b64 error rather than letting the
    data_uri format error mask it."""
    ref_png = _make_png(16, 24, (205, 118, 92))
    out_png = _make_png(16, 24, (90, 170, 130))
    zip_body = _make_zip([("out.png", out_png)])

    attempts: list[dict[str, Any]] = []

    def relay_like_handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        attempts.append(payload)
        if len(attempts) == 1:
            return httpx.Response(
                400,
                json={
                    "error": (
                        "V5 参考强度须为 0 到 5 的有限数值；"
                        "information_extracted 固定为 1，secondary_strength 固定为 0。"
                    )
                },
            )
        if len(attempts) == 2:
            return httpx.Response(
                400,
                json={"error": "director_reference_images must contain a valid PNG, JPEG or WebP"},
            )
        return httpx.Response(200, content=zip_body, headers={"Content-Type": "application/zip"})

    provider = NaiNativeProvider(
        base_url="https://llm-relay.example.com",
        api_key="nai-relay-test-key",
        model="nai-diffusion-5-full",
        protocol_mode="native_ai",
        enable_char_reference=True,
        transport=httpx.MockTransport(relay_like_handler),
    )
    res = await provider.generate(
        ImageGenRequest(
            prompt="1girl, solo, cozy room",
            model="nai-diffusion-5-full",
            reference_images=[(ref_png, "image/png")],
        )
    )

    assert len(attempts) == 3
    assert not attempts[0]["parameters"]["director_reference_images"][0].startswith("data:")
    assert attempts[1]["parameters"]["director_reference_images"][0].startswith("data:image/png;base64,")
    assert not any(k.startswith("director_reference_") for k in attempts[2]["parameters"])
    assert res.meta["char_reference_used"] is False
    assert res.meta["char_reference_mode"] == "degraded_t2i"
    assert res.meta["char_reference_degraded"] is True

    reason = res.meta["char_reference_degrade_reason"]
    assert isinstance(reason, str)
    assert reason.startswith("HTTP 400:")
    assert "V5 参考强度须为 0 到 5 的有限数值" in reason
    assert "information_extracted 固定为 1" in reason
    assert "must contain a valid PNG, JPEG or WebP" not in reason

    # Fallback edge case: if primary bare_b64 body is empty, preserve secondary error snippet & status
    empty_attempts = 0

    def empty_primary_handler(_request: httpx.Request) -> httpx.Response:
        nonlocal empty_attempts
        empty_attempts += 1
        if empty_attempts == 1:
            return httpx.Response(400, content=b"")
        if empty_attempts == 2:
            return httpx.Response(422, json={"error": "director_reference unsupported on relay"})
        return httpx.Response(200, content=zip_body, headers={"Content-Type": "application/zip"})

    provider_empty = NaiNativeProvider(
        base_url="https://relay.example.com",
        api_key="nai-empty-primary-key",
        protocol_mode="native_ai",
        enable_char_reference=True,
        transport=httpx.MockTransport(empty_primary_handler),
    )
    res_empty = await provider_empty.generate(
        ImageGenRequest(
            prompt="1girl, solo",
            model="nai-diffusion-4-5-full",
            reference_images=[(ref_png, "image/png")],
        )
    )
    assert res_empty.meta["char_reference_degraded"] is True
    assert res_empty.meta["char_reference_degrade_reason"] is not None
    assert res_empty.meta["char_reference_degrade_reason"].startswith("HTTP 422:")
    assert "director_reference unsupported on relay" in res_empty.meta["char_reference_degrade_reason"]
