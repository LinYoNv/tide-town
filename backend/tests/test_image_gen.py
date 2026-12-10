"""Unit & integration tests for image generation providers, encrypted config service,
REST API endpoints, ETag/304 asset serving, path traversal defenses, and pinned-safe LRU eviction.

All external HTTP calls use ``httpx.MockTransport`` and are explicitly labeled ``[STUB]``.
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
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

from app.api import auth as auth_api
from app.api import image_gen as image_gen_api
from app.auth.service import AuthService
from app.config import AppError, Settings
from app.db.crypto import ENC_PREFIX, SecretManager
from app.db.database import Database
from app.db.migrations import run_migrations
from app.image_gen.base import ImageGenError
from app.image_gen.gpt_image import GptImageProvider, normalize_gpt_image_endpoint
from app.image_gen.nai_native import (
    NaiNativeProvider,
    extract_zip_images,
    normalize_nai_endpoint,
)
from app.image_gen.service import IMAGE_GEN_CONFIG_KEY, ImageGenService
from app.image_gen.sta1n import Sta1nProvider
from app.image_gen.types import (
    DEFAULT_ARTIST_PRESETS,
    NAI_QUICK_BASE_URLS,
    ImageGenRequest,
    build_default_artist_slots,
    extract_image_dimensions,
    normalize_artist_slots,
    normalize_nai_size,
    normalize_prompt,
    resolve_default_sta1n_base_url,
)
from app.runtime import AppContainer

TEST_PASSWORD = "ImageGenTestPassword!2026"


# ---------------------------------------------------------------------------
# Deterministic PNG / ZIP / FastAPI test helpers
# ---------------------------------------------------------------------------


def _make_png(width: int = 8, height: int = 6, rgb: tuple[int, int, int] = (200, 109, 78)) -> bytes:
    """Build a valid minimal RGB PNG with controllable dimensions and payload size."""

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    row = bytes([0]) + bytes(rgb) * width
    raw_scanlines = row * height
    idat = zlib.compress(raw_scanlines, level=0)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def _make_zip(entries: list[tuple[str, bytes]], *, compress: int = zipfile.ZIP_DEFLATED) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=compress) as zf:
        for name, data in entries:
            zf.writestr(name, data)
    return buf.getvalue()


def _collect_keys_and_strings(obj: Any) -> tuple[set[str], list[str]]:
    keys: set[str] = set()
    strings: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            keys.add(str(k))
            sub_k, sub_s = _collect_keys_and_strings(v)
            keys.update(sub_k)
            strings.extend(sub_s)
    elif isinstance(obj, list):
        for item in obj:
            sub_k, sub_s = _collect_keys_and_strings(item)
            keys.update(sub_k)
            strings.extend(sub_s)
    elif isinstance(obj, str):
        strings.append(obj)
    return keys, strings


def _build_test_app(
    tmp_path: Path,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
    cache_max_bytes_override: int | None = None,
) -> FastAPI:
    cfg = Settings(
        data_dir=tmp_path / "data",
        admin_password=TEST_PASSWORD,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        cfg.ensure_data_dirs()
        db = Database(cfg.db_path)
        await db.connect()
        await run_migrations(db)

        secrets = SecretManager(cfg.secret_path)
        auth_service = AuthService(db=db, settings=cfg)
        await auth_service.ensure_password_initialized()
        image_gen_service = ImageGenService(
            db=db,
            settings=cfg,
            secrets=secrets,
            transport=transport,
            cache_max_bytes_override=cache_max_bytes_override,
        )

        app.state.container = AppContainer(
            settings=cfg,
            db=db,
            secrets=secrets,
            auth_service=auth_service,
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
    app.include_router(image_gen_api.router)
    return app


def _login(client: TestClient) -> dict[str, str]:
    resp = client.post(
        "/api/auth/login",
        json={"password": TEST_PASSWORD, "device_name": "pytest-image-gen", "issue_token": True},
    )
    assert resp.status_code == 200, resp.text
    token = resp.json()["token"]
    assert isinstance(token, str) and token
    return {"Authorization": f"Bearer {token}"}


# ---------------------------------------------------------------------------
# 1. Pure utilities sanity checks
# ---------------------------------------------------------------------------


def test_pure_prompt_size_and_dimension_helpers() -> None:
    # Prompt normalization preserves NAI ::...:: and bracket weights while converting newlines
    raw = "1girl,\n1.2::silver hair, glowing eyes::\n{soft lighting},  , [detailed]\n"
    normalized = normalize_prompt(raw)
    assert "1.2::silver hair, glowing eyes::" in normalized
    assert "{soft lighting}" in normalized
    assert "[detailed]" in normalized
    assert "\n" not in normalized

    # NAI size normalization snaps to multiples of 64 within area ceiling
    w, h = normalize_nai_size(830, 1220)
    assert w % 64 == 0 and h % 64 == 0
    assert w * h <= 3_145_728
    w2, h2 = normalize_nai_size(3000, 3000)
    assert w2 <= 1920 and h2 <= 1920 and w2 * h2 <= 3_145_728

    # Endpoint normalizers
    assert normalize_nai_endpoint("https://relay-a.example.com/v1/images/generations") == "https://relay-a.example.com/ai/generate-image"
    assert normalize_nai_endpoint("https://relay-b.example.com/v1", "native_ai") == "https://relay-b.example.com/ai/generate-image"
    assert normalize_nai_endpoint("https://relay.example.com/v1", "legacy_openai") == "https://relay.example.com/v1/images/generations"
    assert normalize_gpt_image_endpoint("https://api.openai.com", "images_api") == "https://api.openai.com/v1/images/generations"
    assert normalize_gpt_image_endpoint("https://relay.example.com/v1", "images_api") == "https://relay.example.com/v1/images/generations"
    assert normalize_gpt_image_endpoint("https://relay.example.com/v1", "chat_completions") == "https://relay.example.com/v1/chat/completions"

    # Dimension extraction on generated PNG
    png = _make_png(32, 48)
    assert extract_image_dimensions(png) == (32, 48)


# ---------------------------------------------------------------------------
# 2. sta1n provider tests ([STUB] httpx.MockTransport)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_sta1n_web_jobs_submit_poll_download_success() -> None:
    """[STUB] Verify sta1n POST /api/web/jobs -> poll GET /api/jobs/{id} -> download imageUrl."""
    png = _make_png(16, 24)
    seen_requests: list[tuple[str, str]] = []
    submitted_payload: dict[str, Any] = {}
    poll_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal poll_count, submitted_payload
        seen_requests.append((request.method, request.url.path))
        if request.method == "POST" and request.url.path == "/api/web/jobs":
            submitted_payload = json.loads(request.content.decode("utf-8"))
            return httpx.Response(202, json={"id": "job_abc123", "status": "queued", "cost": 2})
        if request.method == "GET" and request.url.path == "/api/jobs/job_abc123":
            assert request.headers.get("x-user-token") == "sta1n-secret-tok-9999"
            poll_count += 1
            if poll_count == 1:
                return httpx.Response(200, json={"id": "job_abc123", "status": "running"})
            return httpx.Response(
                200,
                json={"id": "job_abc123", "status": "done", "imageUrl": "/files/job_abc123.png"},
            )
        if request.method == "GET" and request.url.path == "/files/job_abc123.png":
            return httpx.Response(200, content=png, headers={"Content-Type": "image/png"})
        return httpx.Response(404)

    provider = Sta1nProvider(
        base_url="https://nai-relay.example.com",
        token="sta1n-secret-tok-9999",
        poll_interval=0.0,
        transport=httpx.MockTransport(handler),
    )
    req = ImageGenRequest(
        prompt="1girl, sunlit cafe, warm dress",
        artist_tags="best quality, pastel colors",
        negative_prompt="lowres, blurry",
        model="nai-diffusion-4-5-full",
        size_tier="竖图",
        steps=32,
        scale=6.0,
        cfg_rescale=0.8,
        sampler="k_dpmpp_2m_sde",
        noise_schedule="karras",
    )
    result = await provider.generate(req)

    assert result.backend == "sta1n"
    assert result.model == "nai-diffusion-4-5-full"
    assert len(result.images) == 1
    assert result.images[0].data == png
    assert result.images[0].width == 16 and result.images[0].height == 24
    assert result.meta["channel"] == "web_jobs"
    assert result.meta["polls"] == 2
    assert result.meta["cost"] == 2
    assert submitted_payload == {
        "token": "sta1n-secret-tok-9999",
        "tag": "1girl, sunlit cafe, warm dress",
        "artist": "best quality, pastel colors",
        "model": "nai-diffusion-4-5-full",
        "size": "竖图",
        "steps": 32,
        "scale": 6.0,
        "cfg": 0.8,
        "sampler": "k_dpmpp_2m_sde",
        "negative": "lowres, blurry",
        "noise_schedule": "karras",
        "nocache": 1,
    }
    assert seen_requests == [
        ("POST", "/api/web/jobs"),
        ("GET", "/api/jobs/job_abc123"),
        ("GET", "/api/jobs/job_abc123"),
        ("GET", "/files/job_abc123.png"),
    ]


@pytest.mark.asyncio
async def test_sta1n_x_error_header_rejected() -> None:
    """[STUB] Verify sta1n response header ``x-error: 1`` fails even when body is valid PNG."""
    placeholder_png = _make_png(8, 8)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/web/jobs":
            return httpx.Response(200, json={"id": "job_err1", "status": "queued"})
        if request.url.path == "/api/jobs/job_err1":
            return httpx.Response(200, json={"status": "done", "imageUrl": "/img/error_placeholder.png"})
        if request.url.path == "/img/error_placeholder.png":
            return httpx.Response(200, content=placeholder_png, headers={"x-error": "1"})
        return httpx.Response(404)

    provider = Sta1nProvider(
        base_url="https://nai-relay.example.com",
        token="sta1n-tok-err",
        poll_interval=0.0,
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(ImageGenError) as exc_info:
        await provider.generate(ImageGenRequest(prompt="1girl, smile", size_tier="竖图"))
    assert exc_info.value.code == "ERR_STA1N_ERROR_PLACEHOLDER"


@pytest.mark.asyncio
async def test_sta1n_404_falls_back_to_legacy_get_with_step_clamp_and_redacted_logs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """[STUB] Verify 404 on /api/web/jobs auto-falls back to GET /generate with steps <= 28 & token redaction."""
    png = _make_png(12, 16)
    captured_query: dict[str, list[str]] = {}
    secret_token = "sta1n-SUPER-SECRET-TOKEN-4242"

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/api/web/jobs":
            return httpx.Response(404, text="Not Found")
        if request.method == "GET" and request.url.path == "/generate":
            parsed = urlsplit(str(request.url))
            captured_query.update(parse_qs(parsed.query, keep_blank_values=True))
            return httpx.Response(200, content=png, headers={"Content-Type": "image/png"})
        return httpx.Response(500)

    provider = Sta1nProvider(
        base_url="https://nai-relay.example.com",
        token=secret_token,
        poll_interval=0.0,
        transport=httpx.MockTransport(handler),
    )
    with caplog.at_level(logging.INFO, logger="app.image_gen.sta1n"):
        result = await provider.generate(
            ImageGenRequest(prompt="1girl, seaside", steps=44, size_tier="横图")
        )

    assert result.meta["channel"] == "legacy_get"
    assert result.meta["effective_steps"] == 28
    assert result.meta["steps_clamped"] is True
    assert captured_query["steps"] == ["28"]
    assert captured_query["size"] == ["横图"]
    assert captured_query["nocache"] == ["1"]
    assert captured_query["token"] == [secret_token]

    joined_logs = "\n".join(rec.getMessage() for rec in caplog.records)
    assert secret_token not in joined_logs
    assert "token=***" in joined_logs


@pytest.mark.asyncio
async def test_sta1n_quota_query() -> None:
    """[STUB] Verify sta1n POST /api/api/getUser quota lookup."""
    seen_body: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal seen_body
        assert request.method == "POST"
        assert request.url.path == "/api/api/getUser"
        seen_body = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={"status": "ok", "data": {"value": 88, "balance": 1250, "enabled": True}},
        )

    provider = Sta1nProvider(
        base_url="https://nai-relay.example.com",
        token="sta1n-quota-tok",
        transport=httpx.MockTransport(handler),
    )
    quota = await provider.fetch_quota()
    assert seen_body == {"toUserId": "sta1n-quota-tok"}
    assert quota.ok is True
    assert quota.value == 88
    assert quota.balance == 1250
    assert quota.enabled is True


# ---------------------------------------------------------------------------
# 3. nai_native provider tests ([STUB] httpx.MockTransport)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_nai_native_zip_unpack_and_payload_contract() -> None:
    """[STUB] Verify native /ai/generate-image ZIP unpacking & v4_prompt / V5 noise_schedule payload."""
    png = _make_png(20, 30)
    archive = _make_zip([("metadata.txt", b"ignored non-image"), ("image_0.png", png)])
    captured_payload: dict[str, Any] = {}
    captured_path = ""

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal captured_payload, captured_path
        captured_path = request.url.path
        assert request.headers.get("authorization") == "Bearer nai-key-1234"
        captured_payload = json.loads(request.content.decode("utf-8"))
        return httpx.Response(200, content=archive, headers={"Content-Type": "application/zip"})

    provider = NaiNativeProvider(
        base_url="https://image.novelai.net/v1/images/generations",
        api_key="nai-key-1234",
        transport=httpx.MockTransport(handler),
    )
    res = await provider.generate(
        ImageGenRequest(
            prompt="1girl, rainy window",
            artist_tags="best quality",
            negative_prompt="lowres",
            model="nai-diffusion-5-full",
            width=830,
            height=1220,
            steps=26,
            scale=6.0,
            cfg_rescale=0.5,
            noise_schedule="exponential",  # V5 must force karras
            seed=424242,
        )
    )

    assert captured_path == "/ai/generate-image"
    assert captured_payload["action"] == "generate"
    assert captured_payload["model"] == "nai-diffusion-5-full"
    params = captured_payload["parameters"]
    assert params["params_version"] == 3
    assert params["width"] % 64 == 0 and params["height"] % 64 == 0
    assert params["noise_schedule"] == "karras"
    assert params["seed"] == 424242
    assert params["ucPreset"] == 3
    assert params["qualityToggle"] is False
    assert "v4_prompt" in params and "v4_negative_prompt" in params
    assert res.meta["response_format"] == "zip"
    assert len(res.images) == 1
    assert res.images[0].data == png
    assert res.images[0].width == 20 and res.images[0].height == 30


def test_nai_native_zip_bomb_blocked() -> None:
    """Verify ZIP bomb defenses reject both decompressed byte ceiling and >6 images."""
    # (a) Exceeding max_total_bytes ceiling
    big_blob = b"\x89PNG\r\n\x1a\n" + (b"\x00" * 4096)
    bomb_zip = _make_zip([("huge.png", big_blob)])
    with pytest.raises(ImageGenError) as exc_size:
        extract_zip_images(bomb_zip, max_total_bytes=1024)
    assert exc_size.value.code == "ERR_NAI_ZIP_BOMB"

    # (b) Exceeding max_images (7 PNGs > limit 6)
    tiny_png = _make_png(2, 2)
    too_many_zip = _make_zip([(f"img_{i}.png", tiny_png) for i in range(7)])
    with pytest.raises(ImageGenError) as exc_cnt:
        extract_zip_images(too_many_zip, max_images=6)
    assert exc_cnt.value.code == "ERR_NAI_ZIP_BOMB"


@pytest.mark.asyncio
async def test_nai_native_json_images_and_legacy_openai_mode() -> None:
    """[STUB] Verify relay JSON images[].image parsing and legacy_openai /v1/images/generations mode."""
    png = _make_png(10, 10)
    b64_png = base64.b64encode(png).decode("ascii")

    # Relay JSON `images[].image` with data URI prefix
    def relay_json_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/ai/generate-image"
        return httpx.Response(
            200,
            json={"images": [{"image": f"data:image/png;base64,{b64_png}"}]},
        )

    sb_provider = NaiNativeProvider(
        base_url="https://relay-b.example.com",
        api_key="sb-key",
        transport=httpx.MockTransport(relay_json_handler),
    )
    sb_res = await sb_provider.generate(ImageGenRequest(prompt="1girl, bookstore"))
    assert sb_res.meta["response_format"] == "json"
    assert sb_res.images[0].data == png

    # Legacy OpenAI wrapper mode
    legacy_payload: dict[str, Any] = {}

    def legacy_handler(request: httpx.Request) -> httpx.Response:
        nonlocal legacy_payload
        assert request.url.path == "/v1/images/generations"
        legacy_payload = json.loads(request.content.decode("utf-8"))
        return httpx.Response(200, json={"data": [{"b64_json": b64_png}]})

    legacy_provider = NaiNativeProvider(
        base_url="https://old-relay.example.com/v1",
        api_key="legacy-key",
        protocol_mode="legacy_openai",
        transport=httpx.MockTransport(legacy_handler),
    )
    legacy_res = await legacy_provider.generate(
        ImageGenRequest(prompt="1girl, autumn park", model="nai-diffusion-3")
    )
    assert legacy_res.meta["protocol_mode"] == "legacy_openai"
    assert "parameters" in legacy_payload
    assert "v4_prompt" not in legacy_payload["parameters"]
    assert legacy_res.images[0].data == png


@pytest.mark.asyncio
async def test_nai_native_failover_on_502_and_refuse_failover_on_read_timeout() -> None:
    """[STUB] Verify 502 triggers safe failover to backup, while ReadTimeout NEVER fails over."""
    png = _make_png(14, 14)
    zip_bytes = _make_zip([("out.png", png)])

    # Case A: Primary HTTP 502 -> safe failover to backup succeeds
    calls_502: list[str] = []

    def handler_502(request: httpx.Request) -> httpx.Response:
        calls_502.append(request.url.host)
        if request.url.host == "primary.example.com":
            assert request.headers.get("authorization") == "Bearer primary-key"
            return httpx.Response(502, text="Bad Gateway")
        if request.url.host == "backup.example.com":
            assert request.headers.get("authorization") == "Bearer backup-key"
            return httpx.Response(200, content=zip_bytes)
        return httpx.Response(404)

    provider_ok = NaiNativeProvider(
        base_url="https://primary.example.com",
        api_key="primary-key",
        enable_fallback=True,
        backup_base_url="https://backup.example.com",
        backup_api_key="backup-key",
        transport=httpx.MockTransport(handler_502),
    )
    res_ok = await provider_ok.generate(ImageGenRequest(prompt="1girl, lantern"))
    assert calls_502 == ["primary.example.com", "backup.example.com"]
    assert res_ok.meta["failover_used"] is True
    assert res_ok.meta["site"] == "backup"
    assert res_ok.images[0].data == png

    # Case B: Primary ReadTimeout -> MUST NOT switch to backup (prevents duplicate billing!)
    calls_timeout: list[str] = []

    def handler_timeout(request: httpx.Request) -> httpx.Response:
        calls_timeout.append(request.url.host)
        raise httpx.ReadTimeout("upstream timed out after charging")

    provider_no_failover = NaiNativeProvider(
        base_url="https://primary.example.com",
        api_key="primary-key",
        enable_fallback=True,
        backup_base_url="https://backup.example.com",
        backup_api_key="backup-key",
        transport=httpx.MockTransport(handler_timeout),
    )
    with pytest.raises(ImageGenError) as exc_info:
        await provider_no_failover.generate(ImageGenRequest(prompt="1girl, lantern"))
    assert exc_info.value.code == "ERR_NAI_READ_TIMEOUT"
    assert exc_info.value.safe_to_failover is False
    assert calls_timeout == ["primary.example.com"]


# ---------------------------------------------------------------------------
# 4. gpt_image provider tests ([STUB] httpx.MockTransport)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gpt_image_images_api_omits_response_format_and_chat_mode_extracts_base64() -> None:
    """[STUB] Verify GPT Image images_api NEVER sends response_format and chat_completions extracts base64."""
    png = _make_png(18, 18)
    b64_png = base64.b64encode(png).decode("ascii")

    # (a) images_api mode
    sent_images_payload: dict[str, Any] = {}

    def images_handler(request: httpx.Request) -> httpx.Response:
        nonlocal sent_images_payload
        assert request.url.path == "/v1/images/generations"
        assert request.headers.get("authorization") == "Bearer sk-gpt-test-1234"
        sent_images_payload = json.loads(request.content.decode("utf-8"))
        return httpx.Response(200, json={"data": [{"b64_json": b64_png}]})

    img_provider = GptImageProvider(
        base_url="https://api.openai.com",
        api_key="sk-gpt-test-1234",
        model="gpt-image-1",
        api_mode="images_api",
        size="1024x1024",
        quality="high",
        output_format="png",
        background="auto",
        transport=httpx.MockTransport(images_handler),
    )
    img_res = await img_provider.generate(
        ImageGenRequest(
            prompt="watercolor town street at golden hour",
            artist_tags="SHOULD_NOT_BE_PREPENDED",
        )
    )
    assert "response_format" not in sent_images_payload
    assert "background" not in sent_images_payload  # auto must not be sent
    assert sent_images_payload["model"] == "gpt-image-1"
    assert sent_images_payload["prompt"] == "watercolor town street at golden hour"
    assert "SHOULD_NOT_BE_PREPENDED" not in sent_images_payload["prompt"]
    assert img_res.images[0].data == png

    # (b) chat_completions mode regex base64 extraction
    def chat_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": f"Here is your illustration:\n![art](data:image/png;base64,{b64_png})\nEnjoy!",
                        }
                    }
                ]
            },
        )

    chat_provider = GptImageProvider(
        base_url="https://relay.example.com/v1",
        api_key="sk-gpt-chat-5678",
        model="gpt-image-1.5",
        api_mode="chat_completions",
        transport=httpx.MockTransport(chat_handler),
    )
    chat_res = await chat_provider.generate(ImageGenRequest(prompt="cozy seaside bookstore"))
    assert chat_res.meta["api_mode"] == "chat_completions"
    assert chat_res.images[0].data == png


# ---------------------------------------------------------------------------
# 5. Encrypted multi-backend config, API auth, ETag/304, traversal & LRU
# ---------------------------------------------------------------------------


def test_encrypted_config_multi_backend_isolation_clear_and_validation(tmp_path: Path) -> None:
    """Verify 3-backend secrets encrypt independently, survive backend switches, clear cleanly, and reject invalid input."""
    app = _build_test_app(tmp_path)
    sta1n_secret = "sta1n-tok-alpha-1111"
    nai_secret = "nai-key-beta-2222"
    backup_secret = "nai-backup-gamma-3333"
    gpt_secret = "sk-gpt-delta-4444"

    with TestClient(app) as client:
        headers = _login(client)

        # Initial defaults + presets
        r0 = client.get("/api/image-gen/config", headers=headers)
        assert r0.status_code == 200, r0.text
        cfg0 = r0.json()
        assert cfg0["enabled"] is False
        assert cfg0["active_backend"] == "sta1n"
        assert cfg0["cache_max_mb"] == 1024
        assert cfg0["request_timeout"] == 180
        assert cfg0["sta1n"]["size_tier"] == "竖图"
        assert cfg0["sta1n"]["bypass_system_proxy"] is True
        assert cfg0["nai_native"]["proxy_url"] == "socks5h://127.0.0.1:1080"
        assert cfg0["gpt_image"]["proxy_url"] == "socks5h://127.0.0.1:1080"
        assert len(cfg0["presets"]["artists"]) == len(DEFAULT_ARTIST_PRESETS) == 6
        assert cfg0["cache_files"] == 0 and cfg0["cache_bytes"] == 0

        # Save all 3 backends' secrets and parameters
        r1 = client.put(
            "/api/image-gen/config",
            headers=headers,
            json={
                "enabled": True,
                "active_backend": "sta1n",
                "sta1n": {"token": sta1n_secret, "size_tier": "横图"},
                "nai_native": {
                    "api_key": nai_secret,
                    "backup_base_url": "https://relay-b.example.com",
                    "backup_api_key": backup_secret,
                    "enable_fallback": True,
                    "proxy_url": "socks5://127.0.0.1:1080",
                },
                "gpt_image": {
                    "api_key": gpt_secret,
                    "model": "gpt-image-1.5",
                    "api_mode": "chat_completions",
                },
                "steps": 28,
                "cfg_rescale": 0.75,
            },
        )
        assert r1.status_code == 200, r1.text
        cfg1 = r1.json()
        assert cfg1["sta1n"]["has_token"] is True
        assert cfg1["sta1n"]["token_hint"] == "****1111"
        assert cfg1["nai_native"]["has_api_key"] is True
        assert cfg1["nai_native"]["api_key_hint"] == "****2222"
        assert cfg1["nai_native"]["has_backup_api_key"] is True
        assert cfg1["nai_native"]["backup_api_key_hint"] == "****3333"
        assert cfg1["nai_native"]["proxy_url"] == "socks5h://127.0.0.1:1080"
        assert cfg1["gpt_image"]["has_api_key"] is True
        assert cfg1["gpt_image"]["api_key_hint"] == "****4444"

        # Assert ZERO *_enc fields or plaintext secrets leak in public API response
        pub_keys, pub_strings = _collect_keys_and_strings(cfg1)
        assert not any(k.endswith("_enc") for k in pub_keys)
        for secret in (sta1n_secret, nai_secret, backup_secret, gpt_secret):
            assert all(secret not in s for s in pub_strings)

        # Assert DB stores AES-256-GCM enc:v1: ciphertexts only (via independent sync sqlite3 connection)
        db_path = app.state.container.settings.db_path
        with sqlite3.connect(str(db_path)) as raw_conn:
            row = raw_conn.execute(
                "SELECT value_json FROM system_config WHERE key = ?",
                (IMAGE_GEN_CONFIG_KEY,),
            ).fetchone()
        assert row is not None
        raw_db_cfg = json.loads(row[0])
        assert raw_db_cfg["sta1n"]["token_enc"].startswith(ENC_PREFIX)
        assert raw_db_cfg["nai_native"]["api_key_enc"].startswith(ENC_PREFIX)
        assert raw_db_cfg["nai_native"]["backup_api_key_enc"].startswith(ENC_PREFIX)
        assert raw_db_cfg["gpt_image"]["api_key_enc"].startswith(ENC_PREFIX)
        raw_json = json.dumps(raw_db_cfg, ensure_ascii=False)
        for secret in (sta1n_secret, nai_secret, backup_secret, gpt_secret):
            assert secret not in raw_json

        # Switch active_backend across all 3 channels -> ZERO secrets or settings lost!
        for next_backend in ("nai_native", "gpt_image", "sta1n"):
            sw = client.put(
                "/api/image-gen/config",
                headers=headers,
                json={"active_backend": next_backend},
            )
            assert sw.status_code == 200, sw.text
            scfg = sw.json()
            assert scfg["active_backend"] == next_backend
            assert scfg["sta1n"]["has_token"] is True and scfg["sta1n"]["size_tier"] == "横图"
            assert scfg["nai_native"]["has_api_key"] is True
            assert scfg["nai_native"]["has_backup_api_key"] is True
            assert scfg["gpt_image"]["has_api_key"] is True and scfg["gpt_image"]["model"] == "gpt-image-1.5"

        # Clear individual secrets without affecting the others
        rc = client.put(
            "/api/image-gen/config",
            headers=headers,
            json={
                "sta1n": {"clear_token": True},
                "nai_native": {"clear_backup_api_key": True},
                "gpt_image": {"clear_api_key": True},
            },
        )
        assert rc.status_code == 200, rc.text
        cleared = rc.json()
        assert cleared["sta1n"]["has_token"] is False and cleared["sta1n"]["token_hint"] is None
        assert cleared["nai_native"]["has_api_key"] is True
        assert cleared["nai_native"]["has_backup_api_key"] is False
        assert cleared["gpt_image"]["has_api_key"] is False

        # Invalid proxy URL & numeric bounds -> 400
        bad_payloads: list[dict[str, Any]] = [
            {"nai_native": {"proxy_url": "ftp://bad.proxy:21"}},
            {"gpt_image": {"proxy_url": "http://127.0.0.1:99999"}},
            {"cache_max_mb": 16},
            {"cache_max_mb": 8192},
            {"request_timeout": 5},
            {"request_timeout": 999},
            {"steps": 0},
            {"steps": 99},
            {"cfg_rescale": 1.5},
            {"active_backend": "midjourney"},
            {"sta1n": {"size_tier": "portrait_invalid"}},
        ]
        for bad in bad_payloads:
            resp = client.put("/api/image-gen/config", headers=headers, json=bad)
            assert resp.status_code == 400, f"Expected 400 for {bad}, got {resp.status_code}: {resp.text}"


def test_api_auth_401_test_endpoint_etag_304_traversal_and_pinned_lru(tmp_path: Path) -> None:
    """[STUB] Verify 401 auth guard, test generation when disabled, ETag/304, traversal blocks, and pinned-safe LRU."""
    # Build 3 distinct PNG payloads (~600+ bytes each) so tight LRU budget evicts cleanly
    pngs = [
        _make_png(20, 12, (200, 100, 80)),
        _make_png(20, 12, (94, 131, 109)),
        _make_png(20, 12, (70, 110, 160)),
        _make_png(20, 12, (160, 130, 90)),
    ]
    img_idx = 0

    def mock_handler(request: httpx.Request) -> httpx.Response:
        nonlocal img_idx
        if request.url.path == "/api/api/getUser":
            return httpx.Response(200, json={"status": "ok", "data": {"value": 10, "balance": 500, "enabled": True}})
        if request.url.path == "/v1/images/generations":
            chosen = pngs[img_idx % len(pngs)]
            img_idx += 1
            return httpx.Response(
                200,
                json={"data": [{"b64_json": base64.b64encode(chosen).decode("ascii")}]},
            )
        return httpx.Response(404)

    # Set cache limit to slightly larger than 2 images (~2.2x one image) so 3rd unpinned image triggers LRU
    single_size = len(pngs[0])
    tight_limit = int(single_size * 2.3)

    app = _build_test_app(
        tmp_path,
        transport=httpx.MockTransport(mock_handler),
        cache_max_bytes_override=tight_limit,
    )

    with TestClient(app) as client:
        # 1. Unauthenticated access MUST be rejected with 401 across all endpoints
        assert client.get("/api/image-gen/config").status_code == 401
        assert client.put("/api/image-gen/config", json={"enabled": True}).status_code == 401
        assert client.post("/api/image-gen/test", json={"prompt": "test"}).status_code == 401
        assert client.post("/api/image-gen/quota", json={}).status_code == 401
        assert client.get("/api/image-gen/history").status_code == 401
        assert client.get("/api/image-gen/assets/gen_0123456789abcdef").status_code == 401
        assert client.delete("/api/image-gen/assets/gen_0123456789abcdef").status_code == 401
        assert client.delete("/api/image-gen/assets").status_code == 401

        headers = _login(client)

        # Configure credentials while keeping global `enabled=False`
        put_resp = client.put(
            "/api/image-gen/config",
            headers=headers,
            json={
                "enabled": False,
                "active_backend": "gpt_image",
                "sta1n": {"base_url": "https://nai-relay.example.com", "token": "sta1n-tok-quota"},
                "gpt_image": {"api_key": "sk-gpt-test-lru"},
            },
        )
        assert put_resp.status_code == 200

        # Quota endpoint works through API
        q_resp = client.post("/api/image-gen/quota", headers=headers, json={})
        assert q_resp.status_code == 200, q_resp.text
        assert q_resp.json()["ok"] is True
        assert q_resp.json()["balance"] == 500

        # 2. POST /api/image-gen/test works even when enabled=False (allow_when_disabled=True)
        t1 = client.post("/api/image-gen/test", headers=headers, json={"prompt": "image one (pinned)"})
        assert t1.status_code == 200, t1.text
        d1 = t1.json()
        assert d1["ok"] is True
        assert d1["backend"] == "gpt_image"
        asset1 = d1["images"][0]["asset_id"]
        etag1 = d1["images"][0]["etag"]
        assert asset1.startswith("gen_")
        assert etag1.startswith('W/"')

        # Mark asset1 as pinned=1 in DB to verify pinned immunity (sync sqlite3 WAL connection)
        with sqlite3.connect(str(app.state.container.settings.db_path)) as raw_conn:
            raw_conn.execute("UPDATE generated_images SET pinned = 1 WHERE id = ?", (asset1,))
            raw_conn.commit()

        # 3. GET /api/image-gen/assets/{asset_id}: 200 + Cache-Control + weak ETag -> 304 on If-None-Match
        a_resp = client.get(f"/api/image-gen/assets/{asset1}", headers=headers)
        assert a_resp.status_code == 200
        assert a_resp.headers.get("cache-control") == "private, no-cache"
        assert a_resp.headers.get("etag") == etag1
        assert a_resp.content == pngs[0]

        not_mod = client.get(
            f"/api/image-gen/assets/{asset1}",
            headers={**headers, "If-None-Match": etag1},
        )
        assert not_mod.status_code == 304
        assert not_mod.content == b""

        # 4. Path traversal & invalid asset IDs -> 400 or 404 (never leak files)
        for bad_id in (
            "../app.secret",
            "..%2fapp.secret",
            "gen_../app.secret",
            "not_gen_prefix_1234",
            "gen_short",
        ):
            bad_resp = client.get(f"/api/image-gen/assets/{bad_id}", headers=headers)
            assert bad_resp.status_code in (400, 404), f"Unexpected {bad_resp.status_code} for {bad_id}"

        # 5. LRU eviction: create asset2 (unpinned) then asset3 (unpinned) -> total > tight_limit
        #    asset1 is oldest BUT pinned=1 (immune!), so asset2 MUST be evicted while asset1 & asset3 survive!
        t2 = client.post("/api/image-gen/test", headers=headers, json={"prompt": "image two (unpinned old)"})
        assert t2.status_code == 200, t2.text
        asset2 = t2.json()["images"][0]["asset_id"]

        t3 = client.post("/api/image-gen/test", headers=headers, json={"prompt": "image three (unpinned newest)"})
        assert t3.status_code == 200, t3.text
        asset3 = t3.json()["images"][0]["asset_id"]

        # Verify asset2 evicted (DB + disk), asset1 (pinned) and asset3 (newest) still exist!
        assert client.get(f"/api/image-gen/assets/{asset2}", headers=headers).status_code == 404
        assert not (app.state.container.settings.generated_images_dir / f"{asset2}.png").exists()
        assert client.get(f"/api/image-gen/assets/{asset1}", headers=headers).status_code == 200
        assert client.get(f"/api/image-gen/assets/{asset3}", headers=headers).status_code == 200

        # History lists remaining items newest-first
        hist = client.get("/api/image-gen/history", headers=headers)
        assert hist.status_code == 200
        hist_ids = [item["asset_id"] for item in hist.json()["items"]]
        assert asset3 in hist_ids and asset1 in hist_ids and asset2 not in hist_ids

        # DELETE /api/image-gen/assets clears unpinned (asset3) while preserving pinned (asset1)
        clr = client.delete("/api/image-gen/assets", headers=headers)
        assert clr.status_code == 200
        assert clr.json()["deleted_count"] == 1
        assert clr.json()["kept_pinned"] == 1
        assert client.get(f"/api/image-gen/assets/{asset3}", headers=headers).status_code == 404
        assert client.get(f"/api/image-gen/assets/{asset1}", headers=headers).status_code == 200

        # DELETE single asset removes asset1 from DB and disk
        del1 = client.delete(f"/api/image-gen/assets/{asset1}", headers=headers)
        assert del1.status_code == 200 and del1.json()["deleted"] is True
        assert client.get(f"/api/image-gen/assets/{asset1}", headers=headers).status_code == 404
        assert not (app.state.container.settings.generated_images_dir / f"{asset1}.png").exists()


@pytest.mark.asyncio
async def test_service_disabled_guard_direct_generation_and_pinned_lru(tmp_path: Path) -> None:
    """[STUB] Direct async ImageGenService verification: disabled guard, multi-backend generation, traversal, and pinned LRU."""
    png_a = _make_png(16, 16, (210, 90, 70))
    png_b = _make_png(16, 16, (80, 140, 110))
    png_c = _make_png(16, 16, (60, 100, 180))
    queue = [png_a, png_b, png_c]

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/ai/generate-image":
            raw = queue.pop(0)
            return httpx.Response(200, content=_make_zip([("out.png", raw)]))
        return httpx.Response(404)

    cfg = Settings(data_dir=tmp_path / "svc_data", admin_password=TEST_PASSWORD)
    cfg.ensure_data_dirs()
    db = Database(cfg.db_path)
    await db.connect()
    await run_migrations(db)
    secrets = SecretManager(cfg.secret_path)

    try:
        svc = ImageGenService(
            db=db,
            settings=cfg,
            secrets=secrets,
            transport=httpx.MockTransport(handler),
            cache_max_bytes_override=int(len(png_a) * 2.2),
        )
        await svc.update_config(
            {
                "enabled": False,
                "active_backend": "nai_native",
                "nai_native": {"api_key": "nai-svc-secret-9999", "proxy_url": ""},
            }
        )

        # Disabled guard rejects when allow_when_disabled=False
        with pytest.raises(AppError) as exc_disabled:
            await svc.generate_image("1girl, blocked", allow_when_disabled=False)
        assert exc_disabled.value.status_code == 400
        assert exc_disabled.value.code == "ERR_IMAGE_GEN_DISABLED"

        # Path traversal guard on resolve_asset raises 400
        with pytest.raises(AppError) as exc_trav:
            await svc.resolve_asset("../app.secret")
        assert exc_trav.value.status_code == 400

        # Generate 3 images: #1 pinned, #2 unpinned, #3 unpinned -> #2 evicted, #1 & #3 kept
        r1 = await svc.generate_image("1girl, pinned", allow_when_disabled=True, pinned=True)
        a1 = r1["images"][0]["asset_id"]
        r2 = await svc.generate_image("1girl, unpinned old", allow_when_disabled=True, pinned=False)
        a2 = r2["images"][0]["asset_id"]
        r3 = await svc.generate_image("1girl, unpinned new", allow_when_disabled=True, pinned=False)
        a3 = r3["images"][0]["asset_id"]

        with pytest.raises(AppError) as exc_evicted:
            await svc.resolve_asset(a2)
        assert exc_evicted.value.status_code == 404
        assert not (cfg.generated_images_dir / f"{a2}.png").exists()

        raw1, mime1, etag1 = await svc.load_asset(a1)
        assert raw1 == png_a and mime1 == "image/png" and etag1.startswith('W/"')
        raw3, _, _ = await svc.load_asset(a3)
        assert raw3 == png_c

        # clear_assets(include_pinned=False) preserves pinned a1, removes a3
        cleared = await svc.clear_assets(include_pinned=False)
        assert cleared["deleted_count"] == 1 and cleared["kept_pinned"] == 1
        assert (await svc.list_history())[0]["asset_id"] == a1

        # clear_assets(include_pinned=True) removes pinned a1 as well
        cleared_all = await svc.clear_assets(include_pinned=True)
        assert cleared_all["deleted_count"] == 1 and cleared_all["kept_pinned"] == 0
        assert await svc.list_history() == []
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 6. Custom artist slots: builder, normalization, REST round-trip, migration & generation
# ---------------------------------------------------------------------------


def test_artist_slots_pure_builder_and_normalization() -> None:
    """Verify default 6 slots align with DEFAULT_ARTIST_PRESETS and normalize_artist_slots enforces invariants."""
    defaults = build_default_artist_slots()
    assert len(defaults) == len(DEFAULT_ARTIST_PRESETS) == 6
    for idx, (slot, preset) in enumerate(zip(defaults, DEFAULT_ARTIST_PRESETS, strict=True), start=1):
        assert slot == {
            "id": str(idx),
            "name": preset["label"],
            "model": "",
            "artists": preset["tags"],
        }
    assert normalize_artist_slots(defaults) == defaults

    # Stable unique IDs are preserved; missing/duplicate/invalid-char IDs get non-colliding IDs
    raw_mixed = [
        {"id": "", "name": "  新建水彩  ", "model": "  nai-diffusion-5-full ", "artists": "  keep spacing\nline2  "},
        {"id": "1", "name": "保留一号", "model": None, "artists": None},
        {"id": "1", "name": "重复一号", "model": "", "artists": "artist:dup"},
        {"id": "slot_custom-ok", "name": "稳定槽位", "model": "", "artists": "artist:stable"},
        {"id": "bad id!", "name": "非法字符ID", "model": "", "artists": ""},
    ]
    norm = normalize_artist_slots(raw_mixed)
    assert [s["name"] for s in norm] == ["新建水彩", "保留一号", "重复一号", "稳定槽位", "非法字符ID"]
    # Existing valid unique IDs ("1" and "slot_custom-ok") MUST NOT drift
    assert norm[1]["id"] == "1"
    assert norm[3]["id"] == "slot_custom-ok"
    # Auto-assigned IDs must be unique and non-empty
    ids = [s["id"] for s in norm]
    assert len(ids) == len(set(ids))
    assert norm[0]["model"] == "nai-diffusion-5-full"
    # Artists string preserves raw user formatting without silent strip
    assert norm[0]["artists"] == "  keep spacing\nline2  "
    assert norm[1]["model"] == "" and norm[1]["artists"] == ""

    # Boundary sizes: 30 slots allowed, 31 rejected
    thirty = [{"id": str(i), "name": f"槽位{i}", "model": "", "artists": ""} for i in range(1, 31)]
    assert len(normalize_artist_slots(thirty)) == 30

    invalid_inputs: list[Any] = [
        "not-a-list",
        {},
        [],
        [{"id": str(i), "name": f"槽位{i}", "model": "", "artists": ""} for i in range(1, 32)],
        ["not-a-dict"],
        [{"id": "1", "name": "", "model": "", "artists": ""}],
        [{"id": "1", "name": "   ", "model": "", "artists": ""}],
        [{"id": "1", "name": "a" * 41, "model": "", "artists": ""}],
        [{"id": "1", "name": "正常名", "model": "m" * 81, "artists": ""}],
        [{"id": "1", "name": "正常名", "model": "", "artists": "x" * 2001}],
        [{"id": "1", "name": 123, "model": "", "artists": ""}],
        [{"id": "1", "name": "正常名", "model": 123, "artists": ""}],
        [{"id": "1", "name": "正常名", "model": "", "artists": ["a"]}],
        [{"id": True, "name": "正常名", "model": "", "artists": ""}],
    ]
    for bad in invalid_inputs:
        with pytest.raises(ValueError):
            normalize_artist_slots(bad)


def test_artist_slots_api_roundtrip_crud_no_drift_and_legacy_migration(tmp_path: Path) -> None:
    """Verify REST GET/PUT /api/image-gen/config round-trip, CRUD without active drift, 400 guards, and legacy DB migration."""
    app = _build_test_app(tmp_path)

    with TestClient(app) as client:
        headers = _login(client)

        # 1. Default config exposes 6 default artist slots + presets.default_artist_slots
        r0 = client.get("/api/image-gen/config", headers=headers)
        assert r0.status_code == 200, r0.text
        cfg0 = r0.json()
        assert cfg0["enable_artist_slots"] is True
        assert cfg0["active_artist_slot"] == "1"
        assert cfg0["artist_slots"] == build_default_artist_slots()
        assert cfg0["presets"]["default_artist_slots"] == build_default_artist_slots()

        # 2. Add 7th custom slot, edit slot 3, switch active to 3 -> verify PUT & subsequent GET persist verbatim
        updated_slots = [dict(s) for s in cfg0["artist_slots"]]
        updated_slots[2]["name"] = "2.5D精修"
        updated_slots[2]["model"] = "nai-diffusion-5-full"
        updated_slots[2]["artists"] = "artist:refined_25d, soft lighting"
        updated_slots.append(
            {
                "id": "slot_water",
                "name": "水彩绘本",
                "model": "",
                "artists": "watercolor, storybook aesthetic",
            }
        )
        r1 = client.put(
            "/api/image-gen/config",
            headers=headers,
            json={
                "enable_artist_slots": True,
                "artist_slots": updated_slots,
                "active_artist_slot": "3",
            },
        )
        assert r1.status_code == 200, r1.text
        cfg1 = r1.json()
        assert cfg1["active_artist_slot"] == "3"
        assert len(cfg1["artist_slots"]) == 7
        assert cfg1["artist_slots"][2]["name"] == "2.5D精修"
        assert cfg1["artist_slots"][2]["model"] == "nai-diffusion-5-full"
        assert cfg1["artist_slots"][6]["id"] == "slot_water"

        # Independent GET confirms FastAPI schema did NOT silently drop any slot fields
        r1_get = client.get("/api/image-gen/config", headers=headers)
        assert r1_get.status_code == 200
        assert r1_get.json()["artist_slots"] == cfg1["artist_slots"]
        assert r1_get.json()["active_artist_slot"] == "3"

        # 3. Delete non-active slot "2" -> active slot "3" MUST NOT drift!
        without_2 = [s for s in cfg1["artist_slots"] if s["id"] != "2"]
        r2 = client.put(
            "/api/image-gen/config",
            headers=headers,
            json={"artist_slots": without_2},
        )
        assert r2.status_code == 200, r2.text
        cfg2 = r2.json()
        assert [s["id"] for s in cfg2["artist_slots"]] == ["1", "3", "4", "5", "6", "slot_water"]
        assert cfg2["active_artist_slot"] == "3"

        # 4. Delete currently active slot "3" without specifying active_artist_slot -> safely converges to first slot ("1")
        without_3 = [s for s in cfg2["artist_slots"] if s["id"] != "3"]
        r3 = client.put(
            "/api/image-gen/config",
            headers=headers,
            json={"artist_slots": without_3},
        )
        assert r3.status_code == 200, r3.text
        assert r3.json()["active_artist_slot"] == "1"

        # 5. Validation errors return HTTP 400 ERR_IMAGE_GEN_INVALID_CONFIG
        invalid_patches: list[dict[str, Any]] = [
            {"artist_slots": []},
            {"artist_slots": "not-a-list"},
            {"artist_slots": [{"id": "1", "name": "   ", "model": "", "artists": ""}]},
            {"artist_slots": [{"id": str(i), "name": f"s{i}", "model": "", "artists": ""} for i in range(31)]},
            {"active_artist_slot": "does_not_exist"},
            {"active_artist_slot": 123},
            {"enable_artist_slots": "yes"},
        ]
        for bad in invalid_patches:
            resp = client.put("/api/image-gen/config", headers=headers, json=bad)
            assert resp.status_code == 400, f"Expected 400 for {bad}, got {resp.status_code}: {resp.text}"
            assert resp.json()["error"]["code"] == "ERR_IMAGE_GEN_INVALID_CONFIG"

        # 5b. Resetting to default_artist_slots while sending stale active_artist_slot converges cleanly to slot "1"
        r_reset = client.put(
            "/api/image-gen/config",
            headers=headers,
            json={
                "artist_slots": cfg0["presets"]["default_artist_slots"],
                "active_artist_slot": "slot_water",
            },
        )
        assert r_reset.status_code == 200, r_reset.text
        assert r_reset.json()["artist_slots"] == build_default_artist_slots()
        assert r_reset.json()["active_artist_slot"] == "1"

        # 6. Toggle enable_artist_slots=False persists cleanly via REST API
        r_off = client.put(
            "/api/image-gen/config",
            headers=headers,
            json={"enable_artist_slots": False, "artist_preset": "custom", "custom_artist": "artist:old"},
        )
        assert r_off.status_code == 200
        assert r_off.json()["enable_artist_slots"] is False
        assert client.get("/api/image-gen/config", headers=headers).json()["enable_artist_slots"] is False

        # 7. Legacy DB smooth migration (no artist_slots / enable_artist_slots / active_artist_slot in DB)
        db_path = app.state.container.settings.db_path
        with sqlite3.connect(str(db_path)) as raw_conn:
            # (a) Legacy custom preset with non-empty custom_artist -> appends custom slot & activates it
            legacy_custom_cfg = {
                "enabled": True,
                "active_backend": "sta1n",
                "artist_preset": "custom",
                "custom_artist": "artist:legacy_master, glowing sky",
            }
            cur = raw_conn.execute(
                "UPDATE system_config SET value_json = ? WHERE key = ?",
                (json.dumps(legacy_custom_cfg, ensure_ascii=False), IMAGE_GEN_CONFIG_KEY),
            )
            assert cur.rowcount == 1
            raw_conn.commit()

        mig_a = client.get("/api/image-gen/config", headers=headers).json()
        assert mig_a["enable_artist_slots"] is True
        assert len(mig_a["artist_slots"]) == 7
        assert mig_a["artist_slots"][-1] == {
            "id": "custom",
            "name": "自定义画风",
            "model": "",
            "artists": "artist:legacy_master, glowing sky",
        }
        assert mig_a["active_artist_slot"] == "custom"

        # (b) Legacy built-in preset ("galgame") -> maps active_artist_slot to slot "6"
        with sqlite3.connect(str(db_path)) as raw_conn:
            legacy_builtin_cfg = {
                "enabled": True,
                "active_backend": "nai_native",
                "artist_preset": "galgame",
                "custom_artist": "",
            }
            cur = raw_conn.execute(
                "UPDATE system_config SET value_json = ? WHERE key = ?",
                (json.dumps(legacy_builtin_cfg, ensure_ascii=False), IMAGE_GEN_CONFIG_KEY),
            )
            assert cur.rowcount == 1
            raw_conn.commit()

        mig_b = client.get("/api/image-gen/config", headers=headers).json()
        assert len(mig_b["artist_slots"]) == 6
        assert mig_b["active_artist_slot"] == "6"
        assert mig_b["artist_slots"][5]["name"] == "GalGame"

        # (c) Stored invalid active_artist_slot -> safely falls back to first slot
        with sqlite3.connect(str(db_path)) as raw_conn:
            dangling_active_cfg = {
                "enable_artist_slots": True,
                "artist_slots": [
                    {"id": "slot_x", "name": "仅存槽位", "model": "", "artists": "artist:only"}
                ],
                "active_artist_slot": "deleted_slot_id",
            }
            cur = raw_conn.execute(
                "UPDATE system_config SET value_json = ? WHERE key = ?",
                (json.dumps(dangling_active_cfg, ensure_ascii=False), IMAGE_GEN_CONFIG_KEY),
            )
            assert cur.rowcount == 1
            raw_conn.commit()

        mig_c = client.get("/api/image-gen/config", headers=headers).json()
        assert mig_c["active_artist_slot"] == "slot_x"


@pytest.mark.asyncio
async def test_artist_slots_generation_priority_sta1n_guard_fallback_and_gpt_isolation(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """[STUB] Verify slot artists injection, model priority (override > slot > channel),
    sta1n invalid slot model 400 + warning, legacy fallback when disabled, and gpt_image isolation."""
    png = _make_png(16, 16, (180, 120, 95))
    b64_png = base64.b64encode(png).decode("ascii")
    zip_png = _make_zip([("out.png", png)])

    sta1n_payloads: list[dict[str, Any]] = []
    nai_payloads: list[dict[str, Any]] = []
    gpt_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/api/web/jobs":
            sta1n_payloads.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(202, json={"id": "job_slot", "status": "queued"})
        if request.method == "GET" and request.url.path == "/api/jobs/job_slot":
            return httpx.Response(200, json={"id": "job_slot", "status": "done", "imageUrl": "/files/slot.png"})
        if request.method == "GET" and request.url.path == "/files/slot.png":
            return httpx.Response(200, content=png, headers={"Content-Type": "image/png"})
        if request.method == "POST" and request.url.path == "/ai/generate-image":
            nai_payloads.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(200, content=zip_png, headers={"Content-Type": "application/zip"})
        if request.method == "POST" and request.url.path == "/v1/images/generations":
            gpt_payloads.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(200, json={"data": [{"b64_json": b64_png}]})
        return httpx.Response(404)

    cfg = Settings(data_dir=tmp_path / "slot_gen_data", admin_password=TEST_PASSWORD)
    cfg.ensure_data_dirs()
    db = Database(cfg.db_path)
    await db.connect()
    await run_migrations(db)
    secrets = SecretManager(cfg.secret_path)

    slots = [
        {"id": "slot_default", "name": "继承默认模型", "model": "", "artists": "artist:slot_default_tags"},
        {"id": "slot_v5", "name": "V5专属画风", "model": "nai-diffusion-5-full", "artists": "artist:slot_v5_tags"},
        {
            "id": "slot_curated",
            "name": "精简版专属",
            "model": "nai-diffusion-4-5-curated",
            "artists": "artist:slot_curated_tags",
        },
    ]

    try:
        svc = ImageGenService(
            db=db,
            settings=cfg,
            secrets=secrets,
            transport=httpx.MockTransport(handler),
        )
        await svc.update_config(
            {
                "enabled": True,
                "active_backend": "sta1n",
                "sta1n": {
                    "base_url": "https://nai-relay.example.com",
                    "token": "sta1n-slot-tok",
                    "model": "nai-diffusion-4-5-full",
                },
                "nai_native": {"api_key": "nai-slot-key", "model": "nai-diffusion-4-5-full", "proxy_url": ""},
                "gpt_image": {"api_key": "sk-gpt-slot-key", "model": "gpt-image-1", "proxy_url": ""},
                "enable_artist_slots": True,
                "artist_slots": slots,
                "active_artist_slot": "slot_default",
                "artist_preset": "custom",
                "custom_artist": "artist:legacy_fallback_tags",
            }
        )

        # (1) Slot with empty model inherits channel default model and injects slot artists
        await svc.generate_image("1girl, morning light", overrides={"poll_interval": 0.0})
        assert sta1n_payloads[-1]["artist"] == "artist:slot_default_tags"
        assert sta1n_payloads[-1]["model"] == "nai-diffusion-4-5-full"

        # (2) Slot with explicit model overrides channel default model (slot.model > channel.model)
        await svc.update_config({"active_artist_slot": "slot_v5"})
        await svc.generate_image("1girl, starlight", overrides={"poll_interval": 0.0})
        assert sta1n_payloads[-1]["artist"] == "artist:slot_v5_tags"
        assert sta1n_payloads[-1]["model"] == "nai-diffusion-5-full"

        # (3) Single-call overrides["model"] takes highest priority (override > slot.model > channel.model)
        await svc.generate_image(
            "1girl, override model",
            overrides={"model": "nai-diffusion-4-5-full", "poll_interval": 0.0},
        )
        assert sta1n_payloads[-1]["artist"] == "artist:slot_v5_tags"
        assert sta1n_payloads[-1]["model"] == "nai-diffusion-4-5-full"

        # (4) Explicit overrides["artist_tags"] overrides active slot's artists
        await svc.generate_image(
            "1girl, custom tags override",
            overrides={"artist_tags": "artist:one_shot_override", "poll_interval": 0.0},
        )
        assert sta1n_payloads[-1]["artist"] == "artist:one_shot_override"
        assert sta1n_payloads[-1]["model"] == "nai-diffusion-5-full"

        # (5) sta1n rejects unsupported slot model (curated) with warning + 400 ERR_IMAGE_GEN_INVALID_MODEL
        await svc.update_config({"active_artist_slot": "slot_curated"})
        sta1n_count_before = len(sta1n_payloads)
        with caplog.at_level(logging.WARNING, logger="app.image_gen.service"):
            with pytest.raises(AppError) as exc_bad_model:
                await svc.generate_image("1girl, blocked curated", overrides={"poll_interval": 0.0})
        assert exc_bad_model.value.status_code == 400
        assert exc_bad_model.value.code == "ERR_IMAGE_GEN_INVALID_MODEL"
        assert "sta1n" in exc_bad_model.value.message
        assert "留空" in exc_bad_model.value.message
        assert len(sta1n_payloads) == sta1n_count_before  # No upstream call sent
        assert any("nai-diffusion-4-5-curated" in rec.getMessage() for rec in caplog.records)

        # (6) Same curated slot works seamlessly on nai_native
        await svc.generate_image("1girl, twilight garden", backend="nai_native")
        assert nai_payloads[-1]["model"] == "nai-diffusion-4-5-curated"
        assert nai_payloads[-1]["input"].startswith("artist:slot_curated_tags, ")

        # (7) gpt_image never prepends NAI artist tags or applies NAI slot model
        await svc.generate_image("sunlit coastal bakery", backend="gpt_image")
        assert gpt_payloads[-1]["model"] == "gpt-image-1"
        assert gpt_payloads[-1]["prompt"] == "sunlit coastal bakery"
        assert "slot_curated_tags" not in gpt_payloads[-1]["prompt"]

        # (8) Disabling enable_artist_slots falls back to legacy artist_preset + custom_artist & channel model
        await svc.update_config({"enable_artist_slots": False})
        await svc.generate_image("1girl, legacy mode", overrides={"poll_interval": 0.0})
        assert sta1n_payloads[-1]["artist"] == "artist:legacy_fallback_tags"
        assert sta1n_payloads[-1]["model"] == "nai-diffusion-4-5-full"
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_empty_relay_base_url_error_contract_and_sanitized_presets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify empty sta1n/relay base_url fails explicitly with Chinese guidance, env fallback works,
    quick base URLs contain only official NAI, and neutralized artist preset labels preserve all 6 IDs."""
    # 1. Dynamic env resolution for sta1n default base_url
    monkeypatch.delenv("RP_TOWN_STA1N_BASE_URL", raising=False)
    assert resolve_default_sta1n_base_url() == ""

    monkeypatch.setenv("RP_TOWN_STA1N_BASE_URL", "  https://nai-relay.example.com/  ")
    assert resolve_default_sta1n_base_url() == "https://nai-relay.example.com"
    monkeypatch.delenv("RP_TOWN_STA1N_BASE_URL", raising=False)

    # 2. Quick base URLs expose only official NAI; artist presets keep all 6 stable IDs with neutral labels
    assert [item["url"] for item in NAI_QUICK_BASE_URLS] == ["https://image.novelai.net"]
    presets_by_id = {p["id"]: p["label"] for p in DEFAULT_ARTIST_PRESETS}
    assert len(presets_by_id) == 6
    assert presets_by_id["aesthetic_25d_loli"] == "2.5D 唯美厚涂"
    assert presets_by_id["anime_doujin"] == "日系厚涂精绘"

    # 3. Direct provider & endpoint normalizer reject empty base_url with clear guidance
    with pytest.raises(ImageGenError) as exc_sta1n:
        Sta1nProvider(base_url="", token="sta1n-tok-empty-url")
    assert exc_sta1n.value.code == "ERR_IMAGE_NOT_CONFIGURED"
    assert "请先在生图设置中填写中转接口地址 (Base URL)" in exc_sta1n.value.message

    with pytest.raises(ImageGenError) as exc_nai_ep:
        normalize_nai_endpoint("")
    assert exc_nai_ep.value.code == "ERR_IMAGE_NOT_CONFIGURED"
    assert "请先在生图设置中填写中转接口地址 (Base URL)" in exc_nai_ep.value.message

    # 4. ImageGenService allows saving empty sta1n.base_url, marks configured_backends["sta1n"]=False,
    #    and raises HTTP 400 ERR_IMAGE_GEN_NOT_CONFIGURED with clear guidance on generate / quota calls
    cfg = Settings(data_dir=tmp_path / "empty_url_data", admin_password=TEST_PASSWORD)
    cfg.ensure_data_dirs()
    db = Database(cfg.db_path)
    await db.connect()
    await run_migrations(db)
    secrets = SecretManager(cfg.secret_path)

    try:
        svc = ImageGenService(db=db, settings=cfg, secrets=secrets)
        pub_no_url = await svc.update_config(
            {
                "enabled": True,
                "active_backend": "sta1n",
                "sta1n": {"base_url": "", "token": "sta1n-tok-no-url"},
            }
        )
        assert pub_no_url["sta1n"]["base_url"] == ""
        assert pub_no_url["sta1n"]["has_token"] is True
        assert pub_no_url["configured_backends"]["sta1n"] is False

        with pytest.raises(AppError) as exc_gen:
            await svc.generate_image("1girl, seaside")
        assert exc_gen.value.status_code == 400
        assert exc_gen.value.code == "ERR_IMAGE_GEN_NOT_CONFIGURED"
        assert "请先在生图设置中填写中转接口地址 (Base URL)" in exc_gen.value.message

        with pytest.raises(AppError) as exc_quota:
            await svc.fetch_sta1n_quota()
        assert exc_quota.value.status_code == 400
        assert exc_quota.value.code == "ERR_IMAGE_GEN_NOT_CONFIGURED"
        assert "请先在生图设置中填写中转接口地址 (Base URL)" in exc_quota.value.message

        # Filling explicit example base_url marks sta1n configured
        pub_with_url = await svc.update_config(
            {"sta1n": {"base_url": "https://nai-relay.example.com"}}
        )
        assert pub_with_url["sta1n"]["base_url"] == "https://nai-relay.example.com"
        assert pub_with_url["configured_backends"]["sta1n"] is True
    finally:
        await db.close()
