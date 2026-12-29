"""Unit & integration tests for Starbridge MOSS Image service wiring and REST API endpoints.

Covers:
- Default/public config schema, AES-256-GCM encryption, redaction, and 4-channel isolation
- Clearing nullable numeric MOSS fields via None and empty string
- Request timeout bounds (15..900s) and sampling budget validation on save & test
- Free LoRA catalog proxy endpoint ``POST /api/image-gen/moss/loras`` (saved vs temp key/group)
- ``POST /api/image-gen/test`` and ``ImageGenService.generate_image`` for MOSS T2I & multipart edits
- Strict isolation from NAI shared negative_prompt and artist tags

All external HTTP calls use ``httpx.MockTransport`` and are explicitly labeled ``[STUB]``.
"""

from __future__ import annotations

import base64
import json
import sqlite3
import struct
import zlib
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator
from urllib.parse import parse_qs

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
from app.image_gen.service import (
    IMAGE_GEN_CONFIG_KEY,
    ImageGenConfigError,
    ImageGenService,
    _normalize_stored_config,
)
from app.image_gen.types import (
    DEFAULT_MOSS_BASE_URL,
    DEFAULT_NEGATIVE_PROMPT,
    MOSS_MAX_NEGATIVE_CHARS,
    MOSS_MODELS,
    MOSS_NEGATIVE_PRESETS,
    MOSS_QUALITIES,
    MOSS_QUALITY_PRESETS,
    MOSS_QUICK_BASE_URLS,
    MOSS_SAMPLERS,
    MOSS_SCHEDULERS,
    MOSS_SIZE_PRESETS,
    ImageGenRequest,
    ReferenceImageSpec,
)
from app.runtime import AppContainer

TEST_PASSWORD = "MossServiceTestPassword!2026"


def _make_png(width: int = 64, height: int = 64, rgb: tuple[int, int, int] = (140, 175, 210)) -> bytes:
    """Build a valid minimal RGB PNG with controllable dimensions."""

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    row = bytes([0]) + bytes(rgb) * width
    idat = zlib.compress(row * height, level=0)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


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
        json={"password": TEST_PASSWORD, "device_name": "pytest-moss-api", "issue_token": True},
    )
    assert resp.status_code == 200, resp.text
    token = resp.json()["token"]
    assert isinstance(token, str) and token
    return {"Authorization": f"Bearer {token}"}


def _read_stored_image_gen_config(db_path: Path) -> dict[str, Any]:
    with sqlite3.connect(db_path) as conn:
        row = conn.execute(
            "SELECT value_json FROM system_config WHERE key = ?",
            (IMAGE_GEN_CONFIG_KEY,),
        ).fetchone()
    assert row is not None
    return json.loads(row[0])


# ---------------------------------------------------------------------------
# 1. Config persistence, encryption, redaction, 4-channel isolation & clearing
# ---------------------------------------------------------------------------


def test_moss_config_defaults_presets_encryption_isolation_and_nullable_clearing(
    tmp_path: Path,
) -> None:
    app = _build_test_app(tmp_path)
    db_path = tmp_path / "data" / "rp_town.db"

    with TestClient(app) as client:
        headers = _login(client)

        # 1) Default GET /api/image-gen/config exposes moss_image schema & presets cleanly
        initial = client.get("/api/image-gen/config", headers=headers)
        assert initial.status_code == 200, initial.text
        data = initial.json()

        assert "moss_image" in data["presets"]["backends"]
        assert data["presets"]["moss_models"] == list(MOSS_MODELS)
        assert data["presets"]["moss_sizes"] == list(MOSS_SIZE_PRESETS)
        assert data["presets"]["moss_qualities"] == list(MOSS_QUALITIES)
        assert data["presets"]["moss_samplers"] == list(MOSS_SAMPLERS)
        assert data["presets"]["moss_schedulers"] == list(MOSS_SCHEDULERS)
        assert data["presets"]["moss_quality_presets"] == list(MOSS_QUALITY_PRESETS)
        assert data["presets"]["moss_negative_presets"] == list(MOSS_NEGATIVE_PRESETS)
        assert len(data["presets"]["moss_relay_urls"]) == len(MOSS_QUICK_BASE_URLS)
        for item in data["presets"]["moss_relay_urls"]:
            assert {"id", "label", "base_url", "url"} <= set(item.keys())
            assert item["base_url"] == item["url"]

        moss = data["moss_image"]
        assert moss["base_url"] == DEFAULT_MOSS_BASE_URL
        assert moss["has_api_key"] is False
        assert moss["api_key_hint"] is None
        assert "api_key_enc" not in moss
        assert moss["model"] == "moss-image"
        assert moss["group"] == ""
        assert moss["size"] == "768x1024"
        assert moss["quality"] == "medium"
        assert moss["quality_preset"] == "none"
        assert moss["negative_preset"] == "none"
        assert moss["negative_prompt"] == ""
        assert moss["seed"] == -1
        assert moss["steps"] is None
        assert moss["cfg"] is None
        assert moss["shift"] is None
        assert moss["sampler"] == ""
        assert moss["scheduler"] == ""
        assert moss["detail_amount"] is None
        assert moss["post"] == {}
        assert moss["edit_strength"] is None
        assert moss["auto_high_on_edit"] is True
        assert moss["enable_char_reference"] is True
        assert moss["enable_user_char_reference"] is False
        assert moss["loras"] == []
        assert moss["lora_catalog_version"] == ""
        assert moss["proxy_url"] == ""
        assert data["configured_backends"]["moss_image"] is False

        # 2) Save credentials on all 4 channels simultaneously
        sta1n_tok = "fixture-sta1n-token-1111"
        nai_key = "fixture-nai-token-2222"
        gpt_key = "fixture-gpt-token-3333"
        moss_key = "fixture-moss-token-4444"

        save_resp = client.put(
            "/api/image-gen/config",
            headers=headers,
            json={
                "enabled": True,
                "active_backend": "moss_image",
                "request_timeout": 600,
                "sta1n": {
                    "base_url": "https://sta1n.example.com",
                    "token": sta1n_tok,
                    "size_tier": "横图",
                },
                "nai_native": {
                    "base_url": "https://image.novelai.net",
                    "api_key": nai_key,
                },
                "gpt_image": {
                    "base_url": "https://api.openai.com",
                    "api_key": gpt_key,
                    "size": "1024x1536",
                },
                "moss_image": {
                    "base_url": "https://aiapi.starbridge.zone",
                    "api_key": moss_key,
                    "model": "moss-image",
                    "group": "MOSS",
                    "size": "1024x1536",
                    "quality": "high",
                    "quality_preset": "default",
                    "negative_preset": "clean",
                    "negative_prompt": "  keep leading/trailing?  ",
                    "seed": 424242,
                    "steps": 20,
                    "cfg": 2.0,
                    "shift": 4.5,
                    "sampler": "res_multistep",
                    "scheduler": "beta57",
                    "detail_amount": 0.12,
                    "post": {"bloom": 0.25, "grain": 0.0, "lut": 0.1},
                    "edit_strength": 0.85,
                    "auto_high_on_edit": False,
                    "enable_char_reference": True,
                    "enable_user_char_reference": True,
                    "loras": [
                        {
                            "slot": 1,
                            "strength": 0.6,
                            "name": "2.5D Style",
                            "kind": "standard",
                            "scope": "public",
                        },
                        {
                            "slot": 85,
                            "strength": 0.8,
                            "name": "Anime Consistency",
                            "kind": "edit",
                            "scope": "hidden",
                            "edit_format": "ai-toolkit",
                            "max_references": 1,
                        },
                    ],
                    "lora_catalog_version": "cat-ver-20260401",
                    "proxy_url": "socks5h://127.0.0.1:1080",
                },
            },
        )
        assert save_resp.status_code == 200, save_resp.text
        saved = save_resp.json()

        # Verify no plaintext secrets or *_enc keys in HTTP response
        resp_keys, resp_strings = _collect_keys_and_strings(saved)
        for forbidden_key in ("api_key_enc", "token_enc", "backup_api_key_enc"):
            assert forbidden_key not in resp_keys
        for secret_val in (sta1n_tok, nai_key, gpt_key, moss_key):
            assert all(secret_val not in s for s in resp_strings)

        assert saved["active_backend"] == "moss_image"
        assert saved["request_timeout"] == 600
        assert saved["configured_backends"] == {
            "sta1n": True,
            "nai_native": True,
            "gpt_image": True,
            "moss_image": True,
        }
        assert saved["moss_image"]["has_api_key"] is True
        assert saved["moss_image"]["api_key_hint"] and saved["moss_image"]["api_key_hint"].endswith("4444")
        assert saved["moss_image"]["group"] == "MOSS"
        assert saved["moss_image"]["size"] == "1024x1536"
        assert saved["moss_image"]["quality"] == "high"
        assert saved["moss_image"]["negative_prompt"] == "  keep leading/trailing?  "
        assert saved["moss_image"]["steps"] == 20
        assert saved["moss_image"]["cfg"] == 2.0
        assert saved["moss_image"]["shift"] == 4.5
        assert saved["moss_image"]["sampler"] == "res_multistep"
        assert saved["moss_image"]["scheduler"] == "beta57"
        assert saved["moss_image"]["detail_amount"] == 0.12
        assert saved["moss_image"]["post"] == {"bloom": 0.25, "lut": 0.1}
        assert saved["moss_image"]["edit_strength"] == 0.85
        assert saved["moss_image"]["auto_high_on_edit"] is False
        assert saved["moss_image"]["enable_user_char_reference"] is True
        assert len(saved["moss_image"]["loras"]) == 2
        assert saved["moss_image"]["lora_catalog_version"] == "cat-ver-20260401"
        assert saved["moss_image"]["proxy_url"] == "socks5h://127.0.0.1:1080"

        # Verify raw DB ciphertext & no plaintext leakage
        raw_db = _read_stored_image_gen_config(db_path)
        moss_db = raw_db["moss_image"]
        assert moss_db["api_key_enc"].startswith(ENC_PREFIX)
        assert moss_key not in json.dumps(raw_db)
        assert "api_key" not in moss_db
        assert "clear_api_key" not in moss_db

        # 3) Switching active_backend & editing other channels never clobbers moss_image
        switch_resp = client.put(
            "/api/image-gen/config",
            headers=headers,
            json={
                "active_backend": "gpt_image",
                "gpt_image": {"quality": "high"},
                "sta1n": {"size_tier": "2K竖图"},
            },
        )
        assert switch_resp.status_code == 200, switch_resp.text
        switched = switch_resp.json()
        assert switched["active_backend"] == "gpt_image"
        assert switched["moss_image"]["has_api_key"] is True
        assert switched["moss_image"]["group"] == "MOSS"
        assert switched["moss_image"]["steps"] == 20
        assert len(switched["moss_image"]["loras"]) == 2
        assert switched["configured_backends"] == {
            "sta1n": True,
            "nai_native": True,
            "gpt_image": True,
            "moss_image": True,
        }

        # 4) Explicitly clearing nullable numeric fields via None truly clears them
        clear_null_resp = client.put(
            "/api/image-gen/config",
            headers=headers,
            json={
                "active_backend": "moss_image",
                "moss_image": {
                    "steps": None,
                    "cfg": None,
                    "shift": None,
                    "detail_amount": None,
                    "edit_strength": None,
                    "sampler": None,
                    "scheduler": None,
                    "post": None,
                },
            },
        )
        assert clear_null_resp.status_code == 200, clear_null_resp.text
        cleared_null = clear_null_resp.json()["moss_image"]
        assert cleared_null["steps"] is None
        assert cleared_null["cfg"] is None
        assert cleared_null["shift"] is None
        assert cleared_null["detail_amount"] is None
        assert cleared_null["edit_strength"] is None
        assert cleared_null["sampler"] == ""
        assert cleared_null["scheduler"] == ""
        assert cleared_null["post"] == {}
        # Secret & other channels still preserved
        assert cleared_null["has_api_key"] is True
        assert clear_null_resp.json()["sta1n"]["has_token"] is True
        assert clear_null_resp.json()["nai_native"]["has_api_key"] is True
        assert clear_null_resp.json()["gpt_image"]["has_api_key"] is True

        # 5) Set again then clear via empty string ""
        set_again = client.put(
            "/api/image-gen/config",
            headers=headers,
            json={"moss_image": {"steps": 18, "cfg": 1.5, "shift": 6.0, "detail_amount": -0.2, "edit_strength": 1.2}},
        )
        assert set_again.status_code == 200
        assert set_again.json()["moss_image"]["steps"] == 18

        clear_empty_resp = client.put(
            "/api/image-gen/config",
            headers=headers,
            json={
                "moss_image": {
                    "steps": "",
                    "cfg": "",
                    "shift": "",
                    "detail_amount": "",
                    "edit_strength": "",
                }
            },
        )
        assert clear_empty_resp.status_code == 200, clear_empty_resp.text
        cleared_empty = clear_empty_resp.json()["moss_image"]
        assert cleared_empty["steps"] is None
        assert cleared_empty["cfg"] is None
        assert cleared_empty["shift"] is None
        assert cleared_empty["detail_amount"] is None
        assert cleared_empty["edit_strength"] is None

        # 6) Top-level clear_api_key clears ONLY active moss_image key, keeping NAI & GPT keys
        clear_key_resp = client.put(
            "/api/image-gen/config",
            headers=headers,
            json={"clear_api_key": True},
        )
        assert clear_key_resp.status_code == 200, clear_key_resp.text
        after_clear = clear_key_resp.json()
        assert after_clear["moss_image"]["has_api_key"] is False
        assert after_clear["moss_image"]["api_key_hint"] is None
        assert after_clear["configured_backends"]["moss_image"] is False
        assert after_clear["nai_native"]["has_api_key"] is True
        assert after_clear["gpt_image"]["has_api_key"] is True
        assert after_clear["sta1n"]["has_token"] is True


def test_normalize_stored_config_recovers_corrupted_moss_fields() -> None:
    corrupted = {
        "active_backend": "moss_image",
        "request_timeout": 900,
        "moss_image": {
            "base_url": "",
            "model": "",
            "group": "bad\r\ngroup",
            "size": "800x805",
            "quality": "ultra",
            "quality_preset": "unknown",
            "negative_preset": "unknown",
            "negative_prompt": 12345,
            "seed": True,
            "steps": 999,
            "cfg": "not-a-float",
            "shift": -5.0,
            "sampler": "nonexistent_sampler",
            "scheduler": "nonexistent_scheduler",
            "detail_amount": 9.9,
            "post": {"forbidden_key": 0.5},
            "edit_strength": 0.0,
            "loras": "corrupted",
            "lora_catalog_version": "bad\nver",
            "proxy_url": "ftp://invalid-scheme",
        },
    }
    norm = _normalize_stored_config(corrupted)
    assert norm["active_backend"] == "moss_image"
    assert norm["request_timeout"] == 900
    moss = norm["moss_image"]
    assert moss["base_url"] == DEFAULT_MOSS_BASE_URL
    assert moss["model"] == "moss-image"
    assert moss["group"] == ""
    assert moss["size"] == "768x1024"
    assert moss["quality"] == "medium"
    assert moss["quality_preset"] == "none"
    assert moss["negative_preset"] == "none"
    assert moss["negative_prompt"] == ""
    assert moss["seed"] == -1
    assert moss["steps"] is None
    assert moss["cfg"] is None
    assert moss["shift"] is None
    assert moss["sampler"] == ""
    assert moss["scheduler"] == ""
    assert moss["detail_amount"] is None
    assert moss["post"] == {}
    assert moss["edit_strength"] is None
    assert moss["loras"] == []
    assert moss["lora_catalog_version"] == ""
    assert moss["proxy_url"] == ""


# ---------------------------------------------------------------------------
# 2. Request timeout 900s & MOSS validation / sampling budget guards
# ---------------------------------------------------------------------------


def test_request_timeout_max_900_and_moss_validation_and_budget_guard(tmp_path: Path) -> None:
    app = _build_test_app(tmp_path)

    with TestClient(app) as client:
        headers = _login(client)

        # request_timeout=900 allowed, 901 rejected
        ok_900 = client.put("/api/image-gen/config", headers=headers, json={"request_timeout": 900})
        assert ok_900.status_code == 200, ok_900.text
        assert ok_900.json()["request_timeout"] == 900

        bad_901 = client.put("/api/image-gen/config", headers=headers, json={"request_timeout": 901})
        assert bad_901.status_code == 400
        assert bad_901.json()["error"]["code"] == "ERR_IMAGE_GEN_INVALID_CONFIG"

        # Budget exceeded: medium tier (limit W=12) with steps=25 -> W=25 > 12 -> 400
        over_budget_steps = client.put(
            "/api/image-gen/config",
            headers=headers,
            json={"moss_image": {"quality": "medium", "steps": 25}},
        )
        assert over_budget_steps.status_code == 400
        err_body = over_budget_steps.json()["error"]
        assert err_body["code"] == "ERR_IMAGE_GEN_INVALID_CONFIG"
        assert "算力超限" in err_body["message"]
        assert err_body["detail"]["over_budget"] is True
        assert err_body["detail"]["suggested_tier"] == "high"

        # Budget exceeded: medium tier with 2nd-order sampler heun (W = (2*8-1)*1 = 15 > 12) -> 400
        over_budget_sampler = client.put(
            "/api/image-gen/config",
            headers=headers,
            json={"moss_image": {"quality": "medium", "sampler": "heun"}},
        )
        assert over_budget_sampler.status_code == 400
        assert over_budget_sampler.json()["error"]["detail"]["over_budget"] is True

        # Budget exceeded: high tier (limit W=50) with steps=30, cfg=2.5 -> W=60 > 50 -> 400
        over_budget_high = client.put(
            "/api/image-gen/config",
            headers=headers,
            json={"moss_image": {"quality": "high", "steps": 30, "cfg": 2.5}},
        )
        assert over_budget_high.status_code == 400
        assert over_budget_high.json()["error"]["detail"]["suggested_tier"] == "max"

        # Invalid MOSS size (not 16-aligned)
        bad_size = client.put(
            "/api/image-gen/config",
            headers=headers,
            json={"moss_image": {"size": "770x1024"}},
        )
        assert bad_size.status_code == 400

        # Group with CRLF header injection
        bad_group = client.put(
            "/api/image-gen/config",
            headers=headers,
            json={"moss_image": {"group": "MOSS\r\nX-Injected: 1"}},
        )
        assert bad_group.status_code == 400

        # Negative prompt > 800 chars
        bad_neg = client.put(
            "/api/image-gen/config",
            headers=headers,
            json={"moss_image": {"negative_prompt": "a" * (MOSS_MAX_NEGATIVE_CHARS + 1)}},
        )
        assert bad_neg.status_code == 400

        # Two edit LoRAs rejected by strict_single_edit=True
        bad_two_edits = client.put(
            "/api/image-gen/config",
            headers=headers,
            json={
                "moss_image": {
                    "loras": [
                        {"slot": 85, "strength": 0.7, "kind": "edit"},
                        {"slot": 86, "strength": 0.7, "kind": "edit"},
                    ]
                }
            },
        )
        assert bad_two_edits.status_code == 400

        # Invalid post key
        bad_post = client.put(
            "/api/image-gen/config",
            headers=headers,
            json={"moss_image": {"post": {"unknown_fx": 0.5}}},
        )
        assert bad_post.status_code == 400

        # DB still clean at defaults after all rejected mutations
        after = client.get("/api/image-gen/config", headers=headers).json()["moss_image"]
        assert after["quality"] == "medium"
        assert after["steps"] is None
        assert after["group"] == ""


# ---------------------------------------------------------------------------
# 3. POST /api/image-gen/moss/loras free catalog proxy ([STUB] MockTransport)
# ---------------------------------------------------------------------------


def test_post_moss_loras_saved_key_temp_override_group_and_missing_key(tmp_path: Path) -> None:
    """[STUB] Verify POST /api/image-gen/moss/loras with missing key, temp key + MOSS group, and saved key."""
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(
            {
                "method": request.method,
                "url": str(request.url),
                "path": request.url.path,
                "query": parse_qs(request.url.query.decode("utf-8")),
                "auth": request.headers.get("authorization"),
                "group": request.headers.get("x-new-api-group"),
            }
        )
        if request.url.path == "/v1/loras":
            group_hdr = request.headers.get("x-new-api-group")
            items = [
                {
                    "slot": 1,
                    "name": "风格渲染 · 2.5D",
                    "available": True,
                    "default_strength": 0.6,
                    "scope": "public",
                    "kind": "standard",
                }
            ]
            if group_hdr == "MOSS":
                items.append(
                    {
                        "slot": 85,
                        "name": "二次元人物一致性",
                        "available": True,
                        "default_strength": 0.8,
                        "scope": "hidden",
                        "kind": "edit",
                        "edit_format": "ai-toolkit",
                        "min_references": 1,
                        "max_references": 1,
                    }
                )
            return httpx.Response(
                200,
                json={
                    "model": "moss-image",
                    "catalog_version": "ver-2026-test",
                    "max_mix": 32,
                    "data": items,
                },
            )
        return httpx.Response(404)

    app = _build_test_app(tmp_path, transport=httpx.MockTransport(handler))
    db_path = tmp_path / "data" / "rp_town.db"

    with TestClient(app) as client:
        # Unauthenticated rejected
        unauth = client.post("/api/image-gen/moss/loras", json={})
        assert unauth.status_code == 401

        headers = _login(client)

        # 1) Unconfigured key returns 400 ERR_IMAGE_GEN_NOT_CONFIGURED without calling upstream
        missing_resp = client.post("/api/image-gen/moss/loras", headers=headers, json={})
        assert missing_resp.status_code == 400
        assert missing_resp.json()["error"]["code"] == "ERR_IMAGE_GEN_NOT_CONFIGURED"
        assert len(captured) == 0

        # 2) Temporary unsaved api_key + group="MOSS" + /v1 base_url (must NOT persist key to DB)
        temp_key = "fixture-moss-temp-token-9999"
        temp_resp = client.post(
            "/api/image-gen/moss/loras",
            headers=headers,
            json={
                "base_url": "https://aiapi.starbridge.zone/v1",
                "api_key": temp_key,
                "model": "moss-image",
                "group": "MOSS",
                "proxy_url": "",
            },
        )
        assert temp_resp.status_code == 200, temp_resp.text
        body = temp_resp.json()
        assert body["ok"] is True
        assert body["model"] == "moss-image"
        assert body["group"] == "MOSS"
        assert body["catalog_version"] == "ver-2026-test"
        assert body["max_mix"] == 32
        assert body["total"] == 2
        assert body["public_count"] == 1
        assert body["hidden_count"] == 1
        assert body["edit_count"] == 1
        assert [item["slot"] for item in body["items"]] == [1, 85]

        assert len(captured) == 1
        assert captured[0]["method"] == "GET"
        assert captured[0]["path"] == "/v1/loras"
        assert captured[0]["query"] == {"model": ["moss-image"]}
        assert captured[0]["auth"] == f"Bearer {temp_key}"
        assert captured[0]["group"] == "MOSS"

        # Confirm temp key was NOT persisted
        cfg_after_temp = client.get("/api/image-gen/config", headers=headers).json()
        assert cfg_after_temp["moss_image"]["has_api_key"] is False
        assert cfg_after_temp["moss_image"]["group"] == ""

        # 3) Save encrypted key + default empty group, then fetch with empty body
        saved_key = "fixture-moss-saved-token-7777"
        put_resp = client.put(
            "/api/image-gen/config",
            headers=headers,
            json={
                "moss_image": {
                    "base_url": "https://api.starbridge.zone",
                    "api_key": saved_key,
                    "group": "",
                }
            },
        )
        assert put_resp.status_code == 200

        saved_resp = client.post("/api/image-gen/moss/loras", headers=headers)
        assert saved_resp.status_code == 200, saved_resp.text
        saved_body = saved_resp.json()
        assert saved_body["ok"] is True
        assert saved_body["total"] == 1
        assert saved_body["public_count"] == 1
        assert saved_body["hidden_count"] == 0
        assert saved_body["group"] == ""

        assert len(captured) == 2
        assert captured[1]["auth"] == f"Bearer {saved_key}"
        assert captured[1]["group"] is None

        # 2) Clear saved group="MOSS" for one-shot fetch via group="" -> omits X-New-API-Group
        put_group_resp = client.put(
            "/api/image-gen/config",
            headers=headers,
            json={"moss_image": {"group": "MOSS"}},
        )
        assert put_group_resp.status_code == 200
        clear_group_fetch = client.post(
            "/api/image-gen/moss/loras",
            headers=headers,
            json={"group": ""},
        )
        assert clear_group_fetch.status_code == 200, clear_group_fetch.text
        assert clear_group_fetch.json()["group"] == ""
        assert len(captured) == 3
        assert captured[2]["group"] is None

        # Verify temp_key never leaked into DB
        raw_db = _read_stored_image_gen_config(db_path)
        assert temp_key not in json.dumps(raw_db)
        assert saved_key not in json.dumps(raw_db)


def test_post_moss_loras_upstream_503_maps_error_without_leaking_key(tmp_path: Path) -> None:
    """[STUB] Upstream 503 lora_catalog_unavailable surfaces HTTP 503 and redacts credentials."""
    secret_key = "fixture-moss-503-token-8888"

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            503,
            json={
                "error": {
                    "code": "lora_catalog_unavailable",
                    "message": f"catalog down for {secret_key}",
                }
            },
        )

    app = _build_test_app(tmp_path, transport=httpx.MockTransport(handler))
    with TestClient(app) as client:
        headers = _login(client)
        resp = client.post(
            "/api/image-gen/moss/loras",
            headers=headers,
            json={"api_key": secret_key},
        )
        assert resp.status_code == 503
        err = resp.json()["error"]
        assert err["code"] == "ERR_MOSS_LORA_CATALOG_UNAVAILABLE"
        assert secret_key not in json.dumps(err)


def test_moss_test_endpoint_unconfigured_key_returns_400(tmp_path: Path) -> None:
    """[STUB] Calling POST /api/image-gen/test for moss_image without a key fails fast with 400."""
    called = False

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200, json={})

    app = _build_test_app(tmp_path, transport=httpx.MockTransport(handler))
    with TestClient(app) as client:
        headers = _login(client)
        resp = client.post(
            "/api/image-gen/test",
            headers=headers,
            json={"prompt": "a quiet lighthouse", "backend": "moss_image"},
        )
        assert resp.status_code == 400
        assert resp.json()["error"]["code"] == "ERR_IMAGE_GEN_NOT_CONFIGURED"
        assert called is False


# ---------------------------------------------------------------------------
# 4. POST /api/image-gen/test & generate_image for MOSS T2I and multipart edits
# ---------------------------------------------------------------------------


def test_moss_test_endpoint_t2i_isolates_nai_prompts_persists_asset_and_blocks_overbudget(
    tmp_path: Path,
) -> None:
    """[STUB] Verify POST /api/image-gen/test -> MOSS T2I disk/DB persistence and NAI isolation."""
    png = _make_png(64, 96)
    png_b64 = base64.b64encode(png).decode("ascii")
    upstream_calls: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        upstream_calls.append(
            {
                "path": request.url.path,
                "auth": request.headers.get("authorization"),
                "group": request.headers.get("x-new-api-group"),
                "catalog_version": request.headers.get("x-moss-catalog-version"),
                "payload": payload,
            }
        )
        return httpx.Response(
            200,
            json={
                "model": "moss-image",
                "size": payload["size"],
                "quality": payload["quality"],
                "seed": 987654321,
                "applied_loras": payload.get("loras", []),
                "data": [{"b64_json": png_b64}],
            },
        )

    app = _build_test_app(tmp_path, transport=httpx.MockTransport(handler))
    db_path = tmp_path / "data" / "rp_town.db"

    with TestClient(app) as client:
        headers = _login(client)

        # Configure NAI shared artist slot + NAI shared negative prompt AND moss_image
        put_resp = client.put(
            "/api/image-gen/config",
            headers=headers,
            json={
                "enabled": False,  # /test allows generation even when disabled
                "active_backend": "moss_image",
                "enable_artist_slots": True,
                "artist_slots": [
                    {
                        "id": "1",
                        "name": "NAI Marker Slot",
                        "model": "",
                        "artists": "NAI_ONLY_ARTIST_TAG_DO_NOT_LEAK",
                    }
                ],
                "active_artist_slot": "1",
                "negative_prompt": DEFAULT_NEGATIVE_PROMPT,
                "moss_image": {
                    "base_url": "https://api.starbridge.zone",
                    "api_key": "fixture-moss-t2i-token-1234",
                    "group": "MOSS",
                    "size": "768x1024",
                    "quality": "medium",
                    "quality_preset": "none",
                    "negative_preset": "none",
                    "negative_prompt": "",
                    "loras": [
                        {"slot": 1, "strength": 0.6, "name": "Style 2.5D", "kind": "standard"},
                        {"slot": 85, "strength": 0.8, "name": "Edit Consistency", "kind": "edit"},
                    ],
                    "lora_catalog_version": "cat-v1",
                },
            },
        )
        assert put_resp.status_code == 200, put_resp.text

        # 1) T2I via POST /api/image-gen/test: must NOT inject NAI artist tags or NAI DEFAULT_NEGATIVE_PROMPT
        test_resp = client.post(
            "/api/image-gen/test",
            headers=headers,
            json={
                "prompt": "a quiet coastal café overlooking the twilight sea",
                "backend": "moss_image",
            },
        )
        assert test_resp.status_code == 200, test_resp.text
        res = test_resp.json()
        assert res["ok"] is True
        assert res["backend"] == "moss_image"
        assert res["model"] == "moss-image"
        assert res["seed"] == 987654321
        assert res["negative_prompt"] == ""
        assert "NAI_ONLY_ARTIST_TAG_DO_NOT_LEAK" not in res["final_prompt"]
        assert len(res["images"]) == 1

        asset_id = res["asset_id"]
        assert asset_id.startswith("gen_")

        assert len(upstream_calls) == 1
        call = upstream_calls[0]
        assert call["path"] == "/v1/images/generations"
        assert call["auth"] == "Bearer fixture-moss-t2i-token-1234"
        assert call["group"] == "MOSS"
        assert call["catalog_version"] == "cat-v1"
        assert call["payload"]["prompt"] == "a quiet coastal café overlooking the twilight sea"
        assert "negative_prompt" not in call["payload"]
        # Edit LoRA #85 must be auto-filtered on T2I; wire format only carries slot & strength
        assert call["payload"]["loras"] == [{"slot": 1, "strength": 0.6}]

        # Verify asset on disk & DB generated_images record
        asset_resp = client.get(f"/api/image-gen/assets/{asset_id}", headers=headers)
        assert asset_resp.status_code == 200
        assert asset_resp.content == png
        assert asset_resp.headers["etag"].startswith('W/"')

        with sqlite3.connect(db_path) as conn:
            row = conn.execute(
                "SELECT backend_type, model_id, prompt, negative_prompt, params_json FROM generated_images WHERE id = ?",
                (asset_id,),
            ).fetchone()
        assert row is not None
        assert row[0] == "moss_image"
        assert row[1] == "moss-image"
        assert row[3] == ""
        params_snap = json.loads(row[4])
        assert params_snap["size"] == "768x1024"
        assert params_snap["quality"] == "medium"
        assert params_snap["group"] == "MOSS"
        assert params_snap["loras_count"] == 2
        assert params_snap["moss_applied_loras"] == [{"slot": 1, "strength": 0.6}]
        assert params_snap["edit_lora_filtered"] is True
        assert params_snap["char_reference_used"] is False

        # History query filters cleanly by backend_type=moss_image
        hist = client.get("/api/image-gen/history?backend_type=moss_image", headers=headers)
        assert hist.status_code == 200
        assert hist.json()["total"] == 1
        assert hist.json()["items"][0]["asset_id"] == asset_id

        # 2) Explicit negative_prompt & MOSS-range overrides (steps=60, sampler=res_multistep, seed>2^32)
        override_resp = client.post(
            "/api/image-gen/test",
            headers=headers,
            json={
                "prompt": "an empty wooden pier at dawn",
                "backend": "moss_image",
                "negative_prompt": "people, crowd, portrait",
                "moss_image": {
                    "quality": "max",
                    "steps": 60,
                    "sampler": "res_multistep",
                    "seed": 5_000_000_000,
                },
            },
        )
        assert override_resp.status_code == 200, override_resp.text
        assert len(upstream_calls) == 2
        call2 = upstream_calls[1]["payload"]
        assert call2["negative_prompt"] == "people, crowd, portrait"
        assert DEFAULT_NEGATIVE_PROMPT not in call2["negative_prompt"]
        assert call2["quality"] == "max"
        assert call2["seed"] == 5_000_000_000
        assert call2["moss"]["steps"] == 60
        assert call2["moss"]["sampler"] == "res_multistep"

        # 3) Over-budget test request fails pre-flight with HTTP 400 and does NOT hit upstream
        over_resp = client.post(
            "/api/image-gen/test",
            headers=headers,
            json={
                "prompt": "a lantern by the sea",
                "backend": "moss_image",
                "moss_image": {"quality": "medium", "steps": 30},
            },
        )
        assert over_resp.status_code == 400
        assert over_resp.json()["error"]["code"] == "ERR_MOSS_BUDGET_EXCEEDED"
        assert len(upstream_calls) == 2


@pytest.mark.asyncio
async def test_moss_service_reference_edit_and_request_object_wiring(tmp_path: Path) -> None:
    """[STUB] Verify ImageGenService.generate_image routes MOSS reference images to multipart /v1/images/edits."""
    ref_png_1 = _make_png(64, 64, rgb=(220, 120, 120))
    ref_png_2 = _make_png(64, 64, rgb=(120, 120, 220))
    out_png = _make_png(96, 128, rgb=(100, 180, 140))
    out_b64 = base64.b64encode(out_png).decode("ascii")

    captured_requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(
            {
                "path": request.url.path,
                "content_type": request.headers.get("content-type", ""),
                "group": request.headers.get("x-new-api-group"),
                "raw_bytes": request.content,
                "body": request.content.decode("latin1"),
            }
        )
        return httpx.Response(
            200,
            json={
                "model": "moss-image",
                "size": "768x1024",
                "quality": "high",
                "seed": 112233,
                "data": [{"b64_json": out_b64}],
            },
        )

    cfg = Settings(data_dir=tmp_path / "data", admin_password=TEST_PASSWORD)
    cfg.ensure_data_dirs()
    db = Database(cfg.db_path)
    await db.connect()
    await run_migrations(db)
    try:
        secrets = SecretManager(cfg.secret_path)
        svc = ImageGenService(
            db=db,
            settings=cfg,
            secrets=secrets,
            transport=httpx.MockTransport(handler),
        )

        # Unconfigured moss_image fails fast in validate_backend_configured
        raw_before = await svc.get_raw_config()
        with pytest.raises(ImageGenConfigError) as exc_info:
            svc.validate_backend_configured(raw_before, backend="moss_image")
        assert exc_info.value.code == "ERR_IMAGE_GEN_NOT_CONFIGURED"

        await svc.update_config(
            {
                "enabled": True,
                "active_backend": "moss_image",
                "moss_image": {
                    "base_url": "https://api.starbridge.zone",
                    "api_key": "fixture-moss-edit-token-5555",
                    "group": "MOSS",
                    "quality": "medium",
                    "auto_high_on_edit": True,
                    "enable_char_reference": True,
                    "enable_user_char_reference": True,
                    "loras": [
                        {"slot": 1, "strength": 0.6, "name": "Style", "kind": "standard"},
                        {
                            "slot": 86,
                            "strength": 0.75,
                            "name": "Multi-ref Edit",
                            "kind": "edit",
                            "max_references": 4,
                        },
                    ],
                },
            }
        )

        # 1) Single reference image -> /v1/images/edits with field name "image", auto_high_on_edit -> high
        res_single = await svc.generate_image(
            "the character holding a warm teacup near a window",
            backend="moss_image",
            reference_images=[(ref_png_1, "image/png")],
            kind="chat_selfie",
        )
        assert res_single["ok"] is True
        assert res_single["backend"] == "moss_image"
        assert res_single["char_reference_used"] is True
        assert res_single["char_reference_count"] == 1
        assert res_single["char_reference_mode"] == "moss_edit"

        assert len(captured_requests) == 1
        req1 = captured_requests[0]
        assert req1["path"] == "/v1/images/edits"
        assert "multipart/form-data" in req1["content_type"]
        assert 'name="image"' in req1["body"]
        assert 'name="image[]"' not in req1["body"]
        assert 'name="quality"\r\n\r\nhigh' in req1["body"]
        assert '"slot":86' in req1["body"]

        # 2) Two reference specs (character + user_persona) -> repeated "image[]" & user_reference_included=True
        res_dual = await svc.generate_image(
            "two friends walking along the harbor boardwalk",
            backend="moss_image",
            reference_specs=[
                ReferenceImageSpec(image_bytes=ref_png_1, role="character", source_tag="character_default"),
                ReferenceImageSpec(image_bytes=ref_png_2, role="character", source_tag="user_persona"),
            ],
            includes_protagonist=True,
            user_reference_included=True,
            kind="chat_scene",
        )
        assert res_dual["char_reference_used"] is True
        assert res_dual["char_reference_count"] == 2
        assert res_dual["user_reference_included"] is True
        assert res_dual["char_ref_sources"] == ["character_default", "user_persona"]

        assert len(captured_requests) == 2
        req2 = captured_requests[1]
        assert req2["path"] == "/v1/images/edits"
        assert req2["body"].count('name="image[]"') == 2
        assert 'name="image"' not in req2["body"]

        # 3) ImageGenRequest with moss_disable_edit_loras=True + enable_char_reference=False (map mode)
        req_obj = ImageGenRequest(
            prompt="top-down cozy seaside town map, no people",
            size="1344x768",
            moss_group="MOSS-MAP",
            moss_quality_preset="default",
            moss_negative_preset="clean",
            moss_disable_edit_loras=True,
            moss_params={"steps": 10, "cfg": 1.0},
            kind="map_overview",
        )
        res_map = await svc.generate_image(
            req_obj,
            backend="moss_image",
            overrides={"moss_image": {"enable_char_reference": False}},
            reference_images=[(ref_png_1, "image/png")],
        )
        assert res_map["ok"] is True
        assert res_map["char_reference_used"] is False
        assert res_map["char_reference_mode"] == "disabled"

        assert len(captured_requests) == 3
        req3 = captured_requests[2]
        assert req3["path"] == "/v1/images/generations"
        assert req3["group"] == "MOSS-MAP"
        map_payload = json.loads(req3["raw_bytes"].decode("utf-8"))
        assert map_payload["size"] == "1344x768"
        assert map_payload["moss"] == {"steps": 10, "cfg": 1.0}
        assert map_payload["loras"] == [{"slot": 1, "strength": 0.6}]
        assert "大师级杰作" in map_payload["prompt"]
        assert "watermark" in map_payload["negative_prompt"]
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 5. P1-01 Origin-bound MOSS API key guard (all 3 entry points + Starbridge aliases)
# ---------------------------------------------------------------------------


def test_moss_origin_bound_key_guard_blocks_cross_origin_and_allows_starbridge_aliases(
    tmp_path: Path,
) -> None:
    """[STUB] Verify saved MOSS API key is never sent to a different/downgraded origin across
    config updates, /moss/loras fetches, and /test overrides, while official Starbridge HTTPS
    route aliases seamlessly reuse the same Starbridge key."""
    png_b64 = base64.b64encode(_make_png(64, 64)).decode("ascii")
    upstream_calls: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        upstream_calls.append(
            {
                "method": request.method,
                "url": str(request.url),
                "host": request.url.host,
                "scheme": request.url.scheme,
                "path": request.url.path,
                "auth": request.headers.get("authorization"),
            }
        )
        if request.url.path == "/v1/loras":
            return httpx.Response(
                200,
                json={"model": "moss-image", "catalog_version": "v-origin", "max_mix": 32, "data": []},
            )
        if request.url.path == "/v1/images/generations":
            return httpx.Response(
                200,
                json={
                    "model": "moss-image",
                    "size": "768x1024",
                    "quality": "medium",
                    "seed": 1,
                    "data": [{"b64_json": png_b64}],
                },
            )
        return httpx.Response(404)

    app = _build_test_app(tmp_path, transport=httpx.MockTransport(handler))
    saved_sb_token = "fixture-moss-starbridge-token-1001"
    custom_relay_token = "fixture-moss-custom-relay-token-2002"

    with TestClient(app) as client:
        headers = _login(client)

        # Save initial key on api.starbridge.zone
        init_resp = client.put(
            "/api/image-gen/config",
            headers=headers,
            json={
                "enabled": True,
                "active_backend": "moss_image",
                "moss_image": {
                    "base_url": "https://api.starbridge.zone",
                    "api_key": saved_sb_token,
                },
            },
        )
        assert init_resp.status_code == 200, init_resp.text

        # 1) Official Starbridge HTTPS route aliases seamlessly reuse the saved key
        alias_put = client.put(
            "/api/image-gen/config",
            headers=headers,
            json={"moss_image": {"base_url": "https://aiapi.starbridge.zone"}},
        )
        assert alias_put.status_code == 200, alias_put.text
        assert alias_put.json()["moss_image"]["has_api_key"] is True

        alias_loras = client.post(
            "/api/image-gen/moss/loras",
            headers=headers,
            json={"base_url": "https://ai-api.starbridge.zone"},
        )
        assert alias_loras.status_code == 200, alias_loras.text
        assert len(upstream_calls) == 1
        assert upstream_calls[0]["host"] == "ai-api.starbridge.zone"
        assert upstream_calls[0]["auth"] == f"Bearer {saved_sb_token}"

        alias_test = client.post(
            "/api/image-gen/test",
            headers=headers,
            json={
                "prompt": "sunlit harbor pier",
                "backend": "moss_image",
                "moss_image": {"base_url": "https://api.starbridge.zone"},
            },
        )
        assert alias_test.status_code == 200, alias_test.text
        assert len(upstream_calls) == 2
        assert upstream_calls[1]["host"] == "api.starbridge.zone"
        assert upstream_calls[1]["auth"] == f"Bearer {saved_sb_token}"

        # 2) Cross-origin & HTTP scheme downgrade BLOCKED on update_config without new/cleared key
        for bad_base in (
            "https://evil.example.com",
            "http://api.starbridge.zone",
            "https://api.starbridge.zone:8443",
            "https://evil.starbridge.zone",
        ):
            blocked_put = client.put(
                "/api/image-gen/config",
                headers=headers,
                json={"moss_image": {"base_url": bad_base}},
            )
            assert blocked_put.status_code == 400, f"Expected 400 for {bad_base}, got {blocked_put.text}"
            assert blocked_put.json()["error"]["code"] == "ERR_IMAGE_GEN_INVALID_CONFIG"

        # Whitespace-only api_key does not satisfy cross-origin guard
        blocked_blank_key = client.put(
            "/api/image-gen/config",
            headers=headers,
            json={"moss_image": {"base_url": "https://evil.example.com", "api_key": "   "}},
        )
        assert blocked_blank_key.status_code == 400
        assert blocked_blank_key.json()["error"]["code"] == "ERR_IMAGE_GEN_INVALID_CONFIG"

        # 3) Cross-origin BLOCKED on /moss/loras (both flat & nested) with ZERO upstream calls
        blocked_loras_flat = client.post(
            "/api/image-gen/moss/loras",
            headers=headers,
            json={"base_url": "https://evil.example.com"},
        )
        assert blocked_loras_flat.status_code == 400
        assert blocked_loras_flat.json()["error"]["code"] == "ERR_IMAGE_GEN_NOT_CONFIGURED"

        blocked_loras_nested = client.post(
            "/api/image-gen/moss/loras",
            headers=headers,
            json={"moss_image": {"base_url": "http://api.starbridge.zone"}},
        )
        assert blocked_loras_nested.status_code == 400
        assert blocked_loras_nested.json()["error"]["code"] == "ERR_IMAGE_GEN_NOT_CONFIGURED"

        # 4) Cross-origin BLOCKED on /test (both nested moss_image & flat overrides) with ZERO upstream calls
        blocked_test_nested = client.post(
            "/api/image-gen/test",
            headers=headers,
            json={
                "prompt": "do not leak saved key",
                "backend": "moss_image",
                "moss_image": {"base_url": "https://evil.example.com"},
            },
        )
        assert blocked_test_nested.status_code == 400
        assert blocked_test_nested.json()["error"]["code"] == "ERR_IMAGE_GEN_NOT_CONFIGURED"

        blocked_test_flat = client.post(
            "/api/image-gen/test",
            headers=headers,
            json={
                "prompt": "do not leak saved key",
                "backend": "moss_image",
                "overrides": {"base_url": "https://evil.example.com"},
            },
        )
        assert blocked_test_flat.status_code == 400
        assert blocked_test_flat.json()["error"]["code"] == "ERR_IMAGE_GEN_NOT_CONFIGURED"
        assert len(upstream_calls) == 2

        # 5) Explicit new api_key allows one-shot cross-origin /moss/loras & /test without leaking old key
        ok_cross_loras = client.post(
            "/api/image-gen/moss/loras",
            headers=headers,
            json={
                "base_url": "https://custom-relay.example.com",
                "api_key": custom_relay_token,
            },
        )
        assert ok_cross_loras.status_code == 200, ok_cross_loras.text
        assert len(upstream_calls) == 3
        assert upstream_calls[2]["host"] == "custom-relay.example.com"
        assert upstream_calls[2]["auth"] == f"Bearer {custom_relay_token}"
        assert saved_sb_token not in str(upstream_calls[2]["auth"])

        # 6) Switching saved config to custom relay with explicit new key succeeds; then switching BACK
        #    to Starbridge without a new key is ALSO blocked (custom key cannot leak to Starbridge!)
        ok_custom_put = client.put(
            "/api/image-gen/config",
            headers=headers,
            json={
                "moss_image": {
                    "base_url": "https://custom-relay.example.com",
                    "api_key": custom_relay_token,
                }
            },
        )
        assert ok_custom_put.status_code == 200, ok_custom_put.text

        blocked_back_to_sb = client.put(
            "/api/image-gen/config",
            headers=headers,
            json={"moss_image": {"base_url": "https://api.starbridge.zone"}},
        )
        assert blocked_back_to_sb.status_code == 400
        assert blocked_back_to_sb.json()["error"]["code"] == "ERR_IMAGE_GEN_INVALID_CONFIG"

        # 7) Explicit clear_api_key=True allows switching to a new domain cleanly
        ok_clear_put = client.put(
            "/api/image-gen/config",
            headers=headers,
            json={
                "moss_image": {
                    "base_url": "https://fresh-relay.example.com",
                    "clear_api_key": True,
                }
            },
        )
        assert ok_clear_put.status_code == 200, ok_clear_put.text
        assert ok_clear_put.json()["moss_image"]["base_url"] == "https://fresh-relay.example.com"
        assert ok_clear_put.json()["moss_image"]["has_api_key"] is False


# ---------------------------------------------------------------------------
# 6. P1-04 Upstream 401/403 NEVER returns app HTTP 401 (preserves user session)
# ---------------------------------------------------------------------------


def test_moss_upstream_401_and_403_never_return_app_401_or_logout_session(tmp_path: Path) -> None:
    """[STUB] Upstream Starbridge 401/403 must map to HTTP 502 (never app HTTP 401) so the
    frontend auth interceptor never logs out the user."""
    wrong_key = "fixture-moss-invalid-token-0000"
    upstream_status = {"code": 401}

    def handler(request: httpx.Request) -> httpx.Response:
        status = upstream_status["code"]
        return httpx.Response(
            status,
            json={
                "error": {
                    "code": "invalid_api_key" if status == 401 else "permission_denied",
                    "message": f"upstream rejected {wrong_key}",
                }
            },
        )

    app = _build_test_app(tmp_path, transport=httpx.MockTransport(handler))
    with TestClient(app) as client:
        headers = _login(client)

        # 1) POST /api/image-gen/moss/loras with upstream 401 -> returns HTTP 502 + ERR_MOSS_AUTH_FAILED
        loras_401 = client.post(
            "/api/image-gen/moss/loras",
            headers=headers,
            json={"api_key": wrong_key},
        )
        assert loras_401.status_code == 502, loras_401.text
        err1 = loras_401.json()["error"]
        assert err1["code"] == "ERR_MOSS_AUTH_FAILED"
        assert err1["detail"]["upstream_status"] == 401
        assert wrong_key not in json.dumps(err1)

        # Same authenticated session still returns 200 on GET /api/image-gen/config
        still_authed_1 = client.get("/api/image-gen/config", headers=headers)
        assert still_authed_1.status_code == 200

        # 2) POST /api/image-gen/test with upstream 401 -> returns HTTP 502 + ERR_MOSS_AUTH_FAILED
        test_401 = client.post(
            "/api/image-gen/test",
            headers=headers,
            json={
                "prompt": "a rainy street at night",
                "backend": "moss_image",
                "moss_image": {"api_key": wrong_key},
            },
        )
        assert test_401.status_code == 502, test_401.text
        err2 = test_401.json()["error"]
        assert err2["code"] == "ERR_MOSS_AUTH_FAILED"
        assert err2["detail"]["upstream_status"] == 401
        assert wrong_key not in json.dumps(err2)

        still_authed_2 = client.get("/api/image-gen/config", headers=headers)
        assert still_authed_2.status_code == 200

        # 3) Upstream 403 -> also returns HTTP 502 (not 401/403) and keeps session alive
        upstream_status["code"] = 403
        loras_403 = client.post(
            "/api/image-gen/moss/loras",
            headers=headers,
            json={"api_key": wrong_key},
        )
        assert loras_403.status_code == 502, loras_403.text
        assert loras_403.json()["error"]["detail"]["upstream_status"] == 403
        assert client.get("/api/image-gen/config", headers=headers).status_code == 200


# ---------------------------------------------------------------------------
# 7. P1-03 Post-pre_dispatch_guard reference permission refresh & world barrier
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_moss_post_guard_revokes_user_and_char_refs_and_preserves_world_barrier(
    tmp_path: Path,
) -> None:
    """[STUB] Verify disabling enable_user_char_reference or enable_char_reference during
    pre_dispatch_guard immediately strips unauthorized reference images before upstream dispatch,
    and a world-switch generation bump during the post-guard refresh re-triggers the barrier."""
    char_png = _make_png(64, 64, rgb=(230, 80, 90))
    user_png = _make_png(64, 64, rgb=(70, 95, 240))
    out_png = _make_png(96, 128, rgb=(110, 190, 130))
    out_b64 = base64.b64encode(out_png).decode("ascii")

    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(
            {
                "path": request.url.path,
                "content_type": request.headers.get("content-type", ""),
                "raw_bytes": request.content,
            }
        )
        return httpx.Response(
            200,
            json={
                "model": "moss-image",
                "size": "768x1024",
                "quality": "high",
                "seed": 777,
                "data": [{"b64_json": out_b64}],
            },
        )

    cfg = Settings(data_dir=tmp_path / "data", admin_password=TEST_PASSWORD)
    cfg.ensure_data_dirs()
    db = Database(cfg.db_path)
    await db.connect()
    await run_migrations(db)
    try:
        svc = ImageGenService(
            db=db,
            settings=cfg,
            secrets=SecretManager(cfg.secret_path),
            transport=httpx.MockTransport(handler),
        )
        await svc.update_config(
            {
                "enabled": True,
                "active_backend": "moss_image",
                "moss_image": {
                    "base_url": "https://api.starbridge.zone",
                    "api_key": "fixture-moss-guard-token-3003",
                    "enable_char_reference": True,
                    "enable_user_char_reference": True,
                },
            }
        )

        # 1) Disable enable_user_char_reference inside pre_dispatch_guard -> ONLY char_png uploaded
        guard_calls_1 = 0

        async def _revoke_user_ref_in_guard() -> None:
            nonlocal guard_calls_1
            guard_calls_1 += 1
            await svc.update_config({"moss_image": {"enable_user_char_reference": False}})

        res_1 = await svc.generate_image(
            "two friends drinking tea by the bay",
            backend="moss_image",
            reference_images=[(char_png, "image/png"), (user_png, "image/png")],
            reference_specs=[
                ReferenceImageSpec(image_bytes=char_png, role="character", source_tag="character_default"),
                ReferenceImageSpec(image_bytes=user_png, role="character", source_tag="user_persona"),
            ],
            includes_protagonist=True,
            user_reference_included=True,
            kind="chat_scene",
            pre_dispatch_guard=_revoke_user_ref_in_guard,
        )
        assert guard_calls_1 == 1
        assert res_1["char_reference_used"] is True
        assert res_1["char_reference_count"] == 1
        assert res_1["user_reference_included"] is False
        assert len(captured) == 1
        assert captured[0]["path"] == "/v1/images/edits"
        assert char_png in captured[0]["raw_bytes"]
        assert user_png not in captured[0]["raw_bytes"]

        # 2) Re-enable both, then disable enable_char_reference inside pre_dispatch_guard -> T2I zero images
        await svc.update_config(
            {"moss_image": {"enable_char_reference": True, "enable_user_char_reference": True}}
        )
        guard_calls_2 = 0

        async def _revoke_all_char_refs_in_guard() -> None:
            nonlocal guard_calls_2
            guard_calls_2 += 1
            await svc.update_config({"moss_image": {"enable_char_reference": False}})

        res_2 = await svc.generate_image(
            "sunset over the lighthouse",
            backend="moss_image",
            reference_images=[(char_png, "image/png"), (user_png, "image/png")],
            reference_specs=[
                ReferenceImageSpec(image_bytes=char_png, role="character", source_tag="character_default"),
                ReferenceImageSpec(image_bytes=user_png, role="character", source_tag="user_persona"),
            ],
            includes_protagonist=True,
            user_reference_included=True,
            kind="chat_scene",
            pre_dispatch_guard=_revoke_all_char_refs_in_guard,
        )
        assert guard_calls_2 == 1
        assert res_2["char_reference_used"] is False
        assert res_2["char_reference_count"] == 0
        assert res_2["user_reference_included"] is False
        assert len(captured) == 2
        assert captured[1]["path"] == "/v1/images/generations"
        assert char_png not in captured[1]["raw_bytes"]
        assert user_png not in captured[1]["raw_bytes"]

        # 3) Legacy solo user_persona reference (reference_specs=None, len=1) fails closed to T2I
        await svc.update_config(
            {"moss_image": {"enable_char_reference": True, "enable_user_char_reference": True}}
        )

        async def _revoke_legacy_solo_user_ref() -> None:
            await svc.update_config({"moss_image": {"enable_user_char_reference": False}})

        res_3 = await svc.generate_image(
            "solo protagonist silhouette on the pier",
            backend="moss_image",
            reference_images=[(user_png, "image/png")],
            reference_specs=None,
            includes_protagonist=True,
            user_reference_included=True,
            kind="chat_scene",
            pre_dispatch_guard=_revoke_legacy_solo_user_ref,
        )
        assert res_3["char_reference_used"] is False
        assert res_3["user_reference_included"] is False
        assert len(captured) == 3
        assert captured[2]["path"] == "/v1/images/generations"
        assert user_png not in captured[2]["raw_bytes"]

        # 4) World switch generation bump during post-guard get_raw_config re-runs guard & blocks dispatch
        await svc.update_config(
            {"moss_image": {"enable_char_reference": True, "enable_user_char_reference": True}}
        )
        guard_calls_4 = 0
        orig_get_raw = svc.get_raw_config

        async def _world_switch_during_recheck() -> dict[str, Any]:
            cfg_now = await orig_get_raw()
            if guard_calls_4 == 1:
                db.bump_world_switch_generation()
            return cfg_now

        async def _world_barrier_guard() -> None:
            nonlocal guard_calls_4
            guard_calls_4 += 1
            if guard_calls_4 >= 2:
                raise AppError("ERR_WORLD_SWITCHED", "world switched mid-dispatch", status_code=409)

        svc.get_raw_config = _world_switch_during_recheck  # type: ignore[method-assign]
        try:
            with pytest.raises(AppError) as exc_info:
                await svc.generate_image(
                    "stale world request",
                    backend="moss_image",
                    reference_specs=[
                        ReferenceImageSpec(image_bytes=char_png, role="character", source_tag="character_default"),
                    ],
                    kind="chat_scene",
                    pre_dispatch_guard=_world_barrier_guard,
                )
            assert exc_info.value.code == "ERR_WORLD_SWITCHED"
            assert guard_calls_4 == 2
            assert len(captured) == 3
        finally:
            svc.get_raw_config = orig_get_raw  # type: ignore[method-assign]

        # 5) Explicit True overrides (both flat & nested) CANNOT bypass live DB revocation after guard
        for idx_case, ov in enumerate(
            (
                {"enable_char_reference": True, "enable_user_char_reference": True},
                {"moss_image": {"enable_char_reference": True, "enable_user_char_reference": True}},
            ),
            start=1,
        ):
            await svc.update_config(
                {"moss_image": {"enable_char_reference": True, "enable_user_char_reference": True}}
            )

            async def _revoke_despite_override() -> None:
                await svc.update_config({"moss_image": {"enable_user_char_reference": False}})

            res_ov = await svc.generate_image(
                f"override revocation check {idx_case}",
                backend="moss_image",
                overrides=ov,
                reference_images=[(char_png, "image/png"), (user_png, "image/png")],
                reference_specs=[
                    ReferenceImageSpec(image_bytes=char_png, role="character", source_tag="character_default"),
                    ReferenceImageSpec(image_bytes=user_png, role="character", source_tag="user_persona"),
                ],
                includes_protagonist=True,
                user_reference_included=True,
                kind="chat_scene",
                pre_dispatch_guard=_revoke_despite_override,
            )
            assert res_ov["user_reference_included"] is False
            assert res_ov["char_reference_count"] == 1
            assert user_png not in captured[-1]["raw_bytes"]
            assert char_png in captured[-1]["raw_bytes"]
    finally:
        await db.close()
