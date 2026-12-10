"""Positive and negative security tests for APK cross-origin media query-token auth & PNA preflight."""

from __future__ import annotations

import importlib.util
import struct
import zlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import parse_qsl

import pytest

from app.auth.deps import (
    extract_session_token,
    is_readonly_media_asset_request,
    require_auth,
)
from app.auth.service import AuthService
from app.config import AppError, Settings
from app.db.crypto import SecretManager
from app.db.database import Database
from app.db.migrations import run_migrations
from app.runtime import AppContainer

_HAS_FASTAPI = importlib.util.find_spec("fastapi") is not None

_ALLOWED_MEDIA_PATHS: tuple[str, ...] = (
    "/api/map/assets/town_bg_01.png",
    "/api/characters/assets/char_avatar_01.webp",
    "/api/image-gen/assets/gen_abcd1234.png",
    "/api/wardrobe/assets/item_01.jpg",
    "/api/chat/uploads/up_001.png",
    "/api/audio/tts_clip_01.mp3",
    "/api/system/user-persona/assets/ua_0123456789abcdef",
)

_DISALLOWED_METHODS: tuple[str, ...] = ("DELETE", "POST", "PATCH", "PUT", "OPTIONS")

_DISALLOWED_GET_PATHS: tuple[str, ...] = (
    "/api/auth/me",
    "/api/characters",
    "/api/characters/char_01",
    "/api/map/town",
    "/api/providers",
    "/api/chat/timeline",
    "/api/system/config",
    "/api/image-gen/history",
    "/api/wardrobe/items",
    "/api/tts/config",
    # Collection / empty-segment paths (no asset_id)
    "/api/image-gen/assets",
    "/api/image-gen/assets/",
    "/api/map/assets",
    "/api/map/assets/",
    "/api/characters/assets",
    "/api/wardrobe/assets",
    "/api/chat/uploads",
    "/api/audio",
    "/api/audio/",
    "/api/system/user-persona/assets",
    "/api/system/user-persona/assets/",
    # Multi-segment / traversal / newline bypass attempts
    "/api/map/assets/a/b",
    "/api/map/assets/floorplan/home/f1",
    "/api/characters/assets/a/b",
    "/api/image-gen/assets/a/b",
    "/api/wardrobe/assets/a/b",
    "/api/chat/uploads/a/b",
    "/api/audio/a/b",
    "/api/system/user-persona/assets/a/b",
    "/api/system/user-persona/assets/../config",
    "/api/system/user-persona/assets/ua_0123456789abcdef\n",
    "/api/map/assets/../auth/me",
    "/api/map/assets/town_bg.png\n",
)


class _CaseInsensitiveHeaders:
    """Minimal Starlette-compatible case-insensitive headers view."""

    def __init__(self, initial: dict[str, str] | None = None) -> None:
        self._data: dict[str, str] = {
            k.lower(): v for k, v in (initial or {}).items()
        }

    def get(self, key: str, default: str | None = None) -> str | None:
        return self._data.get(key.lower(), default)


def _make_request(
    method: str,
    raw_url: str,
    *,
    headers: dict[str, str] | None = None,
    cookies: dict[str, str] | None = None,
    query_params: dict[str, str] | None = None,
    container: AppContainer | None = None,
) -> Any:
    """Build a lightweight Request-like object matching Starlette's Request attributes."""
    if "?" in raw_url:
        raw_path, raw_query = raw_url.split("?", 1)
    else:
        raw_path, raw_query = raw_url, ""
    merged_query = dict(parse_qsl(raw_query, keep_blank_values=True))
    if query_params:
        merged_query.update(query_params)
    return SimpleNamespace(
        method=method,
        url=SimpleNamespace(path=raw_path),
        headers=_CaseInsensitiveHeaders(headers),
        cookies=dict(cookies or {}),
        query_params=merged_query,
        app=SimpleNamespace(state=SimpleNamespace(container=container)),
    )


def _make_png(rgb: tuple[int, int, int] = (48, 128, 210)) -> bytes:
    """Create a minimal valid 1x1 PNG image."""

    def _chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes([0, rgb[0], rgb[1], rgb[2]]))
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", idat)
        + _chunk(b"IEND", b"")
    )


# ---------------------------------------------------------------------------
# 1. Pure unit tests for extract_session_token (run everywhere, no FastAPI needed)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["GET", "HEAD"])
@pytest.mark.parametrize("path", _ALLOWED_MEDIA_PATHS)
def test_extract_session_token_accepts_query_token_on_readonly_media_routes(
    method: str,
    path: str,
) -> None:
    req = _make_request(method, f"{path}?v=etag123&token=valid_tok")
    assert is_readonly_media_asset_request(req) is True
    assert extract_session_token(req) == "valid_tok"


def test_extract_session_token_strips_query_token_and_rejects_blank() -> None:
    padded = _make_request("GET", "/api/map/assets/bg.png", query_params={"token": "  padded_tok  "})
    assert extract_session_token(padded) == "padded_tok"

    blank = _make_request("GET", "/api/map/assets/bg.png", query_params={"token": "   "})
    assert extract_session_token(blank) is None

    empty = _make_request("GET", "/api/map/assets/bg.png?token=")
    assert extract_session_token(empty) is None

    missing = _make_request("GET", "/api/map/assets/bg.png?v=1")
    assert extract_session_token(missing) is None


def test_extract_session_token_priority_bearer_over_cookie_over_query() -> None:
    path = "/api/map/assets/town_bg.png?token=query_tok"

    # 1) Bearer beats both Cookie and ?token=
    req_all = _make_request(
        "GET",
        path,
        headers={"Authorization": "Bearer bearer_tok"},
        cookies={"rp_town_session": "cookie_tok"},
    )
    assert extract_session_token(req_all) == "bearer_tok"

    # 2) Cookie beats ?token= when Bearer is absent
    req_cookie_and_query = _make_request(
        "GET",
        path,
        cookies={"rp_town_session": "cookie_tok"},
    )
    assert extract_session_token(req_cookie_and_query) == "cookie_tok"

    # 3) Falls back to ?token= only when both Bearer and Cookie are absent
    req_query_only = _make_request("GET", path)
    assert extract_session_token(req_query_only) == "query_tok"


@pytest.mark.parametrize("method", _DISALLOWED_METHODS)
@pytest.mark.parametrize("path", _ALLOWED_MEDIA_PATHS)
def test_extract_session_token_rejects_query_token_on_write_methods(
    method: str,
    path: str,
) -> None:
    req = _make_request(method, f"{path}?token=valid_tok")
    assert is_readonly_media_asset_request(req) is False
    assert extract_session_token(req) is None


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("DELETE", "/api/image-gen/assets/gen_12345678"),
        ("PATCH", "/api/image-gen/assets/gen_12345678"),
        ("DELETE", "/api/audio/cache"),
        ("DELETE", "/api/map/assets/town-bg"),
        ("POST", "/api/map/assets/from-gallery"),
        ("POST", "/api/wardrobe/assets"),
        ("POST", "/api/chat/uploads"),
        ("POST", "/api/system/user-persona/reference-image"),
        ("DELETE", "/api/system/user-persona/reference-image"),
        ("POST", "/api/system/user-persona/extract-tags"),
        ("PUT", "/api/system/user-persona/assets/ua_0123456789abcdef"),
        ("POST", "/api/system/user-persona/assets/ua_0123456789abcdef"),
    ],
)
def test_extract_session_token_rejects_real_mutating_media_endpoints(
    method: str,
    path: str,
) -> None:
    req = _make_request(method, f"{path}?token=valid_tok")
    assert extract_session_token(req) is None


@pytest.mark.parametrize("path", _DISALLOWED_GET_PATHS)
def test_extract_session_token_rejects_query_token_on_non_media_and_invalid_get_paths(
    path: str,
) -> None:
    req = _make_request("GET", path, query_params={"token": "valid_tok"})
    assert is_readonly_media_asset_request(req) is False
    assert extract_session_token(req) is None


# ---------------------------------------------------------------------------
# 2. Real require_auth + real AuthService + SQLite DB tests (no FastAPI needed)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_require_auth_enforces_media_query_token_policy_with_real_auth_service(
    tmp_path: Path,
) -> None:
    settings = Settings(
        data_dir=tmp_path / "data",
        admin_password="ApkMediaAuth!2026",
        cookie_secure=False,
    )
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    try:
        await run_migrations(db)
        secrets = SecretManager(settings.secret_path)
        auth_service = AuthService(db=db, settings=settings)
        await auth_service.ensure_password_initialized()
        container = AppContainer(
            settings=settings,
            db=db,
            secrets=secrets,
            auth_service=auth_service,
        )

        valid_token, session_info = await auth_service.login(
            client_ip="127.0.0.1",
            password="ApkMediaAuth!2026",
            device_name="apk-test-device",
            device_type="android_apk",
        )
        assert valid_token

        # Positive: all read-only media routes succeed for GET & HEAD with valid ?token=
        for method in ("GET", "HEAD"):
            for path in _ALLOWED_MEDIA_PATHS:
                req = _make_request(
                    method,
                    f"{path}?token={valid_token}",
                    container=container,
                )
                session = await require_auth(req)
                assert session.device_name == "apk-test-device"
                assert session.device_type == "android_apk"

        # Negative: forged/invalid ?token=bad MUST raise 401 (both GET & HEAD)
        for method in ("GET", "HEAD"):
            for path in _ALLOWED_MEDIA_PATHS:
                bad_req = _make_request(method, f"{path}?token=bad-forged-token", container=container)
                with pytest.raises(AppError) as exc_info:
                    await require_auth(bad_req)
                assert exc_info.value.status_code == 401
                assert exc_info.value.code == "ERR_UNAUTHORIZED"

        # Negative: write methods on all media paths with valid ?token= MUST raise 401
        for method in ("DELETE", "POST", "PATCH", "PUT"):
            for path in _ALLOWED_MEDIA_PATHS:
                write_req = _make_request(
                    method,
                    f"{path}?token={valid_token}",
                    container=container,
                )
                with pytest.raises(AppError) as exc_info:
                    await require_auth(write_req)
                assert exc_info.value.status_code == 401
                assert exc_info.value.code == "ERR_UNAUTHORIZED"

        # Negative: user-persona mutating endpoints MUST reject ?token= with 401
        for method, path in (
            ("POST", "/api/system/user-persona/reference-image"),
            ("DELETE", "/api/system/user-persona/reference-image"),
            ("POST", "/api/system/user-persona/extract-tags"),
        ):
            mut_req = _make_request(method, f"{path}?token={valid_token}", container=container)
            with pytest.raises(AppError) as exc_info:
                await require_auth(mut_req)
            assert exc_info.value.status_code == 401
            assert exc_info.value.code == "ERR_UNAUTHORIZED"

        # Negative: non-media GET paths, collections & multi-segment paths with valid ?token= MUST raise 401
        for path in (
            "/api/auth/me",
            "/api/characters",
            "/api/map/town",
            "/api/providers",
            "/api/chat/timeline",
            "/api/image-gen/assets",
            "/api/map/assets/a/b",
            "/api/system/user-persona/assets",
            "/api/system/user-persona/assets/",
            "/api/system/user-persona/assets/a/b",
        ):
            json_req = _make_request("GET", f"{path}?token={valid_token}", container=container)
            with pytest.raises(AppError) as exc_info:
                await require_auth(json_req)
            assert exc_info.value.status_code == 401
            assert exc_info.value.code == "ERR_UNAUTHORIZED"

        # Negative: invalid Bearer or invalid Cookie MUST NOT fall back to valid ?token=
        bad_bearer_req = _make_request(
            "GET",
            f"/api/map/assets/bg.png?token={valid_token}",
            headers={"Authorization": "Bearer invalid-overrides-query"},
            container=container,
        )
        with pytest.raises(AppError) as exc_info:
            await require_auth(bad_bearer_req)
        assert exc_info.value.status_code == 401

        bad_cookie_req = _make_request(
            "GET",
            f"/api/map/assets/bg.png?token={valid_token}",
            cookies={settings.session_cookie_name: "invalid-cookie-overrides-query"},
            container=container,
        )
        with pytest.raises(AppError) as exc_info:
            await require_auth(bad_cookie_req)
        assert exc_info.value.status_code == 401

        # Negative: after logout, previously valid ?token= MUST be rejected with 401
        await auth_service.logout(session_info.token_hash)
        revoked_req = _make_request(
            "GET",
            f"/api/map/assets/bg.png?token={valid_token}",
            container=container,
        )
        with pytest.raises(AppError) as exc_info:
            await require_auth(revoked_req)
        assert exc_info.value.status_code == 401
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 3. Real FastAPI TestClient integration tests (run in full where FastAPI is installed)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _HAS_FASTAPI, reason="fastapi not installed in this environment")
def test_fastapi_media_query_token_and_pna_preflight(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fastapi.testclient import TestClient

    from app.main import create_app

    monkeypatch.setenv("RP_TOWN_DISABLE_SCHEDULER", "1")
    settings = Settings(
        data_dir=tmp_path / "data",
        admin_password="IntegrationPass!2026",
        cookie_secure=False,
    )
    app = create_app(settings)
    png_bytes = _make_png((20, 160, 190))

    with TestClient(app) as client:
        # 1) Login as APK device to obtain a real Bearer session token
        login_resp = client.post(
            "/api/auth/login",
            json={
                "password": "IntegrationPass!2026",
                "device_name": "apk-client",
                "device_type": "android_apk",
                "issue_token": True,
            },
        )
        assert login_resp.status_code == 200
        raw_token = login_resp.json()["token"]
        assert isinstance(raw_token, str) and len(raw_token) >= 32

        # Upload a real map asset using Bearer header
        upload_resp = client.post(
            "/api/map/assets",
            headers={"Authorization": f"Bearer {raw_token}"},
            data={"role": "town_bg"},
            files={"file": ("town_bg.png", png_bytes, "image/png")},
        )
        assert upload_resp.status_code == 200
        asset_id = upload_resp.json()["asset_id"]
        assert asset_id

        # Upload a real protagonist reference image using Bearer header
        user_ref_png = _make_png((180, 90, 160))
        user_upload_resp = client.post(
            "/api/system/user-persona/reference-image",
            headers={"Authorization": f"Bearer {raw_token}"},
            data={"extract_tags": "false"},
            files={"file": ("protagonist.png", user_ref_png, "image/png")},
        )
        assert user_upload_resp.status_code == 200
        user_asset_id = user_upload_resp.json()["user_persona"]["ref_image_asset_id"]
        assert user_asset_id

        # Clear cookies to simulate cross-origin APK <img> / <audio> with zero Cookie / Bearer
        client.cookies.clear()
        assert not client.cookies

        # Unauthenticated media fetch -> 401
        no_auth = client.get(f"/api/map/assets/{asset_id}")
        assert no_auth.status_code == 401
        assert no_auth.json()["error"]["code"] == "ERR_UNAUTHORIZED"

        # Forged ?token= -> 401
        bad_tok = client.get(f"/api/map/assets/{asset_id}", params={"token": "bad-token"})
        assert bad_tok.status_code == 401
        assert bad_tok.json()["error"]["code"] == "ERR_UNAUTHORIZED"

        # Valid ?token= on GET /api/map/assets/{id} -> 200 with exact PNG bytes
        ok_media = client.get(f"/api/map/assets/{asset_id}", params={"v": "1", "token": raw_token})
        assert ok_media.status_code == 200
        assert ok_media.content == png_bytes
        assert ok_media.headers["content-type"].startswith("image/png")

        # Protagonist reference asset: unauth/forged -> 401; GET & HEAD with valid ?token= -> 200
        assert client.get(f"/api/system/user-persona/assets/{user_asset_id}").status_code == 401
        assert (
            client.get(
                f"/api/system/user-persona/assets/{user_asset_id}",
                params={"token": "bad-token"},
            ).status_code
            == 401
        )
        assert (
            client.head(
                f"/api/system/user-persona/assets/{user_asset_id}",
                params={"token": "bad-token"},
            ).status_code
            == 401
        )
        ok_user_get = client.get(
            f"/api/system/user-persona/assets/{user_asset_id}",
            params={"v": "1", "token": raw_token},
        )
        assert ok_user_get.status_code == 200
        assert ok_user_get.content == user_ref_png
        assert ok_user_get.headers["content-type"].startswith("image/png")

        ok_user_head = client.head(
            f"/api/system/user-persona/assets/{user_asset_id}",
            params={"token": raw_token},
        )
        assert ok_user_head.status_code == 200
        assert ok_user_head.content == b""
        assert ok_user_head.headers["content-length"] == str(len(user_ref_png))

        assert (
            client.get(
                "/api/system/user-persona/assets/ua_0000000000000000",
                params={"token": raw_token},
            ).status_code
            == 404
        )

        # Router-level Depends(require_auth) on image-gen & audio routes:
        # invalid ?token= -> 401; valid ?token= passes auth and hits 404 for absent asset
        assert client.get("/api/image-gen/assets/gen_missing01", params={"token": "bad"}).status_code == 401
        assert client.get("/api/image-gen/assets/gen_missing01", params={"token": raw_token}).status_code == 404
        assert client.get("/api/audio/aud_missing01", params={"token": "bad"}).status_code == 401
        assert client.get("/api/audio/aud_missing01", params={"token": raw_token}).status_code == 404

        # Non-media JSON GET endpoints MUST reject ?token= with 401
        for path in (
            "/api/auth/me",
            "/api/characters",
            "/api/map/town",
            "/api/providers",
            "/api/chat/timeline",
            "/api/system/config",
            "/api/image-gen/history",
        ):
            resp = client.get(path, params={"token": raw_token})
            assert resp.status_code == 401, f"GET {path}?token=... must return 401, got {resp.status_code}"
            assert resp.json()["error"]["code"] == "ERR_UNAUTHORIZED"

        # Mutating endpoints on media & user-persona prefixes MUST reject ?token= with 401
        assert client.post(
            "/api/system/user-persona/reference-image",
            params={"token": raw_token},
            json={"generated_image_id": "gen_missing01"},
        ).status_code == 401
        assert client.delete(
            "/api/system/user-persona/reference-image",
            params={"token": raw_token},
        ).status_code == 401
        assert client.post(
            "/api/system/user-persona/extract-tags",
            params={"token": raw_token},
            json={"overwrite_tags": True},
        ).status_code == 401
        assert client.delete(
            "/api/image-gen/assets",
            params={"token": raw_token},
        ).status_code == 401
        assert client.delete(
            "/api/image-gen/assets/gen_missing01",
            params={"token": raw_token},
        ).status_code == 401
        assert client.patch(
            "/api/image-gen/assets/gen_missing01",
            params={"token": raw_token},
            json={"pinned": True},
        ).status_code == 401
        assert client.delete(
            "/api/audio/cache",
            params={"token": raw_token},
        ).status_code == 401
        assert client.delete(
            "/api/map/assets/town-bg",
            params={"token": raw_token},
        ).status_code == 401
        assert client.delete(
            "/api/map/assets/floorplan/home/f1",
            params={"token": raw_token},
        ).status_code == 401
        assert client.post(
            "/api/map/assets/from-gallery",
            params={"token": raw_token},
            json={"generated_image_id": "gen_missing01"},
        ).status_code == 401

        # 2) Private Network Access (PNA) preflight checks
        pna_http_localhost = client.options(
            f"/api/map/assets/{asset_id}",
            headers={
                "Origin": "http://localhost",
                "Access-Control-Request-Method": "GET",
                "Access-Control-Request-Private-Network": "true",
            },
        )
        assert pna_http_localhost.status_code == 200
        assert pna_http_localhost.headers.get("access-control-allow-origin") == "http://localhost"
        assert pna_http_localhost.headers.get("access-control-allow-private-network") == "true"

        pna_https_localhost = client.options(
            "/api/auth/me",
            headers={
                "Origin": "https://localhost",
                "Access-Control-Request-Method": "GET",
                "Access-Control-Request-Headers": "authorization",
                "Access-Control-Request-Private-Network": "true",
            },
        )
        assert pna_https_localhost.status_code == 200
        assert pna_https_localhost.headers.get("access-control-allow-origin") == "https://localhost"
        assert pna_https_localhost.headers.get("access-control-allow-private-network") == "true"

        # Reverse PNA: disallowed origin MUST NOT receive Access-Control-Allow-Private-Network
        pna_evil = client.options(
            "/api/auth/me",
            headers={
                "Origin": "https://evil.example.com",
                "Access-Control-Request-Method": "GET",
                "Access-Control-Request-Private-Network": "true",
            },
        )
        assert pna_evil.headers.get("access-control-allow-origin") is None
        assert pna_evil.headers.get("access-control-allow-private-network") is None

        # Non-PNA preflight: normal CORS preflight does NOT add PNA header unless requested
        normal_cors = client.options(
            "/api/auth/me",
            headers={
                "Origin": "http://localhost",
                "Access-Control-Request-Method": "GET",
            },
        )
        assert normal_cors.status_code == 200
        assert normal_cors.headers.get("access-control-allow-origin") == "http://localhost"
        assert normal_cors.headers.get("access-control-allow-private-network") is None


@pytest.mark.skipif(not _HAS_FASTAPI, reason="fastapi not installed in this environment")
@pytest.mark.asyncio
async def test_pna_middleware_asgi_edge_cases() -> None:
    from app.main import PrivateNetworkAccessMiddleware

    async def _dummy_app(
        scope: dict[str, Any],
        _receive: Any,
        send: Any,
        *,
        extra_headers: list[tuple[bytes, bytes]] | None = None,
    ) -> None:
        if scope["type"] != "http":
            await send({"type": "websocket.accept"})
            return
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": list(extra_headers or []),
            }
        )
        await send({"type": "http.response.body", "body": b""})

    middleware = PrivateNetworkAccessMiddleware(
        _dummy_app,
        allowed_origins=["http://localhost"],
    )

    # 1) Non-HTTP scope (WebSocket) passes straight through untouched
    ws_events: list[dict[str, Any]] = []

    async def _ws_send(msg: dict[str, Any]) -> None:
        ws_events.append(msg)

    await middleware({"type": "websocket", "path": "/api/ws"}, None, _ws_send)
    assert ws_events == [{"type": "websocket.accept"}]

    # 2) Missing Origin with PNA header and no ACAO -> fail closed (no PNA response header)
    no_origin_events: list[dict[str, Any]] = []

    async def _collect_no_origin(msg: dict[str, Any]) -> None:
        no_origin_events.append(msg)

    await middleware(
        {
            "type": "http",
            "headers": [(b"access-control-request-private-network", b"true")],
        },
        None,
        _collect_no_origin,
    )
    start_headers = dict(no_origin_events[0]["headers"])
    assert b"access-control-allow-private-network" not in start_headers

    # 3) Response already containing Access-Control-Allow-Private-Network is not duplicated
    async def _already_pna_app(scope: dict[str, Any], receive: Any, send: Any) -> None:
        await _dummy_app(
            scope,
            receive,
            send,
            extra_headers=[
                (b"access-control-allow-origin", b"http://localhost"),
                (b"access-control-allow-private-network", b"true"),
            ],
        )

    dup_events: list[dict[str, Any]] = []

    async def _collect_dup(msg: dict[str, Any]) -> None:
        dup_events.append(msg)

    dup_mw = PrivateNetworkAccessMiddleware(_already_pna_app, allowed_origins=["http://localhost"])
    await dup_mw(
        {
            "type": "http",
            "headers": [
                (b"origin", b"http://localhost"),
                (b"access-control-request-private-network", b"true"),
            ],
        },
        None,
        _collect_dup,
    )
    pna_headers = [
        v
        for k, v in dup_events[0]["headers"]
        if k.lower() == b"access-control-allow-private-network"
    ]
    assert pna_headers == [b"true"]
