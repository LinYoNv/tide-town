from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import re

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
import httpx
import pytest

from app.api.auth import router as auth_router
from app.api.system import PUBLIC_CONFIG_KEYS, router as system_router
from app.auth.service import ADMIN_PASSWORD_CONFIG_KEY, AuthService, SlidingWindowRateLimiter
from app.config import AppError, Settings
from app.db.crypto import SecretManager, is_pure_hex
from app.db.database import Database
from app.db.migrations import run_migrations
from app.runtime import AppContainer

_BASE64URL_RE = re.compile(r"^[A-Za-z0-9_-]+$")


class FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class FakeUtcClock:
    def __init__(self, start: datetime | None = None) -> None:
        self.now = start or datetime(2026, 12, 1, 12, 0, 0, tzinfo=timezone.utc)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, **kwargs: float) -> None:
        self.now += timedelta(**kwargs)


async def _build_test_app(
    tmp_path: Path,
    *,
    admin_password: str = "OwnerPass!2026",
    max_attempts: int = 3,
    window_seconds: int = 120,
    clock: FakeClock | None = None,
    utc_clock: FakeUtcClock | None = None,
) -> tuple[FastAPI, AppContainer, FakeClock, FakeUtcClock]:
    settings = Settings(
        data_dir=tmp_path,
        admin_password=admin_password,
        login_rate_limit_max_attempts=max_attempts,
        login_rate_limit_window_seconds=window_seconds,
        cookie_secure=False,
    )
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    await run_migrations(db)

    secrets = SecretManager(settings.secret_path)
    mono_clock = clock or FakeClock()
    wall_clock = utc_clock or FakeUtcClock()
    auth_service = AuthService(db, settings, clock=mono_clock, utc_now=wall_clock)
    container = AppContainer(
        settings=settings,
        db=db,
        secrets=secrets,
        auth_service=auth_service,
    )

    app = FastAPI()
    app.state.container = container

    @app.exception_handler(AppError)
    async def handle_app_error(_request: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content=exc.to_dict())

    app.include_router(auth_router)
    app.include_router(system_router)
    return app, container, mono_clock, wall_clock


@pytest.mark.asyncio
async def test_health_public_and_protected_routes_require_auth(tmp_path: Path) -> None:
    app, container, _, _ = await _build_test_app(tmp_path)
    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            health = await client.get("/api/health")
            assert health.status_code == 200
            from app.config import APP_VERSION
            assert health.json() == {
                "status": "ok",
                "version": APP_VERSION,
                "db": "ok",
                "scheduler": "idle",
            }

            protected_calls = [
                ("GET", "/api/auth/me", None),
                ("POST", "/api/auth/logout", None),
                ("GET", "/api/system/config", None),
                ("PUT", "/api/system/config", {"sleep_gate_enabled": True}),
                ("GET", "/api/places", None),
                ("PUT", "/api/rooms/home_living", {"name": "客厅"}),
                ("POST", "/api/map/move-user", {"room_id": "cafe_window"}),
            ]
            for method, path, body in protected_calls:
                resp = await client.request(method, path, json=body)
                assert resp.status_code == 401, f"{method} {path} should return 401, got {resp.status_code}"
                assert resp.json()["error"]["code"] == "ERR_UNAUTHORIZED"

            bad_bearer = await client.get(
                "/api/auth/me",
                headers={"Authorization": "Bearer totally-invalid-token"},
            )
            assert bad_bearer.status_code == 401

            bad_cookie = await client.get(
                "/api/auth/me",
                headers={"Cookie": f"{container.settings.session_cookie_name}=fake-cookie-val"},
            )
            assert bad_cookie.status_code == 401
    finally:
        await container.db.close()


@pytest.mark.asyncio
async def test_login_cookie_bearer_token_shape_and_logout_invalidation(tmp_path: Path) -> None:
    app, container, _, utc_clock = await _build_test_app(tmp_path, admin_password="MySecret!Password")
    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            # 1) Login without issue_token -> 30-day HttpOnly cookie, token=None
            login_cookie_resp = await client.post(
                "/api/auth/login",
                json={
                    "password": "MySecret!Password",
                    "device_name": "desktop-chrome",
                    "device_type": "web",
                    "issue_token": False,
                },
            )
            assert login_cookie_resp.status_code == 200
            data = login_cookie_resp.json()
            assert data["authenticated"] is True
            assert data["device_name"] == "desktop-chrome"
            assert data["device_type"] == "web"
            assert data["token"] is None

            set_cookie = login_cookie_resp.headers.get("set-cookie", "")
            assert f"{container.settings.session_cookie_name}=" in set_cookie
            assert "HttpOnly" in set_cookie
            assert "Max-Age=2592000" in set_cookie
            assert "SameSite=lax" in set_cookie
            assert "Path=/" in set_cookie

            cookie_val = client.cookies.get(container.settings.session_cookie_name)
            assert cookie_val is not None
            assert len(cookie_val) >= 32
            assert _BASE64URL_RE.fullmatch(cookie_val)
            assert not is_pure_hex(cookie_val)

            # Cookie auth works
            me_cookie = await client.get("/api/auth/me")
            assert me_cookie.status_code == 200
            assert me_cookie.json()["device_name"] == "desktop-chrome"

            # 2) Login with issue_token=True -> returns base64url token (non-pure-hex)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as apk_client:
                login_tok_resp = await apk_client.post(
                    "/api/auth/login",
                    json={
                        "password": "MySecret!Password",
                        "device_name": "vivo-apk",
                        "device_type": "android_apk",
                        "issue_token": True,
                    },
                )
                assert login_tok_resp.status_code == 200
                tok_data = login_tok_resp.json()
                raw_token = tok_data["token"]
                assert isinstance(raw_token, str) and len(raw_token) >= 32
                assert _BASE64URL_RE.fullmatch(raw_token)
                assert not is_pure_hex(raw_token)

                # DB stores only sha256 hash, never raw token or plaintext password
                rows = await container.db.fetchall("SELECT token_hash FROM auth_sessions")
                stored_hashes = {r["token_hash"] for r in rows}
                assert raw_token not in stored_hashes
                assert cookie_val not in stored_hashes

                stored_pw_hash = await container.db.get_config(ADMIN_PASSWORD_CONFIG_KEY)
                assert isinstance(stored_pw_hash, str) and stored_pw_hash.startswith("scrypt:")
                assert "MySecret!Password" not in stored_pw_hash

            # Bearer auth works without cookie
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as bearer_client:
                me_bearer = await bearer_client.get(
                    "/api/auth/me",
                    headers={"Authorization": f"Bearer {raw_token}"},
                )
                assert me_bearer.status_code == 200
                assert me_bearer.json()["device_name"] == "vivo-apk"
                assert me_bearer.json()["device_type"] == "android_apk"

                # Logout revokes Bearer token immediately
                logout_resp = await bearer_client.post(
                    "/api/auth/logout",
                    headers={"Authorization": f"Bearer {raw_token}"},
                )
                assert logout_resp.status_code == 200
                assert logout_resp.json() == {"ok": True}

                after_logout = await bearer_client.get(
                    "/api/auth/me",
                    headers={"Authorization": f"Bearer {raw_token}"},
                )
                assert after_logout.status_code == 401

            # Bearer takes priority over Cookie when both are present
            override_resp = await client.get(
                "/api/auth/me",
                headers={"Authorization": "Bearer invalid-overrides-cookie"},
            )
            assert override_resp.status_code == 401

            # Logout via Cookie revokes Cookie session immediately
            cookie_logout = await client.post("/api/auth/logout")
            assert cookie_logout.status_code == 200
            me_after_cookie_logout = await client.get(
                "/api/auth/me",
                headers={"Cookie": f"{container.settings.session_cookie_name}={cookie_val}"},
            )
            assert me_after_cookie_logout.status_code == 401

            # Session expiry test (advance UTC clock > 30 days)
            relogin = await client.post(
                "/api/auth/login",
                json={"password": "MySecret!Password", "issue_token": True},
            )
            assert relogin.status_code == 200
            expiring_token = relogin.json()["token"]
            utc_clock.advance(days=30, seconds=1)
            expired_resp = await client.get(
                "/api/auth/me",
                headers={"Authorization": f"Bearer {expiring_token}"},
            )
            assert expired_resp.status_code == 401
    finally:
        await container.db.close()


@pytest.mark.asyncio
async def test_dev_password_fallback_and_invalid_device_type(tmp_path: Path) -> None:
    app, container, _, _ = await _build_test_app(tmp_path, admin_password="")
    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            bad_dev = await client.post(
                "/api/auth/login",
                json={"password": "rp-town-dev", "device_type": "smart_fridge"},
            )
            assert bad_dev.status_code == 400
            assert bad_dev.json()["error"]["code"] == "ERR_INVALID_DEVICE_TYPE"

            ok_resp = await client.post(
                "/api/auth/login",
                json={"password": "rp-town-dev", "issue_token": True},
            )
            assert ok_resp.status_code == 200
            assert ok_resp.json()["authenticated"] is True
    finally:
        await container.db.close()


@pytest.mark.asyncio
async def test_rate_limit_blocks_even_correct_password_and_recovers_after_window(tmp_path: Path) -> None:
    """M1-02 reverse security verification: once threshold is hit, even the RIGHT password gets 429."""
    app, container, clock, _ = await _build_test_app(
        tmp_path,
        admin_password="RightPassword#2026",
        max_attempts=3,
        window_seconds=120,
    )
    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            ip_a = {"X-Forwarded-For": "203.0.113.10"}
            ip_b = {"X-Forwarded-For": "203.0.113.20"}

            # 3 failed attempts fill the sliding window
            for i in range(3):
                resp = await client.post(
                    "/api/auth/login",
                    json={"password": f"wrong-{i}"},
                    headers=ip_a,
                )
                assert resp.status_code == 401
                assert resp.json()["error"]["code"] == "ERR_INVALID_CREDENTIALS"
                clock.advance(5)

            # Immediately send the CORRECT password from IP A -> MUST be 429!
            blocked_right = await client.post(
                "/api/auth/login",
                json={"password": "RightPassword#2026"},
                headers=ip_a,
            )
            assert blocked_right.status_code == 429
            err = blocked_right.json()["error"]
            assert err["code"] == "ERR_RATE_LIMITED"
            retry_after = err["detail"]["retry_after_seconds"]
            assert isinstance(retry_after, int) and 1 <= retry_after <= 120

            # Different IP B is isolated and can still log in
            other_ip_resp = await client.post(
                "/api/auth/login",
                json={"password": "RightPassword#2026"},
                headers=ip_b,
            )
            assert other_ip_resp.status_code == 200

            # Advance partially (still inside 120s from oldest failure at t=1000) -> STILL 429
            clock.advance(50)  # now t=1065, oldest=1000 -> 55s left
            still_blocked = await client.post(
                "/api/auth/login",
                json={"password": "RightPassword#2026"},
                headers=ip_a,
            )
            assert still_blocked.status_code == 429
            assert still_blocked.json()["error"]["detail"]["retry_after_seconds"] < retry_after

            # Advance past window for oldest failure (t=1120 -> oldest 1000 pruned, count=2 < 3)
            clock.advance(56)  # now t=1121
            recovered = await client.post(
                "/api/auth/login",
                json={"password": "RightPassword#2026", "issue_token": True},
                headers=ip_a,
            )
            assert recovered.status_code == 200
            assert recovered.json()["authenticated"] is True
    finally:
        await container.db.close()


def test_sliding_window_rate_limiter_unit() -> None:
    clock = FakeClock(start=10.0)
    limiter = SlidingWindowRateLimiter(max_attempts=2, window_seconds=60, clock=clock)

    assert limiter.check("1.2.3.4") == (True, 0)
    assert limiter.record_failure("1.2.3.4") == 1
    assert limiter.check("1.2.3.4") == (True, 0)

    clock.advance(10.0)
    assert limiter.record_failure("1.2.3.4") == 2
    allowed, retry = limiter.check("1.2.3.4")
    assert allowed is False
    assert retry == 50

    clock.advance(50.0)
    assert limiter.check("1.2.3.4") == (True, 0)


@pytest.mark.asyncio
async def test_system_config_whitelist_no_secret_leak_and_places_move_user(tmp_path: Path) -> None:
    app, container, _, _ = await _build_test_app(tmp_path, admin_password="ConfigPass!2026")
    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            login_resp = await client.post(
                "/api/auth/login",
                json={"password": "ConfigPass!2026", "issue_token": True},
            )
            assert login_resp.status_code == 200
            headers = {"Authorization": f"Bearer {login_resp.json()['token']}"}

            # Confirm admin_password_hash is stored in DB, yet NEVER exposed via GET /api/system/config
            db_hash = await container.db.get_config(ADMIN_PASSWORD_CONFIG_KEY)
            assert isinstance(db_hash, str) and db_hash.startswith("scrypt:")

            cfg_resp = await client.get("/api/system/config", headers=headers)
            assert cfg_resp.status_code == 200
            cfg = cfg_resp.json()
            assert set(cfg.keys()) == set(PUBLIC_CONFIG_KEYS)
            assert ADMIN_PASSWORD_CONFIG_KEY not in cfg
            assert db_hash not in cfg_resp.text

            # Reject updating admin_password_hash or unknown keys
            hack_resp = await client.put(
                "/api/system/config",
                json={ADMIN_PASSWORD_CONFIG_KEY: "scrypt:fake"},
                headers=headers,
            )
            assert hack_resp.status_code == 400
            assert hack_resp.json()["error"]["code"] == "ERR_INVALID_CONFIG"
            assert await container.db.get_config(ADMIN_PASSWORD_CONFIG_KEY) == db_hash

            # Reject invalid types/ranges atomically (no partial writes)
            bad_update = await client.put(
                "/api/system/config",
                json={"sleep_gate_enabled": True, "history_max_turns": True},  # bool is not valid int
                headers=headers,
            )
            assert bad_update.status_code == 400
            assert await container.db.get_config("sleep_gate_enabled") is False

            bad_tz = await client.put(
                "/api/system/config",
                json={"system_timezone": "Mars/Olympus_Mons"},
                headers=headers,
            )
            assert bad_tz.status_code == 400

            # Valid update persists and preserves raw whitespace in user_persona.description & town_world_prompt
            raw_desc = "  喜欢傍晚在咖啡馆看书。\n带一点温和的幽默感。  "
            raw_world = "\n海边轻风小镇，节奏舒缓。  "
            upd_resp = await client.put(
                "/api/system/config",
                json={
                    "system_timezone": "Asia/Tokyo",
                    "user_persona": {"name": "林阳", "description": raw_desc},
                    "town_world_prompt": raw_world,
                    "history_max_turns": 30,
                    "sleep_gate_enabled": True,
                },
                headers=headers,
            )
            assert upd_resp.status_code == 200
            updated_cfg = upd_resp.json()
            assert updated_cfg["system_timezone"] == "Asia/Tokyo"
            assert updated_cfg["user_persona"] == {"name": "林阳", "description": raw_desc}
            assert updated_cfg["town_world_prompt"] == raw_world
            assert updated_cfg["history_max_turns"] == 30
            assert updated_cfg["sleep_gate_enabled"] is True
            assert ADMIN_PASSWORD_CONFIG_KEY not in updated_cfg

            # GET /api/places returns 4 places, 12 rooms, and current user_room_id
            places_resp = await client.get("/api/places", headers=headers)
            assert places_resp.status_code == 200
            places_payload = places_resp.json()
            assert places_payload["user_room_id"] == "home_living"
            place_ids = {p["id"] for p in places_payload["places"]}
            assert place_ids == {"home", "cafe", "park", "bookstore"}
            total_rooms = sum(len(p["rooms"]) for p in places_payload["places"])
            assert total_rooms == 12

            # PUT /api/rooms/{room_id} updates room name & description
            room_desc = "  午后阳光洒在窗台与木桌上。 "
            room_upd = await client.put(
                "/api/rooms/cafe_window",
                json={"name": "阳光窗边卡座", "description": room_desc},
                headers=headers,
            )
            assert room_upd.status_code == 200
            assert room_upd.json()["name"] == "阳光窗边卡座"
            assert room_upd.json()["description"] == room_desc

            missing_room = await client.put(
                "/api/rooms/no_such_room",
                json={"name": "不存在"},
                headers=headers,
            )
            assert missing_room.status_code == 404

            # POST /api/map/move-user validates room and persists user_room_id
            move_resp = await client.post(
                "/api/map/move-user",
                json={"room_id": "cafe_window"},
                headers=headers,
            )
            assert move_resp.status_code == 200
            move_data = move_resp.json()
            assert move_data["user_room_id"] == "cafe_window"
            assert move_data["room"]["id"] == "cafe_window"
            assert move_data["room"]["name"] == "阳光窗边卡座"
            assert move_data["place"]["id"] == "cafe"

            # Verify persisted across both endpoints
            assert (await client.get("/api/system/config", headers=headers)).json()["user_room_id"] == "cafe_window"
            assert (await client.get("/api/places", headers=headers)).json()["user_room_id"] == "cafe_window"

            # Invalid room rejected with 404
            bad_move = await client.post(
                "/api/map/move-user",
                json={"room_id": "ghost_room"},
                headers=headers,
            )
            assert bad_move.status_code == 404
            assert bad_move.json()["error"]["code"] == "ERR_ROOM_NOT_FOUND"
    finally:
        await container.db.close()
