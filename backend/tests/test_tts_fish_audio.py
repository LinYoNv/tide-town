"""Comprehensive tests for M4-Step1 Fish Audio TTS engine, cache, LRU & REST API (M4-01, M4-02, M4-03)."""

from __future__ import annotations

import hashlib
import json
import os
import threading
from contextlib import asynccontextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, AsyncIterator, Callable

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

from app.api import auth as auth_api
from app.api import characters as characters_api
from app.api import tts as tts_api
from app.auth.service import AuthService
from app.config import AppError, Settings
from app.db.crypto import ENC_PREFIX, SecretManager
from app.db.database import Database, utc_now_iso
from app.db.migrations import run_migrations
from app.runtime import AppContainer
from app.tts.base import TTSProvider, TTSRequest, TTSResult, adapt_tags
from app.tts.cache import TTSCacheService
from app.tts.fish_audio import FishAudioTTSProvider

TEST_PASSWORD = "TTSTestPassword!2026"


# ---------------------------------------------------------------------------
# Ephemeral real local HTTP mock server for Fish Audio (/v1/tts)
# ---------------------------------------------------------------------------


class _LocalFishMockServer:
    """Real TCP HTTP server mimicking Fish Audio POST /v1/tts (zero in-process stubs)."""

    def __init__(self, handler_fn: Callable[[dict[str, Any], dict[str, str]], tuple[int, bytes, dict[str, str]]]) -> None:
        self._handler_fn = handler_fn
        self.requests: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        outer = self

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(length) if length > 0 else b"{}"
                payload = json.loads(raw_body.decode("utf-8"))
                hdrs = {k.lower(): v for k, v in self.headers.items()}
                with outer._lock:
                    outer.requests.append({"path": self.path, "headers": hdrs, "body": payload})
                status, body, resp_headers = outer._handler_fn(payload, hdrs)
                self.send_response(status)
                for hk, hv in resp_headers.items():
                    self.send_header(hk, hv)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if body:
                    self.wfile.write(body)

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        self._httpd = HTTPServer(("127.0.0.1", 0), _Handler)
        self.port = self._httpd.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def __enter__(self) -> _LocalFishMockServer:
        self._thread.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=3.0)


# ---------------------------------------------------------------------------
# Test app & DB helpers
# ---------------------------------------------------------------------------


def _build_tts_test_app(
    tmp_path: Path,
    *,
    provider_factory: Callable[[dict[str, Any]], TTSProvider] | None = None,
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

        app.state.container = AppContainer(
            settings=cfg,
            db=db,
            secrets=secrets,
            auth_service=auth_service,
        )
        if provider_factory is not None:
            app.state.tts_service = TTSCacheService(
                db=db,
                settings=cfg,
                secrets=secrets,
                provider_factory=provider_factory,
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
    app.include_router(characters_api.router)
    app.include_router(tts_api.router)
    return app


def _login(client: TestClient) -> dict[str, str]:
    resp = client.post(
        "/api/auth/login",
        json={"password": TEST_PASSWORD, "device_name": "pytest-tts", "issue_token": True},
    )
    assert resp.status_code == 200, resp.text
    token = resp.json()["token"]
    assert isinstance(token, str) and token
    return {"Authorization": f"Bearer {token}"}


def _run_on_client_loop(client: TestClient, coro_fn: Callable[[], Any]) -> Any:
    """Execute an async helper on TestClient's active portal event loop (aiosqlite-safe)."""
    assert client.portal is not None
    return client.portal.call(coro_fn)


def _insert_timeline_message(
    client: TestClient,
    app: FastAPI,
    *,
    sender_id: str,
    content: str,
    sender_type: str = "character",
    channel: str = "phone",
) -> int:
    container: AppContainer = app.state.container

    async def _do() -> int:
        now = utc_now_iso()
        async with container.db.write_transaction() as conn:
            seq = await container.db.next_timeline_seq(conn)
            cur = await conn.execute(
                """
                INSERT INTO timeline_messages (
                  seq, channel, room_key, room_id, sender_type, sender_id,
                  visible_char_ids_json, content, created_at
                )
                VALUES (?, ?, ?, NULL, ?, ?, ?, ?, ?)
                """,
                (
                    seq,
                    channel,
                    f"phone:dm:{sender_id}",
                    sender_type,
                    sender_id,
                    json.dumps([sender_id]),
                    content,
                    now,
                ),
            )
            return int(cur.lastrowid)

    return int(_run_on_client_loop(client, _do))


def _get_message_audio_asset_id(client: TestClient, app: FastAPI, message_id: int) -> str | None:
    container: AppContainer = app.state.container

    async def _do() -> str | None:
        row = await container.db.fetchone(
            "SELECT audio_asset_id FROM timeline_messages WHERE id = ?",
            (message_id,),
        )
        assert row is not None
        return row["audio_asset_id"]

    return _run_on_client_loop(client, _do)


def _count_audio_assets(client: TestClient, app: FastAPI) -> int:
    container: AppContainer = app.state.container

    async def _do() -> int:
        row = await container.db.fetchone("SELECT COUNT(*) AS c FROM audio_assets")
        assert row is not None
        return int(row["c"])

    return int(_run_on_client_loop(client, _do))


# ---------------------------------------------------------------------------
# 1. Auth & Encrypted Config Tests
# ---------------------------------------------------------------------------


def test_tts_routes_require_auth(tmp_path: Path) -> None:
    app = _build_tts_test_app(tmp_path)
    with TestClient(app) as client:
        assert client.get("/api/tts/config").status_code == 401
        assert client.put("/api/tts/config", json={"enabled": True}).status_code == 401
        assert client.post("/api/tts/synthesize", json={"text": "你好"}).status_code == 401
        assert client.get("/api/audio/aud_nonexistent123").status_code == 401
        assert client.delete("/api/audio/cache").status_code == 401


def test_config_api_key_encryption_and_redaction(tmp_path: Path) -> None:
    app = _build_tts_test_app(tmp_path)
    secret_key = "sk-fish-secret-test-9988"

    with TestClient(app) as client:
        headers = _login(client)

        r0 = client.get("/api/tts/config", headers=headers)
        assert r0.status_code == 200
        d0 = r0.json()
        assert d0["enabled"] is True
        assert d0["tts_enabled"] is True
        assert d0["has_api_key"] is False
        assert d0["key_hint"] is None
        assert d0["auto_voice_in_phone"] is False
        assert d0["auto_voice_autonomous"] is False
        assert d0["audio_cache_max_bytes"] == 500 * 1024 * 1024

        # Save encrypted API key + settings
        r1 = client.put(
            "/api/tts/config",
            headers=headers,
            json={
                "api_key": secret_key,
                "model_id": "s2.1-pro",
                "format": "ogg",
                "speed": 1.15,
                "volume": -1.5,
                "auto_voice_in_phone": True,
                "auto_voice_autonomous": False,
            },
        )
        assert r1.status_code == 200, r1.text
        d1 = r1.json()
        assert d1["has_api_key"] is True
        assert d1["key_hint"] == "****9988"
        assert secret_key not in r1.text
        assert "api_key" not in d1
        assert "api_key_enc" not in d1
        assert d1["speed"] == pytest.approx(1.15)
        assert d1["volume"] == pytest.approx(-1.5)

        # Verify SQLite stores enc:v1: ciphertext and zero plaintext on disk
        container: AppContainer = app.state.container
        raw_cfg = _run_on_client_loop(client, lambda: container.db.get_config("tts_config"))
        assert isinstance(raw_cfg, dict)
        assert raw_cfg["api_key_enc"].startswith(ENC_PREFIX)
        assert "api_key" not in raw_cfg
        assert container.secrets.decrypt(raw_cfg["api_key_enc"]) == secret_key

        db_bytes = container.settings.db_path.read_bytes()
        wal_path = Path(f"{container.settings.db_path}-wal")
        if wal_path.exists():
            db_bytes += wal_path.read_bytes()
        assert secret_key.encode("utf-8") not in db_bytes

        # Updating non-key fields without api_key preserves saved encrypted key
        r2 = client.put("/api/tts/config", headers=headers, json={"speed": 1.25})
        assert r2.status_code == 200
        assert r2.json()["has_api_key"] is True
        assert r2.json()["key_hint"] == "****9988"
        assert r2.json()["speed"] == pytest.approx(1.25)

        # Explicit clear_api_key clears it
        r3 = client.put("/api/tts/config", headers=headers, json={"clear_api_key": True})
        assert r3.status_code == 200
        assert r3.json()["has_api_key"] is False
        assert r3.json()["key_hint"] is None

        # Validation rejects invalid inputs
        assert client.put("/api/tts/config", headers=headers, json={"base_url": "ftp://bad"}).status_code == 400
        assert client.put("/api/tts/config", headers=headers, json={"format": "exe"}).status_code == 400
        assert client.put("/api/tts/config", headers=headers, json={"speed": 9.9}).status_code == 400
        assert client.put("/api/tts/config", headers=headers, json={"volume": 50.0}).status_code == 400


# ---------------------------------------------------------------------------
# 2. M4-01: Distinct character voices, content-hash cache hit (0 external calls),
#    private/no-cache + SHA-256 ETag + 304, and path traversal defense
# ---------------------------------------------------------------------------


def test_m4_01_multi_character_voices_cache_hit_and_http_headers(tmp_path: Path) -> None:
    def _fish_handler(payload: dict[str, Any], hdrs: dict[str, str]) -> tuple[int, bytes, dict[str, str]]:
        ref = payload.get("reference_id") or "default"
        text = payload.get("text", "")
        # Distinct deterministic bytes per voice + text
        audio = f"OggS-AUDIO[{ref}]::{text}".encode("utf-8")
        return 200, audio, {"Content-Type": "audio/ogg"}

    app = _build_tts_test_app(tmp_path)
    with _LocalFishMockServer(_fish_handler) as mock_fish, TestClient(app) as client:
        headers = _login(client)

        cfg_resp = client.put(
            "/api/tts/config",
            headers=headers,
            json={
                "enabled": True,
                "base_url": mock_fish.base_url,
                "api_key": "sk-fish-live-4321",
                "model_id": "s2.1-pro",
                "format": "ogg",
                "speed": 1.0,
                "volume": 0.0,
            },
        )
        assert cfg_resp.status_code == 200

        # Create Character A & B with distinct tts_voice_id
        char_a = client.post(
            "/api/characters",
            headers=headers,
            json={
                "id": "char_a",
                "name": "小满",
                "persona_text": "温柔的室友小满",
                "tts_provider": "fish_audio",
                "tts_voice_id": "voice_aaa_111111111111111111111111",
            },
        )
        assert char_a.status_code == 201, char_a.text

        char_b = client.post(
            "/api/characters",
            headers=headers,
            json={
                "id": "char_b",
                "name": "清秋",
                "persona_text": "活泼的室友清秋",
                "tts_provider": "fish_audio",
                "tts_voice_id": "voice_bbb_222222222222222222222222",
            },
        )
        assert char_b.status_code == 201, char_b.text

        # Both say the EXACT same line — different voices MUST yield different assets & upstream calls
        shared_text = "今天下午去咖啡馆喝拿铁吧！"
        msg_a_id = _insert_timeline_message(client, app, sender_id="char_a", content=shared_text)
        msg_b_id = _insert_timeline_message(client, app, sender_id="char_b", content=shared_text)

        # 1) Synthesize A -> 1st external call with voice A
        res_a1 = client.post("/api/tts/synthesize", headers=headers, json={"message_id": msg_a_id})
        assert res_a1.status_code == 200, res_a1.text
        body_a1 = res_a1.json()
        assert body_a1["cached"] is False
        assert body_a1["format"] == "ogg"
        assert body_a1["audio_url"] == f"/api/audio/{body_a1['asset_id']}"
        assert len(mock_fish.requests) == 1
        assert mock_fish.requests[0]["path"] == "/v1/tts"
        assert mock_fish.requests[0]["headers"]["authorization"] == "Bearer sk-fish-live-4321"
        assert mock_fish.requests[0]["headers"]["model"] == "s2.1-pro"
        assert mock_fish.requests[0]["body"]["reference_id"] == "voice_aaa_111111111111111111111111"
        assert mock_fish.requests[0]["body"]["format"] == "opus"
        assert _get_message_audio_asset_id(client, app, msg_a_id) == body_a1["asset_id"]

        # 2) Synthesize B -> 2nd external call with voice B
        res_b1 = client.post("/api/tts/synthesize", headers=headers, json={"message_id": msg_b_id})
        assert res_b1.status_code == 200, res_b1.text
        body_b1 = res_b1.json()
        assert body_b1["cached"] is False
        assert body_b1["asset_id"] != body_a1["asset_id"]
        assert len(mock_fish.requests) == 2
        assert mock_fish.requests[1]["body"]["reference_id"] == "voice_bbb_222222222222222222222222"
        assert _get_message_audio_asset_id(client, app, msg_b_id) == body_b1["asset_id"]

        # 3) Second synthesis of A -> cache HIT, 0 additional external requests!
        res_a2 = client.post("/api/tts/synthesize", headers=headers, json={"message_id": msg_a_id})
        assert res_a2.status_code == 200
        body_a2 = res_a2.json()
        assert body_a2["cached"] is True
        assert body_a2["asset_id"] == body_a1["asset_id"]
        assert len(mock_fish.requests) == 2  # Strictly 0 external requests on cache hit

        # 4) GET /api/audio/{asset_id} returns private, no-cache + SHA-256 ETag + 304 on If-None-Match
        audio_resp = client.get(body_a1["audio_url"], headers=headers)
        assert audio_resp.status_code == 200
        assert audio_resp.headers["content-type"].startswith("audio/ogg")
        assert audio_resp.headers["cache-control"] == "private, no-cache"
        expected_etag = f'"{hashlib.sha256(audio_resp.content).hexdigest()}"'
        assert audio_resp.headers["etag"] == expected_etag
        assert b"voice_aaa_111111111111111111111111" in audio_resp.content

        not_mod = client.get(
            body_a1["audio_url"],
            headers={**headers, "If-None-Match": expected_etag},
        )
        assert not_mod.status_code == 304
        assert not_mod.content == b""
        assert not_mod.headers["cache-control"] == "private, no-cache"
        assert not_mod.headers["etag"] == expected_etag

        weak_not_mod = client.get(
            body_a1["audio_url"],
            headers={**headers, "If-None-Match": f"W/{expected_etag}"},
        )
        assert weak_not_mod.status_code == 304

        mismatch = client.get(
            body_a1["audio_url"],
            headers={**headers, "If-None-Match": '"different-etag"'},
        )
        assert mismatch.status_code == 200
        assert mismatch.content == audio_resp.content

        # 5) Path traversal defense on GET /api/audio/{asset_id}
        for bad_id in ("..%2Fapp.secret", "..%5Capp.secret", "bad.id.ogg", "a"):
            bad_resp = client.get(f"/api/audio/{bad_id}", headers=headers)
            assert bad_resp.status_code in (400, 404)
            assert bad_resp.status_code != 200


# ---------------------------------------------------------------------------
# 3. M4-02: Anti-duplicate-billing retry policy & atomic write integrity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("gateway_code", [502, 504])
def test_m4_02_strict_zero_retry_on_502_and_504(tmp_path: Path, gateway_code: int) -> None:
    def _fish_gateway_error(_payload: dict[str, Any], _hdrs: dict[str, str]) -> tuple[int, bytes, dict[str, str]]:
        return gateway_code, f"gateway error {gateway_code}".encode("utf-8"), {"Content-Type": "text/plain"}

    app = _build_tts_test_app(tmp_path)
    with _LocalFishMockServer(_fish_gateway_error) as mock_fish, TestClient(app) as client:
        headers = _login(client)
        client.put(
            "/api/tts/config",
            headers=headers,
            json={"base_url": mock_fish.base_url, "api_key": "sk-fish-gw-test"},
        )

        resp = client.post(
            "/api/tts/synthesize",
            headers=headers,
            json={"text": "测试网关错误防重复计费"},
        )
        assert resp.status_code == 502
        # Iron rule: request count MUST be strictly == 1 (ZERO retries!)
        assert len(mock_fish.requests) == 1
        err = resp.json()["error"]
        assert err["code"] == "ERR_TTS_UPSTREAM_GATEWAY"
        assert err["detail"]["upstream_status"] == gateway_code
        assert err["detail"]["attempts"] == 1
        assert err["detail"]["retried"] is False

        # Zero corrupt files left on disk & zero DB rows
        container: AppContainer = app.state.container
        assert list(container.settings.audio_dir.iterdir()) == []
        assert _count_audio_assets(client, app) == 0


@pytest.mark.asyncio
async def test_m4_02_retry_before_first_byte_on_429_500_503_and_connect_error() -> None:
    # A) 429 -> 429 -> 200 retries with exponential backoff [0.5, 1.0]
    calls_429 = 0
    sleeps_429: list[float] = []

    async def _sleep_record(d: float) -> None:
        sleeps_429.append(d)

    def _handler_429(request: httpx.Request) -> httpx.Response:
        nonlocal calls_429
        calls_429 += 1
        if calls_429 <= 2:
            return httpx.Response(429, text="rate limited")
        return httpx.Response(200, content=b"OggS-recovered-after-429")

    provider_429 = FishAudioTTSProvider(
        api_key="sk-test-retry",
        transport=httpx.MockTransport(_handler_429),
        sleep_fn=_sleep_record,
        backoff_base_seconds=0.5,
    )
    res_429 = await provider_429.synthesize(TTSRequest(text="重试成功"))
    assert calls_429 == 3
    assert res_429.attempts == 3
    assert res_429.audio_bytes == b"OggS-recovered-after-429"
    assert sleeps_429 == [pytest.approx(0.5), pytest.approx(1.0)]

    # B) 500 -> 503 -> 200 succeeds on 3rd attempt
    calls_5xx = 0

    def _handler_5xx(request: httpx.Request) -> httpx.Response:
        nonlocal calls_5xx
        calls_5xx += 1
        if calls_5xx == 1:
            return httpx.Response(500, text="internal error")
        if calls_5xx == 2:
            return httpx.Response(503, text="service unavailable")
        return httpx.Response(200, content=b"OggS-recovered-after-5xx")

    provider_5xx = FishAudioTTSProvider(
        api_key="sk-test-retry",
        transport=httpx.MockTransport(_handler_5xx),
        sleep_fn=_sleep_record,
        backoff_base_seconds=0.0,
    )
    res_5xx = await provider_5xx.synthesize(TTSRequest(text="500与503重试"))
    assert calls_5xx == 3
    assert res_5xx.attempts == 3

    # C) Persistent 429 caps strictly at 2 retries (3 total attempts)
    calls_cap = 0

    def _handler_cap(request: httpx.Request) -> httpx.Response:
        nonlocal calls_cap
        calls_cap += 1
        return httpx.Response(429, text="still limited")

    provider_cap = FishAudioTTSProvider(
        api_key="sk-test-retry",
        transport=httpx.MockTransport(_handler_cap),
        sleep_fn=_sleep_record,
        backoff_base_seconds=0.0,
    )
    with pytest.raises(AppError) as exc_info:
        await provider_cap.synthesize(TTSRequest(text="一直429"))
    assert calls_cap == 3
    assert exc_info.value.detail["attempts"] == 3

    # D) ConnectError before first byte retries up to 2 times and succeeds
    calls_conn = 0

    def _handler_conn(request: httpx.Request) -> httpx.Response:
        nonlocal calls_conn
        calls_conn += 1
        if calls_conn <= 2:
            raise httpx.ConnectError("connection refused")
        return httpx.Response(200, content=b"OggS-recovered-after-connect")

    provider_conn = FishAudioTTSProvider(
        api_key="sk-test-retry",
        transport=httpx.MockTransport(_handler_conn),
        sleep_fn=_sleep_record,
        backoff_base_seconds=0.0,
    )
    res_conn = await provider_conn.synthesize(TTSRequest(text="连接重试"))
    assert calls_conn == 3
    assert res_conn.audio_bytes == b"OggS-recovered-after-connect"

    # E) Error AFTER receiving first byte MUST NOT retry (strictly 1 attempt)
    calls_midstream = 0

    class _FailAfterFirstChunkStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b"OggS-partial-first-byte"
            raise httpx.ConnectError("connection dropped mid-stream")

    def _handler_midstream(request: httpx.Request) -> httpx.Response:
        nonlocal calls_midstream
        calls_midstream += 1
        return httpx.Response(200, stream=_FailAfterFirstChunkStream())

    provider_mid = FishAudioTTSProvider(
        api_key="sk-test-retry",
        transport=httpx.MockTransport(_handler_midstream),
        sleep_fn=_sleep_record,
        backoff_base_seconds=0.0,
    )
    with pytest.raises(AppError) as mid_exc:
        await provider_mid.synthesize(TTSRequest(text="首字节后中断"))
    assert calls_midstream == 1
    assert mid_exc.value.detail["received_first_byte"] is True


def test_m4_02_empty_audio_and_atomic_write_failure_leave_no_zero_byte_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Sub-case 1: Upstream returns empty 0-byte body -> rejected, 0 files left
    def _empty_handler(_payload: dict[str, Any], _hdrs: dict[str, str]) -> tuple[int, bytes, dict[str, str]]:
        return 200, b"", {"Content-Type": "audio/ogg"}

    app = _build_tts_test_app(tmp_path)
    with _LocalFishMockServer(_empty_handler) as mock_fish, TestClient(app) as client:
        headers = _login(client)
        client.put(
            "/api/tts/config",
            headers=headers,
            json={"base_url": mock_fish.base_url, "api_key": "sk-fish-empty-test"},
        )
        resp = client.post("/api/tts/synthesize", headers=headers, json={"text": "空音频校验"})
        assert resp.status_code == 502
        assert resp.json()["error"]["code"] == "ERR_TTS_EMPTY_AUDIO"
        assert len(mock_fish.requests) == 1
        container: AppContainer = app.state.container
        assert list(container.settings.audio_dir.iterdir()) == []

    # Sub-case 2: Disk failure during atomic_write_bytes -> zero 0-byte or .tmp files left
    def _ok_handler(_payload: dict[str, Any], _hdrs: dict[str, str]) -> tuple[int, bytes, dict[str, str]]:
        return 200, b"OggS-valid-bytes-12345", {"Content-Type": "audio/ogg"}

    app2 = _build_tts_test_app(tmp_path / "diskfail")
    with _LocalFishMockServer(_ok_handler) as mock_fish2, TestClient(app2) as client2:
        headers2 = _login(client2)
        client2.put(
            "/api/tts/config",
            headers=headers2,
            json={"base_url": mock_fish2.base_url, "api_key": "sk-fish-disk-test"},
        )
        client2.post(
            "/api/characters",
            headers=headers2,
            json={"id": "char_a", "name": "小满", "persona_text": "测试角色", "tts_voice_id": "voice_disk_test"},
        )
        msg_id = _insert_timeline_message(client2, app2, sender_id="char_a", content="磁盘失败原子性校验")

        def _failing_replace(src: Any, dst: Any) -> None:
            raise OSError("Simulated ENOSPC during os.replace")

        monkeypatch.setattr(os, "replace", _failing_replace)
        resp2 = client2.post("/api/tts/synthesize", headers=headers2, json={"message_id": msg_id})
        assert resp2.status_code == 500
        assert resp2.json()["error"]["code"] == "ERR_TTS_STORAGE_FAILED"

        container2: AppContainer = app2.state.container
        # Zero files (no target file, no 0-byte file, no stray .tmp file)
        assert list(container2.settings.audio_dir.iterdir()) == []
        assert _count_audio_assets(client2, app2) == 0
        assert _get_message_audio_asset_id(client2, app2, msg_id) is None


# ---------------------------------------------------------------------------
# 4. M4-03: adapt_tags code protection, supply/policy decoupling,
#    LRU eviction & clear_all_cache FK ON DELETE SET NULL + 404
# ---------------------------------------------------------------------------


def test_m4_03_adapt_tags_s2_models_and_code_protection() -> None:
    sample = (
        "  (whispering) 晚安呀，行内代码 `(keep)` 和双反引号 `` `(keep)` (sigh) `` 别动！\n"
        "```python\n"
        "# (whispering) in fenced block\n"
        'val = "(laughing)"\n'
        "```\n"
        "外面还有 (laughing) 和 (soft tone) 以及 fn(whispering) 与 (a) 列表项。(sigh)  "
    )

    for s2_model in ("s2.1-pro", "s2-pro", "s2", "S2.1-PRO", "drama-3", "DRAMA-3"):
        adapted = adapt_tags(sample, s2_model)
        # Preserves leading/trailing spaces (no strip())
        assert adapted.startswith("  [whispering] 晚安呀")
        assert adapted.endswith("[sigh]  ")
        # Plain text tags converted
        assert "[laughing]" in adapted
        assert "[soft tone]" in adapted
        # Inline & double-backtick code spans strictly preserved
        assert "`(keep)`" in adapted
        assert "`` `(keep)` (sigh) ``" in adapted
        # Fenced code block strictly preserved
        assert "# (whispering) in fenced block" in adapted
        assert 'val = "(laughing)"' in adapted
        # Function calls and single-letter markers not mangled
        assert "fn(whispering)" in adapted
        assert "(a)" in adapted

    # Tilde fenced block also strictly preserved
    tilde_sample = "(whispering) 前\n~~~\n(keep)\n~~~\n(sigh) 后"
    assert adapt_tags(tilde_sample, "s2.1-pro") == "[whispering] 前\n~~~\n(keep)\n~~~\n[sigh] 后"

    # Models without bracket emotion tag support keep original text completely unchanged
    for legacy_model in ("speech-1.6", "s1"):
        assert adapt_tags(sample, legacy_model) == sample


def test_m4_03_supply_and_auto_policy_decoupling_plus_end_to_end_adapt_tags(tmp_path: Path) -> None:
    def _fish_echo(payload: dict[str, Any], _hdrs: dict[str, str]) -> tuple[int, bytes, dict[str, str]]:
        return 200, f"AUDIO::{payload['text']}".encode("utf-8"), {"Content-Type": "audio/ogg"}

    app = _build_tts_test_app(tmp_path)
    with _LocalFishMockServer(_fish_echo) as mock_fish, TestClient(app) as client:
        headers = _login(client)
        # Enable supply, explicitly DISABLE both auto-voice policies
        r_cfg = client.put(
            "/api/tts/config",
            headers=headers,
            json={
                "enabled": True,
                "base_url": mock_fish.base_url,
                "api_key": "sk-fish-decouple-key",
                "model_id": "s2.1-pro",
                "auto_voice_in_phone": False,
                "auto_voice_autonomous": False,
            },
        )
        assert r_cfg.status_code == 200
        cfg_data = r_cfg.json()
        assert cfg_data["enabled"] is True
        assert cfg_data["auto_voice_in_phone"] is False
        assert cfg_data["auto_voice_autonomous"] is False

        svc: TTSCacheService = app.state.tts_service
        assert _run_on_client_loop(client, lambda: svc.should_auto_voice(channel="phone")) is False
        assert _run_on_client_loop(client, lambda: svc.should_auto_voice(channel="phone", autonomous=True)) is False

        # Manual on-demand synthesis MUST STILL WORK even with auto-voice policies OFF
        raw_text = "(whispering) 小声告诉你，代码 `(keep)` 不要改哦"
        res = client.post("/api/tts/synthesize", headers=headers, json={"text": raw_text})
        assert res.status_code == 200, res.text
        assert len(mock_fish.requests) == 1
        assert mock_fish.requests[0]["body"]["text"] == "[whispering] 小声告诉你，代码 `(keep)` 不要改哦"

        audio = client.get(res.json()["audio_url"], headers=headers)
        assert audio.status_code == 200

        # Turning ON auto_voice_in_phone flips only phone policy
        client.put("/api/tts/config", headers=headers, json={"auto_voice_in_phone": True})
        assert _run_on_client_loop(client, lambda: svc.should_auto_voice(channel="phone")) is True
        assert _run_on_client_loop(client, lambda: svc.should_auto_voice(channel="in_person")) is False
        assert _run_on_client_loop(client, lambda: svc.should_auto_voice(channel="phone", autonomous=True)) is False

        # Turning OFF supply switch blocks both auto-voice and manual synthesis
        client.put("/api/tts/config", headers=headers, json={"enabled": False})
        assert _run_on_client_loop(client, lambda: svc.should_auto_voice(channel="phone")) is False
        disabled_res = client.post("/api/tts/synthesize", headers=headers, json={"text": "已禁用供给"})
        assert disabled_res.status_code == 400
        assert disabled_res.json()["error"]["code"] == "ERR_TTS_DISABLED"


def test_m4_03_lru_eviction_and_clear_cache_fk_set_null_and_404(tmp_path: Path) -> None:
    def _fixed_size_fish(payload: dict[str, Any], _hdrs: dict[str, str]) -> tuple[int, bytes, dict[str, str]]:
        tag = payload["text"].encode("utf-8")
        # Pad deterministically to exactly 1000 bytes
        pad = b"X" * max(0, 1000 - len(tag))
        return 200, (tag + pad)[:1000], {"Content-Type": "audio/ogg"}

    app = _build_tts_test_app(tmp_path)
    with _LocalFishMockServer(_fixed_size_fish) as mock_fish, TestClient(app) as client:
        headers = _login(client)
        r_cfg = client.put(
            "/api/tts/config",
            headers=headers,
            json={
                "enabled": True,
                "base_url": mock_fish.base_url,
                "api_key": "sk-fish-lru-key",
                "model_id": "s2.1-pro",
                "format": "ogg",
                "audio_cache_max_bytes": 2500,  # Fits at most 2 assets of 1000 bytes
            },
        )
        assert r_cfg.status_code == 200
        assert r_cfg.json()["audio_cache_max_bytes"] == 2500

        client.post(
            "/api/characters",
            headers=headers,
            json={"id": "char_a", "name": "小满", "persona_text": "LRU 测试角色", "tts_voice_id": "voice_lru"},
        )
        msg1 = _insert_timeline_message(client, app, sender_id="char_a", content="第一句音频消息")
        msg2 = _insert_timeline_message(client, app, sender_id="char_a", content="第二句音频消息")
        msg3 = _insert_timeline_message(client, app, sender_id="char_a", content="第三句音频消息")

        a1 = client.post("/api/tts/synthesize", headers=headers, json={"message_id": msg1}).json()
        a2 = client.post("/api/tts/synthesize", headers=headers, json={"message_id": msg2}).json()
        assert a1["byte_size"] == 1000
        assert a2["byte_size"] == 1000

        # Access a1 so a2 becomes the LEAST recently accessed asset!
        r_touch = client.get(a1["audio_url"], headers=headers)
        assert r_touch.status_code == 200
        etag_a1 = r_touch.headers["etag"]

        # Synthesizing a3 pushes total to 3000 > 2500 -> LRU MUST evict a2, keeping a1 & a3
        a3 = client.post("/api/tts/synthesize", headers=headers, json={"message_id": msg3}).json()
        assert a3["byte_size"] == 1000

        container: AppContainer = app.state.container
        # Verify a2 evicted from DB, FK ON DELETE SET NULL cleared msg2.audio_asset_id, file deleted, GET returns 404
        assert _get_message_audio_asset_id(client, app, msg2) is None
        assert _get_message_audio_asset_id(client, app, msg1) == a1["asset_id"]
        assert _get_message_audio_asset_id(client, app, msg3) == a3["asset_id"]
        assert not (container.settings.audio_dir / f"{a2['asset_id']}.ogg").exists()
        assert (container.settings.audio_dir / f"{a1['asset_id']}.ogg").is_file()
        assert (container.settings.audio_dir / f"{a3['asset_id']}.ogg").is_file()
        assert client.get(a2["audio_url"], headers=headers).status_code == 404
        assert client.get(a1["audio_url"], headers=headers).status_code == 200
        assert client.get(a3["audio_url"], headers=headers).status_code == 200

        stats = client.get("/api/tts/config", headers=headers).json()
        assert stats["cache_asset_count"] == 2
        assert stats["cache_used_bytes"] == 2000

        # Clear entire cache via DELETE /api/audio/cache
        cleared = client.delete("/api/audio/cache", headers=headers)
        assert cleared.status_code == 200
        assert cleared.json() == {"cleared": True, "deleted_count": 2, "freed_bytes": 2000}

        # Verify all FK references nulled, all disk files gone, and old ETag / no-store both return 404
        assert _get_message_audio_asset_id(client, app, msg1) is None
        assert _get_message_audio_asset_id(client, app, msg2) is None
        assert _get_message_audio_asset_id(client, app, msg3) is None
        assert list(container.settings.audio_dir.iterdir()) == []
        assert client.get(a1["audio_url"], headers=headers).status_code == 404
        assert (
            client.get(
                a1["audio_url"],
                headers={**headers, "If-None-Match": etag_a1, "Cache-Control": "no-store"},
            ).status_code
            == 404
        )
        assert client.get(a3["audio_url"], headers=headers).status_code == 404

        stats_after = client.get("/api/tts/config", headers=headers).json()
        assert stats_after["cache_asset_count"] == 0
        assert stats_after["cache_used_bytes"] == 0


@pytest.mark.asyncio
async def test_tts_cache_service_provider_factory_signature_and_standalone_limit(tmp_path: Path) -> None:
    """Verify TTSCacheService(db, settings, provider_factory=...) DI contract and system_config override."""
    cfg = Settings(data_dir=tmp_path / "di_data", admin_password=TEST_PASSWORD)
    cfg.ensure_data_dirs()
    db = Database(cfg.db_path)
    await db.connect()
    await run_migrations(db)

    calls: list[TTSRequest] = []

    class _FakeProvider(TTSProvider):
        provider_name = "fish_audio"

        async def synthesize(self, req: TTSRequest) -> TTSResult:
            calls.append(req)
            return TTSResult(
                audio_bytes=b"WAVDATA-" + req.text.encode("utf-8"),
                format=req.format,
                provider=self.provider_name,
                model_id=req.model_id,
                voice_id=req.voice_id,
                adapted_text=adapt_tags(req.text, req.model_id),
            )

    try:
        # Standalone system_config['audio_cache_max_bytes'] override is honored
        await db.set_config("audio_cache_max_bytes", 4096)
        svc = TTSCacheService(db, cfg, provider_factory=lambda _c: _FakeProvider())
        assert await svc.get_cache_max_bytes() == 4096

        r1 = await svc.synthesize(text="(whispering) 工厂注入测试", fmt="wav")
        r2 = await svc.synthesize(text="(whispering) 工厂注入测试", fmt="wav")
        assert r1["cached"] is False
        assert r2["cached"] is True
        assert r1["asset_id"] == r2["asset_id"]
        assert r1["format"] == "wav"
        assert r1["adapted_text"] == "[whispering] 工厂注入测试"
        assert len(calls) == 1
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_concurrent_same_hash_deduplication_and_stale_file_recovery(tmp_path: Path) -> None:
    """Concurrent requests for identical content_hash only invoke upstream once, and missing disk files self-heal."""
    import asyncio as aio

    cfg = Settings(data_dir=tmp_path / "conc_data", admin_password=TEST_PASSWORD)
    cfg.ensure_data_dirs()
    db = Database(cfg.db_path)
    await db.connect()
    await run_migrations(db)

    call_count = 0

    class _SlowProvider(TTSProvider):
        provider_name = "fish_audio"

        async def synthesize(self, req: TTSRequest) -> TTSResult:
            nonlocal call_count
            call_count += 1
            await aio.sleep(0.05)
            return TTSResult(
                audio_bytes=b"ID3-MP3-PAYLOAD-" + str(call_count).encode("ascii"),
                format=req.format,
                provider=self.provider_name,
                model_id=req.model_id,
                voice_id=req.voice_id,
                adapted_text=adapt_tags(req.text, req.model_id),
            )

    try:
        svc = TTSCacheService(db, cfg, provider_factory=lambda _c: _SlowProvider())
        r1, r2 = await aio.gather(
            svc.synthesize(text="双击并发防重计费", fmt="mp3"),
            svc.synthesize(text="双击并发防重计费", fmt="mp3"),
        )
        assert call_count == 1
        assert r1["asset_id"] == r2["asset_id"]
        assert {r1["cached"], r2["cached"]} == {False, True}

        raw, media_type, _etag = await svc.load_audio_asset(r1["asset_id"])
        assert media_type == "audio/mpeg"
        assert raw == b"ID3-MP3-PAYLOAD-1"

        # Simulate stale DB row where disk file was deleted externally -> self-heals cleanly
        (cfg.audio_dir / f"{r1['asset_id']}.mp3").unlink()
        r3 = await svc.synthesize(text="双击并发防重计费", fmt="mp3")
        assert call_count == 2
        assert r3["cached"] is False
        assert r3["asset_id"] != r1["asset_id"]
        raw3, _, _ = await svc.load_audio_asset(r3["asset_id"])
        assert raw3 == b"ID3-MP3-PAYLOAD-2"
    finally:
        await db.close()
