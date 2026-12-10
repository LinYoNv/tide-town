"""Unit & integration tests for Fish Audio dedicated proxy_url, timeout, and drama-3 tag adaptation."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

from app.api import auth as auth_api
from app.api import tts as tts_api
from app.auth.service import AuthService
from app.config import AppError, Settings
from app.db.crypto import SecretManager
from app.db.database import Database
from app.db.migrations import run_migrations
from app.runtime import AppContainer
from app.tts.base import (
    DEFAULT_TTS_PROXY_URL,
    TTSRequest,
    adapt_tags,
    is_s2_model,
    supports_bracket_emotion_tags,
)
from app.tts.cache import DEFAULT_TTS_CONFIG, TTS_CONFIG_KEY, TTSCacheService
from app.tts.fish_audio import (
    DEFAULT_CONNECT_TIMEOUT_SECONDS,
    FishAudioTTSProvider,
    normalize_proxy_url,
    redact_proxy_url,
)

TEST_PASSWORD = "TTSProxyTestPassword!2026"


def _build_test_app(tmp_path: Path) -> FastAPI:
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
        tts_service = TTSCacheService(db=db, settings=cfg, secrets=secrets)

        app.state.container = AppContainer(
            settings=cfg,
            db=db,
            secrets=secrets,
            auth_service=auth_service,
            tts_service=tts_service,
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
    app.include_router(tts_api.router)
    return app


def _login(client: TestClient) -> dict[str, str]:
    resp = client.post(
        "/api/auth/login",
        json={"password": TEST_PASSWORD, "device_name": "pytest-tts-proxy", "issue_token": True},
    )
    assert resp.status_code == 200, resp.text
    token = resp.json()["token"]
    assert isinstance(token, str) and token
    return {"Authorization": f"Bearer {token}"}


# ---------------------------------------------------------------------------
# 1. normalize_proxy_url & redact_proxy_url
# ---------------------------------------------------------------------------


def test_normalize_proxy_url_and_redaction(caplog: pytest.LogCaptureFixture) -> None:
    # Empty / whitespace -> direct ("")
    assert normalize_proxy_url(None) == ""
    assert normalize_proxy_url("") == ""
    assert normalize_proxy_url("   \t\n ") == ""

    # Allowed schemes preserved & scheme lowercased
    assert normalize_proxy_url("socks5h://127.0.0.1:1080") == "socks5h://127.0.0.1:1080"
    assert normalize_proxy_url("http://127.0.0.1:7890") == "http://127.0.0.1:7890"
    assert normalize_proxy_url("https://proxy.example.com:8443") == "https://proxy.example.com:8443"
    assert normalize_proxy_url("HTTP://[::1]:7890") == "http://[::1]:7890"

    # socks5:// upgrades to socks5h:// and logs an INFO entry (never silent)
    with caplog.at_level(logging.INFO, logger="app.tts.fish_audio"):
        upgraded = normalize_proxy_url("socks5://127.0.0.1:1080")
    assert upgraded == "socks5h://127.0.0.1:1080"
    assert any("socks5:// -> socks5h://" in rec.message for rec in caplog.records)

    # socks5:// with embedded credentials logs ONLY redacted form
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="app.tts.fish_audio"):
        upgraded_auth = normalize_proxy_url("SOCKS5://alice:s3cr3tPass@127.0.0.1:1080")
    assert upgraded_auth == "socks5h://alice:s3cr3tPass@127.0.0.1:1080"
    joined_logs = "\n".join(rec.message for rec in caplog.records)
    assert "socks5h://***:***@127.0.0.1:1080" in joined_logs
    assert "s3cr3tPass" not in joined_logs
    assert "alice" not in joined_logs

    # Invalid schemes, missing hostnames, bad ports, or embedded whitespace raise ValueError (Chinese)
    invalid_cases = [
        ("ftp://bad.example.com:21", "不支持的代理协议"),
        ("127.0.0.1:1080", "不支持的代理协议"),
        ("localhost:1080", "不支持的代理协议"),
        ("socks5h://", "主机名"),
        ("http://:8080", "主机名"),
        ("http://127.0.0.1:99999", "端口"),
        ("http://127.0.0.1:0", "端口"),
        ("http://127.0.0.1:notaport", "端口"),
        ("http://127.0.0.1:7890 extra", "空白"),
    ]
    for raw_bad, expected_hint in invalid_cases:
        with pytest.raises(ValueError) as exc_info:
            normalize_proxy_url(raw_bad)
        assert expected_hint in str(exc_info.value), f"{raw_bad} -> {exc_info.value}"

    # redact_proxy_url masks user:pass@, user@, and passwords containing '@'
    assert redact_proxy_url("") == ""
    assert redact_proxy_url(None) == ""
    assert redact_proxy_url("socks5h://127.0.0.1:1080") == "socks5h://127.0.0.1:1080"
    assert redact_proxy_url("http://alice:topsecret@proxy.internal:8080") == "http://***:***@proxy.internal:8080"
    assert redact_proxy_url("socks5h://tok_only@proxy.internal:1080") == "socks5h://***@proxy.internal:1080"
    redacted_at = redact_proxy_url("http://alice:p@ssword@proxy.internal:8080")
    assert redacted_at == "http://***:***@proxy.internal:8080"
    assert "alice" not in redacted_at and "p@ssword" not in redacted_at


# ---------------------------------------------------------------------------
# 2. Default config merge semantics & provider wiring in cache.py
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_default_proxy_merge_semantics_and_provider_wiring(tmp_path: Path) -> None:
    cfg = Settings(data_dir=tmp_path / "merge_data", admin_password=TEST_PASSWORD)
    cfg.ensure_data_dirs()
    db = Database(cfg.db_path)
    await db.connect()
    await run_migrations(db)
    secrets = SecretManager(cfg.secret_path)

    try:
        svc = TTSCacheService(db=db, settings=cfg, secrets=secrets)
        assert DEFAULT_TTS_CONFIG["proxy_url"] == DEFAULT_TTS_PROXY_URL == "socks5h://127.0.0.1:1080"

        # 1) Fresh DB inherits default socks5h://127.0.0.1:1080
        raw_fresh = await svc.get_raw_config()
        pub_fresh = await svc.get_public_config()
        assert raw_fresh["proxy_url"] == "socks5h://127.0.0.1:1080"
        assert pub_fresh["proxy_url"] == "socks5h://127.0.0.1:1080"

        # 2) Existing legacy DB row lacking 'proxy_url' automatically inherits default
        await db.set_config(
            TTS_CONFIG_KEY,
            {
                "enabled": True,
                "provider": "fish_audio",
                "base_url": "https://api.fish.audio",
                "api_key_enc": secrets.encrypt("sk-fish-legacy-key"),
                "model_id": "drama-3",
                "format": "mp3",
                "speed": 1.0,
                "volume": 0.0,
            },
        )
        raw_legacy = await svc.get_raw_config()
        assert raw_legacy["proxy_url"] == "socks5h://127.0.0.1:1080"
        assert raw_legacy["model_id"] == "drama-3"

        provider_default = svc._create_provider(raw_legacy, "fish_audio")
        assert isinstance(provider_default, FishAudioTTSProvider)
        assert provider_default.proxy_url == "socks5h://127.0.0.1:1080"
        assert provider_default.connect_timeout_seconds == pytest.approx(DEFAULT_CONNECT_TIMEOUT_SECONDS)

        # 3) Explicit empty string overrides default and persists direct connection across reloads
        pub_direct = await svc.update_config({"proxy_url": ""})
        assert pub_direct["proxy_url"] == ""
        raw_direct = await svc.get_raw_config()
        assert raw_direct["proxy_url"] == ""
        provider_direct = svc._create_provider(raw_direct, "fish_audio")
        assert isinstance(provider_direct, FishAudioTTSProvider)
        assert provider_direct.proxy_url == ""

        # 4) Updating unrelated field does NOT revert explicit empty proxy_url back to default
        pub_after_speed = await svc.update_config({"speed": 1.15})
        assert pub_after_speed["speed"] == pytest.approx(1.15)
        assert pub_after_speed["proxy_url"] == ""
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 3. FishAudioTTSProvider AsyncClient kwargs: proxy, trust_env=False, connect=10s
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_fish_provider_passes_proxy_trust_env_and_connect_timeout(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """[STUB] Intercepts httpx.AsyncClient constructor to assert proxy, trust_env=False, and Timeout."""
    captured_calls: list[dict[str, Any]] = []

    class _FakeStreamResponse:
        status_code = 200
        headers: dict[str, str] = {}

        async def __aenter__(self) -> _FakeStreamResponse:
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

        async def aiter_bytes(self) -> AsyncIterator[bytes]:
            yield b"OggS-fake-audio"

    class _RecordingAsyncClient:
        def __init__(self, **kwargs: Any) -> None:
            captured_calls.append(kwargs)

        def stream(self, method: str, url: str, **kwargs: Any) -> _FakeStreamResponse:
            return _FakeStreamResponse()

        async def aclose(self) -> None:
            return None

    monkeypatch.setattr(httpx, "AsyncClient", _RecordingAsyncClient)

    # A) Remote base_url + proxy_url + transport=None -> passes proxy, trust_env=False, connect=10s
    provider_proxy = FishAudioTTSProvider(
        api_key="sk-test-proxy",
        base_url="https://api.fish.audio",
        proxy_url="socks5h://127.0.0.1:1080",
    )
    res_a = await provider_proxy.synthesize(TTSRequest(text="代理测试", model_id="drama-3"))
    assert res_a.audio_bytes == b"OggS-fake-audio"
    assert len(captured_calls) == 1
    call_a = captured_calls[0]
    assert call_a["proxy"] == "socks5h://127.0.0.1:1080"
    assert call_a["trust_env"] is False
    assert isinstance(call_a["timeout"], httpx.Timeout)
    assert call_a["timeout"].connect == pytest.approx(10.0)
    assert call_a["timeout"].read == pytest.approx(60.0)
    assert "transport" not in call_a

    # B) Direct mode (proxy_url="") -> omits proxy, keeps trust_env=False & connect=10s
    captured_calls.clear()
    provider_direct = FishAudioTTSProvider(
        api_key="sk-test-direct",
        base_url="https://api.fish.audio",
        proxy_url="",
    )
    await provider_direct.synthesize(TTSRequest(text="直连测试"))
    assert len(captured_calls) == 1
    call_b = captured_calls[0]
    assert "proxy" not in call_b
    assert call_b["trust_env"] is False
    assert call_b["timeout"].connect == pytest.approx(10.0)

    # C) MockTransport injected -> omits proxy even if proxy_url is set (preserves unit test compat)
    captured_calls.clear()
    mock_transport = httpx.MockTransport(lambda _req: httpx.Response(200, content=b"OK"))
    provider_transport = FishAudioTTSProvider(
        api_key="sk-test-transport",
        base_url="https://api.fish.audio",
        proxy_url="socks5h://127.0.0.1:1080",
        transport=mock_transport,
    )
    await provider_transport.synthesize(TTSRequest(text="注入传输测试"))
    assert len(captured_calls) == 1
    call_c = captured_calls[0]
    assert "proxy" not in call_c
    assert call_c["transport"] is mock_transport
    assert call_c["trust_env"] is False

    # D) Loopback base_url safely bypasses remote proxy and logs the bypass
    captured_calls.clear()
    with caplog.at_level(logging.INFO, logger="app.tts.fish_audio"):
        provider_loopback = FishAudioTTSProvider(
            api_key="sk-test-loopback",
            base_url="http://127.0.0.1:19999",
            proxy_url="socks5h://127.0.0.1:1080",
        )
        await provider_loopback.synthesize(TTSRequest(text="回环地址测试"))
    assert len(captured_calls) == 1
    assert "proxy" not in captured_calls[0]
    assert any("Bypassing Fish Audio proxy" in rec.message for rec in caplog.records)


@pytest.mark.asyncio
async def test_fish_provider_failure_logs_redacted_proxy_status(
    caplog: pytest.LogCaptureFixture,
) -> None:
    def _fail_connect(_req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("timed out")

    async def _no_sleep(_delay: float) -> None:
        return None

    provider = FishAudioTTSProvider(
        api_key="sk-test-log",
        base_url="https://api.fish.audio",
        proxy_url="http://bob:verySecretPass99@proxy.example.com:8080",
        max_retries=0,
        transport=httpx.MockTransport(_fail_connect),
        sleep_fn=_no_sleep,
    )
    with caplog.at_level(logging.ERROR, logger="app.tts.fish_audio"):
        with pytest.raises(AppError) as exc_info:
            await provider.synthesize(TTSRequest(text="超时日志脱敏"))
    assert exc_info.value.code == "ERR_TTS_NETWORK_ERROR"
    joined = "\n".join(rec.message for rec in caplog.records)
    assert "proxy=http://***:***@proxy.example.com:8080" in joined
    assert "verySecretPass99" not in joined
    assert "bob" not in joined

    # Invalid proxy_url rejected immediately with AppError 400
    with pytest.raises(AppError) as bad_exc:
        FishAudioTTSProvider(api_key="sk-test-bad", proxy_url="ftp://bad")
    assert bad_exc.value.status_code == 400
    assert bad_exc.value.code == "ERR_TTS_INVALID_CONFIG"


# ---------------------------------------------------------------------------
# 4. GET/PUT /api/tts/config validation & persistence
# ---------------------------------------------------------------------------


def test_tts_config_api_proxy_url_validation_and_persistence(tmp_path: Path) -> None:
    app = _build_test_app(tmp_path)
    with TestClient(app) as client:
        headers = _login(client)

        # Initial GET exposes default proxy_url
        r0 = client.get("/api/tts/config", headers=headers)
        assert r0.status_code == 200
        assert r0.json()["proxy_url"] == "socks5h://127.0.0.1:1080"

        # Invalid protocol -> 400 with Chinese explanation
        r_bad_scheme = client.put("/api/tts/config", headers=headers, json={"proxy_url": "ftp://bad"})
        assert r_bad_scheme.status_code == 400
        assert "不支持的代理协议" in r_bad_scheme.json()["error"]["message"]

        # Missing hostname -> 400 with Chinese explanation
        r_bad_host = client.put("/api/tts/config", headers=headers, json={"proxy_url": "socks5://"})
        assert r_bad_host.status_code == 400
        assert "主机名" in r_bad_host.json()["error"]["message"]

        # socks5:// auto-normalizes to socks5h:// and persists
        r_upgrade = client.put(
            "/api/tts/config",
            headers=headers,
            json={"proxy_url": "socks5://127.0.0.1:1080"},
        )
        assert r_upgrade.status_code == 200
        assert r_upgrade.json()["proxy_url"] == "socks5h://127.0.0.1:1080"
        assert client.get("/api/tts/config", headers=headers).json()["proxy_url"] == "socks5h://127.0.0.1:1080"

        # Custom HTTP proxy persists
        r_http = client.put(
            "/api/tts/config",
            headers=headers,
            json={"proxy_url": "http://127.0.0.1:7890"},
        )
        assert r_http.status_code == 200
        assert r_http.json()["proxy_url"] == "http://127.0.0.1:7890"
        assert client.get("/api/tts/config", headers=headers).json()["proxy_url"] == "http://127.0.0.1:7890"

        # Explicit clear ("") switches to direct and stays direct on GET & unrelated PUT
        r_clear = client.put("/api/tts/config", headers=headers, json={"proxy_url": "   "})
        assert r_clear.status_code == 200
        assert r_clear.json()["proxy_url"] == ""
        assert client.get("/api/tts/config", headers=headers).json()["proxy_url"] == ""

        r_other = client.put("/api/tts/config", headers=headers, json={"speed": 1.2})
        assert r_other.status_code == 200
        assert r_other.json()["speed"] == pytest.approx(1.2)
        assert r_other.json()["proxy_url"] == ""


# ---------------------------------------------------------------------------
# 5. drama-3 emotion tag adaptation & code block protection
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_drama3_bracket_emotion_tags_and_code_protection() -> None:
    # Backward compatibility of is_s2_model()
    assert is_s2_model("s2.1-pro") is True
    assert is_s2_model("s2-pro") is True
    assert is_s2_model("drama-3") is False
    assert is_s2_model("speech-1.6") is False

    # supports_bracket_emotion_tags covers S2 family and drama-3
    for supported in ("s2.1-pro", "s2-pro", "s2", "S2.1-PRO", "drama-3", "DRAMA-3"):
        assert supports_bracket_emotion_tags(supported) is True
    for unsupported in ("speech-1.6", "s1", "", None):
        assert supports_bracket_emotion_tags(unsupported) is False

    sample = (
        "  (whispering) 悄悄告诉你，代码 `(whispering)` 和 `` `(laughs)` `` 别改！\n"
        "```python\n"
        "# (laughs) inside fenced block\n"
        'mood = "(whispering)"\n'
        "```\n"
        "~~~\n"
        "(sigh) inside tilde block\n"
        "~~~\n"
        "外面还有 (laughs) 和 (soft tone)，函数 fn(laughs) 与 (a) 不动。  "
    )

    for model_id in ("drama-3", "DRAMA-3"):
        adapted = adapt_tags(sample, model_id)
        assert adapted.startswith("  [whispering] 悄悄告诉你")
        assert adapted.endswith("不动。  ")
        assert "[laughs]" in adapted
        assert "[soft tone]" in adapted
        # Protected code spans & blocks preserved byte-for-byte
        assert "`(whispering)`" in adapted
        assert "`` `(laughs)` ``" in adapted
        assert "# (laughs) inside fenced block" in adapted
        assert 'mood = "(whispering)"' in adapted
        assert "(sigh) inside tilde block" in adapted
        # Function calls and single-letter markers untouched
        assert "fn(laughs)" in adapted
        assert "(a)" in adapted

    # Legacy models remain untouched
    assert adapt_tags(sample, "speech-1.6") == sample
    assert adapt_tags(sample, "s1") == sample

    # End-to-end provider payload check for drama-3
    captured_reqs: list[httpx.Request] = []

    def _capture(request: httpx.Request) -> httpx.Response:
        captured_reqs.append(request)
        return httpx.Response(200, content=b"ID3-DRAMA3-AUDIO")

    provider = FishAudioTTSProvider(
        api_key="sk-drama3-test",
        transport=httpx.MockTransport(_capture),
    )
    res = await provider.synthesize(
        TTSRequest(
            text="(whispering) 晚安，代码 `(keep)` 不变 (laughs)",
            model_id="drama-3",
            format="mp3",
        )
    )
    assert res.adapted_text == "[whispering] 晚安，代码 `(keep)` 不变 [laughs]"
    assert len(captured_reqs) == 1
    assert captured_reqs[0].headers["model"] == "drama-3"
    assert '"text":"[whispering] 晚安，代码 `(keep)` 不变 [laughs]"' in captured_reqs[0].content.decode("utf-8").replace(": ", ":")
