from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

from app.api import system as system_api
from app.config import AppError, Settings
from app.db.crypto import SecretManager
from app.db.database import Database, utc_now_iso
from app.db.migrations import run_migrations
from app.image_gen.service import DEFAULT_IMAGE_GEN_PROXY_URL, _normalize_stored_config, default_image_gen_config
from app.llm.client import LLMClient, normalize_gemini_base_url
from app.memory.retriever import EmbeddingClient
from app.proactive.dispatcher import NtfySendResult, NtfyWebhookChannel, PushDispatcher, save_proactive_config
from app.realtime.ws_hub import WSHub
from app.runtime import AppContainer
from app.tts.base import DEFAULT_TTS_PROXY_URL
from app.tts.cache import DEFAULT_TTS_CONFIG, TTSCacheService, TTS_CONFIG_KEY


PYTEST_PASSWORD = "local-test-password"


def _build_system_app(tmp_path: Path) -> FastAPI:
    settings = Settings(data_dir=tmp_path / "data", system_timezone="UTC")

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        settings.ensure_data_dirs()
        db = Database(settings.db_path)
        await db.connect()
        await run_migrations(db)
        secrets = SecretManager(settings.secret_path)
        app.state.container = AppContainer(settings=settings, db=db, secrets=secrets)
        try:
            yield
        finally:
            await db.close()

    app = FastAPI(lifespan=lifespan)

    @app.exception_handler(AppError)
    async def handle_app_error(_request: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content=exc.to_dict())

    app.include_router(system_api.router)
    app.dependency_overrides[system_api.require_auth] = lambda: None
    return app


@pytest.mark.asyncio
async def test_proxy_defaults_are_direct_and_stored_values_are_preserved(tmp_path: Path) -> None:
    assert DEFAULT_TTS_PROXY_URL == ""
    assert DEFAULT_TTS_CONFIG["proxy_url"] == ""
    assert DEFAULT_IMAGE_GEN_PROXY_URL == ""
    assert default_image_gen_config()["nai_native"]["proxy_url"] == ""
    assert default_image_gen_config()["gpt_image"]["proxy_url"] == ""

    settings = Settings(data_dir=tmp_path / "data")
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    try:
        await run_migrations(db)
        existing_proxy = "socks5h://proxy.example.test:1080"
        await db.set_config(TTS_CONFIG_KEY, {"proxy_url": existing_proxy})
        service = TTSCacheService(db=db, settings=settings, secrets=SecretManager(settings.secret_path))
        assert (await service.get_raw_config())["proxy_url"] == existing_proxy

        image_stored = {"nai_native": {"proxy_url": existing_proxy}}
        assert _normalize_stored_config(image_stored)["nai_native"]["proxy_url"] == existing_proxy
    finally:
        await db.close()


@pytest.mark.parametrize(
    ("base_url", "expected"),
    [
        ("https://generativelanguage.googleapis.com", "https://generativelanguage.googleapis.com/v1beta"),
        ("https://generativelanguage.googleapis.com/v1beta", "https://generativelanguage.googleapis.com/v1beta"),
        ("https://proxy.example.com/v1", "https://proxy.example.com/v1"),
        ("https://proxy.example.com/v1alpha/", "https://proxy.example.com/v1alpha"),
        ("https://proxy.example.com/v1beta/models", "https://proxy.example.com/v1beta/models"),
    ],
)
def test_normalize_gemini_base_url(base_url: str, expected: str) -> None:
    assert normalize_gemini_base_url(base_url) == expected


def _build_llm_request(protocol: str, params: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    client = object.__new__(LLMClient)
    url, _, body, _ = client._build_request_with_meta(
        provider={"protocol": protocol, "base_url": "https://generativelanguage.googleapis.com"},
        model_id="gemini-test" if protocol == "gemini_native" else "chat-model",
        system_prompt="",
        messages=[{"role": "user", "content": "hello"}],
        params=params,
        stream=False,
    )
    return url, body


def test_gemini_disable_safety_injects_settings_and_private_flag_never_leaks() -> None:
    url, body = _build_llm_request("gemini_native", {"gemini_disable_safety": True})
    assert url == "https://generativelanguage.googleapis.com/v1beta/models/gemini-test:generateContent"
    assert "gemini_disable_safety" not in body
    assert body["safetySettings"] == [
        {"category": category, "threshold": "BLOCK_NONE"}
        for category in (
            "HARM_CATEGORY_HARASSMENT",
            "HARM_CATEGORY_HATE_SPEECH",
            "HARM_CATEGORY_SEXUALLY_EXPLICIT",
            "HARM_CATEGORY_DANGEROUS_CONTENT",
        )
    ]

    custom = [{"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_LOW_AND_ABOVE"}]
    _, custom_body = _build_llm_request(
        "gemini_native", {"gemini_disable_safety": True, "safetySettings": custom}
    )
    assert custom_body["safetySettings"] == custom
    assert "gemini_disable_safety" not in custom_body

    _, openai_body = _build_llm_request("openai_chat", {"gemini_disable_safety": True})
    assert "gemini_disable_safety" not in openai_body


@pytest.mark.asyncio
async def test_gemini_embedding_url_uses_normalized_base() -> None:
    retriever = object.__new__(EmbeddingClient)
    url, _, _ = retriever._build_embedding_request(
        {"protocol": "gemini_native", "base_url": "https://proxy.example.test"},
        "embed-model",
        ["hello"],
        {},
    )
    assert url == "https://proxy.example.test/v1beta/models/embed-model:batchEmbedContents"


@pytest.mark.parametrize("value", [499, 100_001, True, 2500.0])
def test_system_config_rejects_invalid_worldbook_max_chars(tmp_path: Path, value: Any) -> None:
    app = _build_system_app(tmp_path)
    with TestClient(app) as client:
        headers = {}
        response = client.put("/api/system/config", headers=headers, json={"worldbook_max_chars": value})
        assert response.status_code == 400


def test_system_config_reads_and_writes_worldbook_max_chars(tmp_path: Path) -> None:
    app = _build_system_app(tmp_path)
    with TestClient(app) as client:
        headers = {}
        initial = client.get("/api/system/config", headers=headers)
        assert initial.status_code == 200
        assert initial.json()["worldbook_max_chars"] == 2500

        updated = client.put("/api/system/config", headers=headers, json={"worldbook_max_chars": 4321})
        assert updated.status_code == 200
        assert updated.json()["worldbook_max_chars"] == 4321


class _CaptureNtfy:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def send(self, **kwargs: Any) -> NtfySendResult:
        self.calls.append(kwargs)
        return NtfySendResult(ok=True, status_code=200)


async def _push_env(tmp_path: Path, avatar_url: str | None) -> tuple[Settings, Database, SecretManager]:
    settings = Settings(data_dir=tmp_path / "push-data", system_timezone="UTC")
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    await run_migrations(db)
    now = utc_now_iso()
    await db.execute_write(
        """
        INSERT INTO characters (
            id, name, aliases_json, avatar_url, short_bio, persona_text,
            default_routine_json, tts_provider, tts_voice_id, tts_config_json,
            sort_order, enabled, created_at, updated_at
        ) VALUES ('fixture-character', 'Fixture', '[]', ?, '', '', '{}', 'fish_audio', NULL, '{}', 1, 1, ?, ?)
        """,
        (avatar_url, now, now),
    )
    return settings, db, SecretManager(settings.secret_path)


@pytest.mark.asyncio
@pytest.mark.parametrize("avatar_url", [None, "", "   "])
async def test_push_paths_omit_missing_avatar_and_ntfy_icon_header(tmp_path: Path, avatar_url: str | None) -> None:
    settings, db, secrets = await _push_env(tmp_path, avatar_url)
    try:
        await save_proactive_config(
            db, secrets,
            {"public_base_url": "https://town.example.test", "native_apk_push_enabled": False, "ntfy_enabled": True,
             "ntfy_url": "https://ntfy.example.test", "ntfy_topic": "fixture",
             "quiet_start": "00:00", "quiet_end": "00:00"},
        )
        ntfy = _CaptureNtfy()
        hub = WSHub()
        dispatcher = PushDispatcher(db, settings, secrets, ws_hub=hub, ntfy_channel=ntfy)
        assert await dispatcher._resolve_character_icon_url("fixture-character", "https://town.example.test") is None

        await dispatcher.dispatch_town_event(
            event_type="fixture.event", title="Fixture", body="Fixture", deep_link_path="/phone",
            character_id="fixture-character", event_id="fixture-event",
        )
        assert ntfy.calls[-1]["icon_url"] is None

        await dispatcher.dispatch(
            record_id=1, character_id="fixture-character", character_name="Fixture", message_id=None,
            content="Fixture", ack_timeout_seconds=0.01,
        )
        assert ntfy.calls[-1]["icon_url"] is None

        requests: list[httpx.Request] = []
        async_client = httpx.AsyncClient(transport=httpx.MockTransport(
            lambda request: (requests.append(request) or httpx.Response(200))
        ))
        try:
            await NtfyWebhookChannel(http_client=async_client).send(
                ntfy_url="https://ntfy.example.test", topic="fixture", title="Fixture", body="Fixture",
                icon_url=None,
            )
        finally:
            await async_client.aclose()
        assert requests and "Icon" not in requests[0].headers
    finally:
        await db.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("avatar_url", "expected"),
    [
        ("/api/characters/assets/fixture?v=1", "https://town.example.test/api/characters/assets/fixture?v=1"),
        ("https://cdn.example.test/avatar.png", "https://cdn.example.test/avatar.png"),
    ],
)
async def test_push_paths_use_real_avatar_urls(tmp_path: Path, avatar_url: str, expected: str) -> None:
    settings, db, secrets = await _push_env(tmp_path, avatar_url)
    try:
        await save_proactive_config(
            db, secrets,
            {"public_base_url": "https://town.example.test", "native_apk_push_enabled": False, "ntfy_enabled": True,
             "ntfy_url": "https://ntfy.example.test", "ntfy_topic": "fixture",
             "quiet_start": "00:00", "quiet_end": "00:00"},
        )
        ntfy = _CaptureNtfy()
        dispatcher = PushDispatcher(db, settings, secrets, ws_hub=WSHub(), ntfy_channel=ntfy)
        await dispatcher.dispatch_town_event(
            event_type="fixture.event", title="Fixture", body="Fixture", deep_link_path="/phone",
            character_id="fixture-character", event_id="fixture-event",
        )
        assert ntfy.calls[-1]["icon_url"] == expected

        await dispatcher.dispatch(
            record_id=1, character_id="fixture-character", character_name="Fixture", message_id=None,
            content="Fixture", ack_timeout_seconds=0.01,
        )
        assert ntfy.calls[-1]["icon_url"] == expected
    finally:
        await db.close()
