"""Regression tests ensuring shared httpx.AsyncClient reuse still enforces local timeouts
and safely falls back to a temporary client if the external client is already closed.

Covers:
- app.proactive.dispatcher.NtfyWebhookChannel.send
- app.tts.fish_audio.FishAudioTTSProvider.synthesize
"""

from __future__ import annotations

import logging
from typing import Any

import httpx
import pytest

from app.proactive.dispatcher import NtfyWebhookChannel
from app.tts.base import TTSRequest
from app.tts.fish_audio import FishAudioTTSProvider


@pytest.mark.asyncio
async def test_ntfy_webhook_channel_enforces_local_timeout_on_shared_client() -> None:
    captured: list[httpx.Request] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(200, json={"id": "ntfy_timeout_ok"})

    shared_client = httpx.AsyncClient(
        timeout=httpx.Timeout(120.0, connect=10.0),
        transport=httpx.MockTransport(_handler),
    )
    try:
        channel = NtfyWebhookChannel(http_client=shared_client, timeout_seconds=10.0)

        # Explicit per-call timeout_seconds=4.5 -> read=4.5, write=4.5, connect=4.5, pool=3.0
        res = await channel.send(
            ntfy_url="http://127.0.0.1:8415",
            topic="rp_town_timeout_test",
            title="超时校验",
            body="验证局部超时生效",
            timeout_seconds=4.5,
        )
        assert res.ok is True
        assert res.status_code == 200
        assert len(captured) == 1

        ext_timeout = captured[0].extensions["timeout"]
        assert ext_timeout["read"] == pytest.approx(4.5)
        assert ext_timeout["write"] == pytest.approx(4.5)
        assert ext_timeout["connect"] == pytest.approx(4.5)
        assert ext_timeout["pool"] == pytest.approx(3.0)

        # Channel default timeout_seconds=10.0 -> read=10.0, connect=5.0, pool=3.0 (not shared 120.0/10.0)
        res_default = await channel.send(
            ntfy_url="http://127.0.0.1:8415",
            topic="rp_town_timeout_test",
            title="默认超时校验",
            body="验证实例默认超时生效",
        )
        assert res_default.ok is True
        assert len(captured) == 2

        default_timeout = captured[1].extensions["timeout"]
        assert default_timeout["read"] == pytest.approx(10.0)
        assert default_timeout["write"] == pytest.approx(10.0)
        assert default_timeout["connect"] == pytest.approx(5.0)
        assert default_timeout["pool"] == pytest.approx(3.0)

        # Small timeout_seconds=2.0 -> pool capped to effective_timeout (2.0)
        res_small = await channel.send(
            ntfy_url="http://127.0.0.1:8415",
            topic="rp_town_timeout_test",
            title="小超时校验",
            body="验证 pool 随超时收敛",
            timeout_seconds=2.0,
        )
        assert res_small.ok is True
        assert len(captured) == 3

        small_timeout = captured[2].extensions["timeout"]
        assert small_timeout["read"] == pytest.approx(2.0)
        assert small_timeout["write"] == pytest.approx(2.0)
        assert small_timeout["connect"] == pytest.approx(2.0)
        assert small_timeout["pool"] == pytest.approx(2.0)

        # Shared client remains open and owned by the caller
        assert shared_client.is_closed is False
    finally:
        await shared_client.aclose()


@pytest.mark.asyncio
async def test_fish_audio_provider_enforces_local_timeout_on_shared_client() -> None:
    captured: list[httpx.Request] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(200, content=b"OggS-shared-timeout-audio")

    shared_client = httpx.AsyncClient(
        timeout=httpx.Timeout(120.0, connect=10.0),
        transport=httpx.MockTransport(_handler),
    )
    try:
        provider = FishAudioTTSProvider(
            api_key="sk-test-local-timeout",
            base_url="https://api.fish.audio",
            timeout_seconds=12.0,
            connect_timeout_seconds=4.0,
            max_retries=0,
            http_client=shared_client,
        )
        result = await provider.synthesize(TTSRequest(text="测试语音局部超时", model_id="s2.1-pro"))
        assert result.audio_bytes == b"OggS-shared-timeout-audio"
        assert len(captured) == 1

        ext_timeout = captured[0].extensions["timeout"]
        assert ext_timeout["read"] == pytest.approx(12.0)
        assert ext_timeout["write"] == pytest.approx(12.0)
        assert ext_timeout["connect"] == pytest.approx(4.0)
        assert ext_timeout["pool"] == pytest.approx(5.0)

        # Small timeout_seconds=3.0 -> pool capped by min(5.0, 3.0) == 3.0
        provider_small = FishAudioTTSProvider(
            api_key="sk-test-local-timeout-small",
            base_url="https://api.fish.audio",
            timeout_seconds=3.0,
            connect_timeout_seconds=2.0,
            max_retries=0,
            http_client=shared_client,
        )
        result_small = await provider_small.synthesize(TTSRequest(text="短超时测试", model_id="s2.1-pro"))
        assert result_small.audio_bytes == b"OggS-shared-timeout-audio"
        assert len(captured) == 2

        small_timeout = captured[1].extensions["timeout"]
        assert small_timeout["read"] == pytest.approx(3.0)
        assert small_timeout["write"] == pytest.approx(3.0)
        assert small_timeout["connect"] == pytest.approx(2.0)
        assert small_timeout["pool"] == pytest.approx(3.0)

        # External shared client must not be closed by the provider
        assert shared_client.is_closed is False
    finally:
        await shared_client.aclose()


@pytest.mark.asyncio
async def test_ntfy_webhook_channel_falls_back_safely_when_shared_client_closed(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    real_async_client = httpx.AsyncClient
    closed_client = real_async_client(timeout=httpx.Timeout(120.0, connect=10.0))
    await closed_client.aclose()
    assert closed_client.is_closed is True

    captured_requests: list[httpx.Request] = []
    created_fallback_clients: list[httpx.AsyncClient] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        return httpx.Response(200, json={"id": "ntfy_fallback_ok"})

    def _fallback_client_factory(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        kwargs.setdefault("transport", httpx.MockTransport(_handler))
        client = real_async_client(*args, **kwargs)
        created_fallback_clients.append(client)
        return client

    monkeypatch.setattr(httpx, "AsyncClient", _fallback_client_factory)

    channel = NtfyWebhookChannel(http_client=closed_client, timeout_seconds=10.0)
    with caplog.at_level(logging.WARNING, logger="app.proactive.dispatcher"):
        res = await channel.send(
            ntfy_url="http://127.0.0.1:8415",
            topic="rp_town_closed_fallback",
            title="已关闭客户端回退",
            body="应安全回退到临时客户端",
            timeout_seconds=4.5,
        )

    assert res.ok is True
    assert res.status_code == 200
    assert len(created_fallback_clients) == 1
    assert created_fallback_clients[0].is_closed is True
    assert len(captured_requests) == 1

    ext_timeout = captured_requests[0].extensions["timeout"]
    assert ext_timeout["read"] == pytest.approx(4.5)
    assert ext_timeout["write"] == pytest.approx(4.5)
    assert ext_timeout["connect"] == pytest.approx(4.5)
    assert ext_timeout["pool"] == pytest.approx(3.0)
    assert any("shared http_client is closed" in rec.message for rec in caplog.records)


@pytest.mark.asyncio
async def test_fish_audio_provider_falls_back_safely_when_shared_client_closed(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    real_async_client = httpx.AsyncClient
    closed_client = real_async_client(timeout=httpx.Timeout(120.0, connect=10.0))
    await closed_client.aclose()
    assert closed_client.is_closed is True

    captured_requests: list[httpx.Request] = []
    created_fallback_clients: list[httpx.AsyncClient] = []
    captured_init_kwargs: list[dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        return httpx.Response(200, content=b"OggS-fallback-audio")

    def _fallback_client_factory(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        captured_init_kwargs.append(dict(kwargs))
        kwargs.setdefault("transport", httpx.MockTransport(_handler))
        client = real_async_client(*args, **kwargs)
        created_fallback_clients.append(client)
        return client

    monkeypatch.setattr(httpx, "AsyncClient", _fallback_client_factory)

    provider = FishAudioTTSProvider(
        api_key="sk-test-closed-fallback",
        base_url="https://api.fish.audio",
        timeout_seconds=12.0,
        connect_timeout_seconds=4.0,
        max_retries=0,
        http_client=closed_client,
    )
    with caplog.at_level(logging.WARNING, logger="app.tts.fish_audio"):
        result = await provider.synthesize(TTSRequest(text="外部客户端已关闭回退测试", model_id="s2.1-pro"))

    assert result.audio_bytes == b"OggS-fallback-audio"
    assert len(created_fallback_clients) == 1
    assert created_fallback_clients[0].is_closed is True
    assert captured_init_kwargs[0]["trust_env"] is False
    assert len(captured_requests) == 1

    ext_timeout = captured_requests[0].extensions["timeout"]
    assert ext_timeout["read"] == pytest.approx(12.0)
    assert ext_timeout["write"] == pytest.approx(12.0)
    assert ext_timeout["connect"] == pytest.approx(4.0)
    assert ext_timeout["pool"] == pytest.approx(5.0)
    assert any("external http_client is closed" in rec.message for rec in caplog.records)
