from __future__ import annotations

import asyncio
import base64
import json
import sys
import types
from pathlib import Path
from typing import Any, AsyncIterator

import httpx
import pytest

try:
    import respx

    _HAS_RESPX = True
except ImportError:  # pragma: no cover - allows non-respx local runs
    respx = None  # type: ignore[assignment]
    _HAS_RESPX = False

try:
    from fastapi import FastAPI
    from fastapi.responses import JSONResponse

    _HAS_FASTAPI = True
except ImportError:  # pragma: no cover - allows non-fastapi local runs
    FastAPI = Any  # type: ignore[misc, assignment]
    JSONResponse = Any  # type: ignore[misc, assignment]
    _HAS_FASTAPI = False

_SKIP_WITHOUT_RESPX = pytest.mark.skipif(not _HAS_RESPX, reason="respx not installed in local environment")
_SKIP_WITHOUT_FASTAPI = pytest.mark.skipif(not _HAS_FASTAPI, reason="fastapi not installed in local environment")

from app.config import AppError, Settings
from app.db.crypto import ENC_PREFIX, SecretManager
from app.db.database import Database
from app.db.migrations import run_migrations
from app.llm.client import LLMClient
from app.llm.tunnel_compat import (
    IncrementalUTF8Decoder,
    detect_pseudo_success_error,
    is_bare_429,
    split_english_cot,
)
from app.llm.wire_inspector import WireInspector, sanitize_wire_payload
from app.runtime import AppContainer


class _ChunkedAsyncStream(httpx.AsyncByteStream):
    """Yields raw bytes in explicit slices (e.g. 1 byte at a time) for SSE tests."""

    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self._chunks:
            yield chunk


def _make_sse_bytes(events: list[dict[str, Any] | str]) -> bytes:
    lines: list[str] = []
    for ev in events:
        if isinstance(ev, str):
            lines.append(ev)
        else:
            lines.append(f"data: {json.dumps(ev, ensure_ascii=False)}\n\n")
    return "".join(lines).encode("utf-8")


async def _setup_env(tmp_path: Path) -> tuple[Settings, Database, SecretManager, WireInspector, LLMClient]:
    settings = Settings(data_dir=tmp_path / "data")
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    await run_migrations(db)
    secrets = SecretManager(settings.secret_path)
    inspector = WireInspector(db, settings)
    client = LLMClient(db, secrets, inspector, settings)
    return settings, db, secrets, inspector, client


async def _seed_provider_and_route(
    db: Database,
    secrets: SecretManager,
    *,
    provider_id: str = "prov_aether",
    name: str = "兼容中转隧道",
    protocol: str = "openai_chat",
    base_url: str = "http://mock-aether.local/v1",
    api_key: str = "sk-mock-secret-1234",
    is_aether_tunnel: bool = True,
    purpose: str = "chat_main",
    model_id: str = "gemini-2.5-pro",
) -> None:
    enc = secrets.encrypt(api_key) if api_key else None
    await db.execute_write(
        """
        INSERT INTO providers
          (id, name, protocol, base_url, api_key_enc, is_aether_tunnel,
           extra_headers_json, models_json, enabled, created_at, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, '{}', '["existing-model"]', 1, '2026-12-01T00:00:00Z', '2026-12-01T00:00:00Z')
        """,
        (provider_id, name, protocol, base_url, enc, 1 if is_aether_tunnel else 0),
    )
    await db.execute_write(
        """
        UPDATE model_routes
        SET provider_id = ?, model_id = ?, params_json = '{}', updated_at = '2026-12-01T00:00:00Z'
        WHERE purpose = ?
        """,
        (provider_id, model_id, purpose),
    )


# ---------------------------------------------------------------------------
# 1. Pure unit tests: tunnel_compat & sanitize_wire_payload
# ---------------------------------------------------------------------------


def test_incremental_utf8_decoder_single_byte_slices() -> None:
    text = "你好世界，今晚月色真美！🌸"
    raw = text.encode("utf-8")
    decoder = IncrementalUTF8Decoder()
    pieces = [decoder.decode(bytes([b]), final=False) for b in raw]
    pieces.append(decoder.decode(b"", final=True))
    joined = "".join(pieces)
    assert joined == text
    assert "\ufffd" not in joined


def test_split_english_cot_mixed_and_pure_chinese() -> None:
    mixed = (
        "**Reviewing Current Context**\n"
        "The user is greeting me warmly in the living room. I need to respond in Chinese.\n\n"
        "他今天看起来心情不错呢，我先给他倒杯温水吧。"
    )
    display, raw_cot = split_english_cot(mixed, enabled=True)
    assert display == "他今天看起来心情不错呢，我先给他倒杯温水吧。"
    assert "Reviewing Current Context" in raw_cot
    assert "The user is greeting me" in raw_cot

    # Disabled switch preserves verbatim
    display_off, raw_off = split_english_cot(mixed, enabled=False)
    assert display_off == mixed
    assert raw_off == ""

    # Pure Chinese with occasional English nouns must NOT be filtered
    chinese_only = "他说刚买了新 Switch，不知道晚上会不会拉我一起玩。"
    d2, r2 = split_english_cot(chinese_only, enabled=True)
    assert d2 == chinese_only
    assert r2 == ""


def test_is_bare_429_and_pseudo_success_error_detection() -> None:
    assert is_bare_429(429, {}, 0.2, '{"error":"RESOURCE_EXHAUSTED"}') is True
    assert is_bare_429(429, {"Retry-After": "10"}, 0.3, "RESOURCE_EXHAUSTED") is True
    assert is_bare_429(429, {"Retry-After": "10"}, 8.0, "please retry later") is False
    assert is_bare_429(500, {}, 0.1, "RESOURCE_EXHAUSTED") is False

    # High-confidence pseudo-success error cases
    assert detect_pseudo_success_error("ProviderAPIError: quota exceeded") is not None
    assert detect_pseudo_success_error("Traceback (most recent call last):\n  File 'x.py'") is not None
    assert detect_pseudo_success_error("APIStatusError: upstream rejected") is not None
    assert detect_pseudo_success_error("Error code: 502 - Bad Gateway") is not None
    assert detect_pseudo_success_error('{"error": {"message": "rate limited", "code": 429}}') is not None
    assert detect_pseudo_success_error("[上游错误] 内容触发风控") is not None
    assert detect_pseudo_success_error("upstream error: connection reset") is not None
    assert detect_pseudo_success_error("429 RESOURCE_EXHAUSTED: quota") is not None

    # Normal Chinese RP conversation must NOT trigger false positives
    assert detect_pseudo_success_error("你好呀，刚泡好热茶，过来坐吧！") is None
    assert detect_pseudo_success_error("我今天写代码遇到一个 error，调试了半天才修好，好累呀。") is None


def test_sanitize_wire_payload_omits_base64_and_redacts_headers_without_mutating() -> None:
    png_bytes = b"\x89PNG\r\n\x1a\n" + b"fake-png-content-1234567890"
    b64 = base64.b64encode(png_bytes).decode("ascii")
    original = {
        "url": "https://example.test/v1beta/models/gemini:generateContent?key=secret-qs-key&alt=sse",
        "headers": {
            "Authorization": "Bearer sk-test-dummy-9999",
            "x-goog-api-key": "goog-secret-8888",
            "Content-Type": "application/json",
        },
        "body": {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "看看这张图"},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    ],
                }
            ],
            "contents": [
                {
                    "role": "user",
                    "parts": [{"inline_data": {"mime_type": "image/png", "data": b64}}],
                }
            ],
        },
    }

    sanitized = sanitize_wire_payload(original)

    # Original must remain untouched for outbound HTTP transmission
    assert original["headers"]["Authorization"] == "Bearer sk-test-dummy-9999"
    assert original["body"]["messages"][0]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert original["body"]["contents"][0]["parts"][0]["inline_data"]["data"] == b64

    # Sanitized must redact credentials and omit base64
    assert sanitized["headers"]["Authorization"] == "[REDACTED]"
    assert sanitized["headers"]["x-goog-api-key"] == "[REDACTED]"
    assert sanitized["headers"]["Content-Type"] == "application/json"
    assert "secret-qs-key" not in sanitized["url"]
    assert "key=[REDACTED]" in sanitized["url"]

    img_placeholder = sanitized["body"]["messages"][0]["content"][1]["image_url"]["url"]
    assert img_placeholder.startswith(f"[IMAGE_BASE64_OMITTED: mime=image/png, bytes={len(png_bytes)}, sha256=")
    assert b64 not in json.dumps(sanitized)

    gemini_placeholder = sanitized["body"]["contents"][0]["parts"][0]["inline_data"]["data"]
    assert gemini_placeholder.startswith(f"[IMAGE_BASE64_OMITTED: mime=image/png, bytes={len(png_bytes)}, sha256=")


# ---------------------------------------------------------------------------
# 2. LLMClient + WireInspector integration tests with respx
# ---------------------------------------------------------------------------


@_SKIP_WITHOUT_RESPX
@pytest.mark.asyncio
async def test_bare_429_zero_retries_and_error_trace(tmp_path: Path) -> None:
    settings, db, secrets, inspector, client = await _setup_env(tmp_path)
    try:
        await _seed_provider_and_route(db, secrets)

        with respx.mock(assert_all_called=True) as router:
            route = router.post("http://mock-aether.local/v1/chat/completions").mock(
                return_value=httpx.Response(
                    429,
                    json={"error": {"status": "RESOURCE_EXHAUSTED", "message": "fingerprint blocked"}},
                )
            )

            with pytest.raises(AppError) as exc_info:
                await client.complete(
                    purpose="chat_main",
                    system_prompt="你是角色A",
                    messages=[{"role": "user", "content": "你好"}],
                    manifest={"slots": []},
                    character_id="char_a",
                )

            assert exc_info.value.code == "ERR_UPSTREAM_RATE_LIMITED"
            assert exc_info.value.status_code == 429
            assert route.call_count == 1  # Strictly 0 retries!

        trace = await inspector.get_latest_chat_trace()
        assert trace is not None
        assert trace["status"] == "error"
        assert trace["response_meta"]["status_code"] == 429
        assert trace["response_meta"]["retries"] == 0
        assert trace["response_meta"]["is_bare_429"] is True
        assert trace["wire_request"]["headers"]["Authorization"] == "[REDACTED]"
    finally:
        await db.close()


@_SKIP_WITHOUT_RESPX
@pytest.mark.asyncio
async def test_http_200_pseudo_success_error_intercepted(tmp_path: Path) -> None:
    settings, db, secrets, inspector, client = await _setup_env(tmp_path)
    try:
        await _seed_provider_and_route(db, secrets)

        sse_body = _make_sse_bytes(
            [
                {"choices": [{"delta": {"content": "ProviderAPIError: quota exceeded"}}]},
                "data: [DONE]\n\n",
            ]
        )

        with respx.mock(assert_all_called=True) as router:
            router.post("http://mock-aether.local/v1/chat/completions").mock(
                return_value=httpx.Response(
                    200,
                    headers={"Content-Type": "text/event-stream"},
                    content=sse_body,
                )
            )

            with pytest.raises(AppError) as exc_info:
                await client.complete(
                    purpose="chat_main",
                    system_prompt="你是角色A",
                    messages=[{"role": "user", "content": "你好"}],
                    manifest={"slots": []},
                    character_id="char_a",
                )

            assert exc_info.value.code == "ERR_PSEUDO_SUCCESS_ERROR"
            assert exc_info.value.status_code == 502

        trace = await inspector.get_latest_chat_trace()
        assert trace is not None
        assert trace["status"] == "error"
        assert "ProviderAPIError" in trace["response_meta"]["pseudo_success_error"]

        # Also test plain HTTP 200 JSON {"error": ...} (non-SSE proxy error)
        with respx.mock(assert_all_called=True) as router:
            router.post("http://mock-aether.local/v1/chat/completions").mock(
                return_value=httpx.Response(
                    200,
                    json={"error": {"message": "upstream key invalid", "code": 401}},
                )
            )
            with pytest.raises(AppError) as exc_json:
                await client.complete(
                    purpose="chat_main",
                    system_prompt="你是角色A",
                    messages=[{"role": "user", "content": "再试一次"}],
                    manifest={"slots": []},
                    character_id="char_a",
                )
            assert exc_json.value.code == "ERR_PSEUDO_SUCCESS_ERROR"
            assert exc_json.value.status_code == 502
    finally:
        await db.close()


@_SKIP_WITHOUT_RESPX
@pytest.mark.asyncio
async def test_cross_chunk_single_byte_utf8_sse_zero_replacement_char(tmp_path: Path) -> None:
    settings, db, secrets, inspector, client = await _setup_env(tmp_path)
    try:
        await _seed_provider_and_route(db, secrets)

        target_text = "你好世界！窗外下了点小雨，进来喝杯热可可吧。"
        sse_raw = _make_sse_bytes(
            [
                {"choices": [{"delta": {"content": target_text[:8]}}]},
                {"choices": [{"delta": {"content": target_text[8:]}}]},
                "data: [DONE]\n\n",
            ]
        )
        single_byte_chunks = [bytes([b]) for b in sse_raw]

        with respx.mock(assert_all_called=True) as router:
            router.post("http://mock-aether.local/v1/chat/completions").mock(
                return_value=httpx.Response(
                    200,
                    headers={"Content-Type": "text/event-stream"},
                    stream=_ChunkedAsyncStream(single_byte_chunks),
                )
            )

            streamed_text: list[str] = []
            final_result = None
            async for chunk in client.stream_chat(
                purpose="chat_main",
                system_prompt="你是角色A",
                messages=[{"role": "user", "content": "外面下雨了"}],
                manifest={"slots": []},
                character_id="char_a",
            ):
                if chunk.kind == "content":
                    streamed_text.append(chunk.delta)
                elif chunk.kind == "done":
                    final_result = chunk.result

            assert final_result is not None
            assert final_result.content == target_text
            assert "".join(streamed_text) == target_text
            assert "\ufffd" not in final_result.content
    finally:
        await db.close()


@_SKIP_WITHOUT_RESPX
@pytest.mark.asyncio
async def test_aether_tunnel_english_cot_separation_and_inline_thought_tags(tmp_path: Path) -> None:
    settings, db, secrets, inspector, client = await _setup_env(tmp_path)
    try:
        await _seed_provider_and_route(db, secrets, is_aether_tunnel=True)

        sse_raw = _make_sse_bytes(
            [
                {
                    "choices": [
                        {
                            "delta": {
                                "reasoning_content": (
                                    "**Reviewing Current Context**\n"
                                    "The user is asking about dinner. I need to stay in character.\n\n"
                                    "哼，这家伙终于想起问晚饭吃什么了……"
                                )
                            }
                        }
                    ]
                },
                {"choices": [{"delta": {"content": "今晚做番茄牛腩好不好？"}}]},
                {"usage": {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70}},
                "data: [DONE]\n\n",
            ]
        )

        with respx.mock(assert_all_called=True) as router:
            router.post("http://mock-aether.local/v1/chat/completions").mock(
                return_value=httpx.Response(
                    200,
                    headers={"Content-Type": "text/event-stream"},
                    content=sse_raw,
                )
            )

            thought_chunks: list[str] = []
            final_result = None
            async for chunk in client.stream_chat(
                purpose="chat_main",
                system_prompt="你是角色A",
                messages=[{"role": "user", "content": "晚饭吃啥"}],
                manifest={"slots": []},
                character_id="char_a",
            ):
                if chunk.kind == "thought":
                    thought_chunks.append(chunk.delta)
                elif chunk.kind == "done":
                    final_result = chunk.result

            assert final_result is not None
            assert final_result.thought_content == "哼，这家伙终于想起问晚饭吃什么了……"
            assert "Reviewing Current Context" in final_result.raw_reasoning
            assert "Reviewing Current Context" not in "".join(thought_chunks)
            assert "哼，这家伙终于想起问晚饭吃什么了……" in "".join(thought_chunks)
            assert final_result.content == "今晚做番茄牛腩好不好？"
            assert final_result.usage["total_tokens"] == 70

        trace = await inspector.get_latest_chat_trace()
        assert trace is not None
        assert trace["status"] == "ok"
        assert "Reviewing Current Context" in trace["response_meta"]["raw_reasoning"]

        # Also test inline <thought>...</thought> tag split across SSE chunks
        split_tag_sse = _make_sse_bytes(
            [
                {"choices": [{"delta": {"content": "<tho"}}]},
                {"choices": [{"delta": {"content": "ught>偷偷看他一眼</thou"}}]},
                {"choices": [{"delta": {"content": "ght>菜快做好啦！"}}]},
                "data: [DONE]\n\n",
            ]
        )
        with respx.mock(assert_all_called=True) as router:
            router.post("http://mock-aether.local/v1/chat/completions").mock(
                return_value=httpx.Response(
                    200,
                    headers={"Content-Type": "text/event-stream"},
                    content=split_tag_sse,
                )
            )
            r_tag = await client.complete(
                purpose="chat_main",
                system_prompt="你是角色A",
                messages=[{"role": "user", "content": "菜好了吗"}],
                manifest={"slots": []},
                character_id="char_a",
            )
            assert r_tag.thought_content == "偷偷看他一眼"
            assert r_tag.content == "菜快做好啦！"
    finally:
        await db.close()


@_SKIP_WITHOUT_RESPX
@pytest.mark.asyncio
async def test_multimodal_wire_sanitization_and_rolling_eviction(tmp_path: Path) -> None:
    settings, db, secrets, inspector, client = await _setup_env(tmp_path)
    try:
        await _seed_provider_and_route(db, secrets, api_key="sk-secret-multimodal-7788")
        await db.set_config("trace_max_rows", 3)

        png_payload = b"\x89PNG\r\n\x1a\n" + b"A" * 256
        b64_img = base64.b64encode(png_payload).decode("ascii")
        data_uri = f"data:image/png;base64,{b64_img}"

        captured_request_bodies: list[dict[str, Any]] = []

        def _handler(request: httpx.Request) -> httpx.Response:
            captured_request_bodies.append(json.loads(request.content.decode("utf-8")))
            body = _make_sse_bytes(
                [
                    {"choices": [{"delta": {"content": "这是一张蓝色测试图。"}}]},
                    "data: [DONE]\n\n",
                ]
            )
            return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=body)

        with respx.mock(assert_all_called=True) as router:
            router.post("http://mock-aether.local/v1/chat/completions").mock(side_effect=_handler)

            trace_ids: list[str] = []
            for idx in range(5):
                res = await client.complete(
                    purpose="chat_main",
                    system_prompt="你是角色A",
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": f"第{idx}张图里有什么？"},
                                {"type": "image_url", "image_url": {"url": data_uri}},
                            ],
                        }
                    ],
                    manifest={"turn": idx},
                    character_id="char_a",
                )
                trace_ids.append(res.trace_id)

        # Verify actual outbound HTTP request received the REAL base64 image
        assert len(captured_request_bodies) == 5
        assert captured_request_bodies[0]["messages"][1]["content"][1]["image_url"]["url"] == data_uri

        # Verify rolling eviction kept only newest 3 rows
        traces = await inspector.list_traces(limit=20)
        assert len(traces) == 3
        assert [t["id"] for t in traces] == list(reversed(trace_ids[-3:]))

        # Verify wire_request_json omitted base64 and redacted Authorization header
        latest = traces[0]
        raw_wire_str = json.dumps(latest["wire_request"], ensure_ascii=False)
        assert b64_img not in raw_wire_str
        assert "sk-secret-multimodal-7788" not in raw_wire_str
        assert latest["wire_request"]["headers"]["Authorization"] == "[REDACTED]"
        omitted_val = latest["wire_request"]["body"]["messages"][1]["content"][1]["image_url"]["url"]
        assert omitted_val.startswith(f"[IMAGE_BASE64_OMITTED: mime=image/png, bytes={len(png_payload)}, sha256=")

        # Verify byte-budget eviction too
        await db.set_config("trace_max_rows", 100)
        await db.set_config("trace_max_bytes", 1200)
        new_tid = await inspector.record_trace(
            purpose="chat_main",
            character_id="char_a",
            provider_id="prov_aether",
            model_id="gemini-2.5-pro",
            manifest={"padding": "x" * 700},
            wire_request={"body": {"msg": "hello"}},
            response_meta={"status_code": 200},
            status="ok",
        )
        remaining = await inspector.list_traces(limit=20)
        assert len(remaining) == 1
        assert remaining[0]["id"] == new_tid
    finally:
        await db.close()


@_SKIP_WITHOUT_RESPX
@pytest.mark.asyncio
async def test_openai_responses_and_gemini_native_and_cancel_event(tmp_path: Path) -> None:
    settings, db, secrets, inspector, client = await _setup_env(tmp_path)
    try:
        # 1) OpenAI Responses protocol
        await _seed_provider_and_route(
            db,
            secrets,
            provider_id="prov_resp",
            name="Responses Provider",
            protocol="openai_responses",
            base_url="http://mock-resp.local/v1",
            api_key="sk-resp-1111",
            is_aether_tunnel=False,
            purpose="schedule_planner",
            model_id="gpt-5-mini",
        )
        resp_sse = (
            "event: response.reasoning_summary_text.delta\n"
            'data: {"type":"response.reasoning_summary_text.delta","delta":"先整理一下今日安排。"}\n\n'
            "event: response.output_text.delta\n"
            'data: {"type":"response.output_text.delta","delta":"{\\"ok\\": true}"}\n\n'
            "event: response.completed\n"
            'data: {"type":"response.completed","response":{"usage":{"input_tokens":10,"output_tokens":5}}}\n\n'
        ).encode("utf-8")

        # 2) Gemini Native protocol
        await _seed_provider_and_route(
            db,
            secrets,
            provider_id="prov_gem",
            name="Gemini Native",
            protocol="gemini_native",
            base_url="http://mock-gem.local/v1beta",
            api_key="goog-key-2222",
            is_aether_tunnel=False,
            purpose="backstage",
            model_id="gemini-2.5-flash",
        )
        gem_sse = _make_sse_bytes(
            [
                {
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {"text": "先想一下她会怎么接话。", "thought": True},
                                    {"text": "「今天咖啡馆的拿铁特别香呢。」"},
                                ]
                            }
                        }
                    ],
                    "usageMetadata": {
                        "promptTokenCount": 12,
                        "candidatesTokenCount": 15,
                        "totalTokenCount": 27,
                    },
                }
            ]
        )

        img_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\n1234").decode("ascii")
        with respx.mock(assert_all_called=True) as router:
            router.post("http://mock-resp.local/v1/responses").mock(
                return_value=httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=resp_sse)
            )
            router.post("http://mock-gem.local/v1beta/models/gemini-2.5-flash:streamGenerateContent?alt=sse").mock(
                return_value=httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=gem_sse)
            )

            r_resp = await client.complete(
                purpose="schedule_planner",
                system_prompt="你是日程规划器",
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "规划今天"},
                            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
                        ],
                    }
                ],
                manifest={"step": "plan"},
            )
            assert r_resp.thought_content == "先整理一下今日安排。"
            assert r_resp.content == '{"ok": true}'

            r_gem = await client.complete(
                purpose="backstage",
                system_prompt="你是幕后推演",
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "看图推演"},
                            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
                        ],
                    }
                ],
                manifest={"step": "backstage"},
            )
            assert r_gem.thought_content == "先想一下她会怎么接话。"
            assert r_gem.content == "「今天咖啡馆的拿铁特别香呢。」"
            assert r_gem.usage["total_tokens"] == 27

            gem_trace = await inspector.get_trace(r_gem.trace_id)
            assert gem_trace is not None
            assert gem_trace["wire_request"]["headers"]["x-goog-api-key"] == "[REDACTED]"
            inline_data = gem_trace["wire_request"]["body"]["contents"][0]["parts"][1]["inline_data"]["data"]
            assert inline_data.startswith("[IMAGE_BASE64_OMITTED: mime=image/png,")

        # 3) Mid-stream cancellation records aborted trace
        cancel_ev = asyncio.Event()
        two_chunks = [
            _make_sse_bytes([{"choices": [{"delta": {"content": "前半段"}}]}]),
            _make_sse_bytes([{"choices": [{"delta": {"content": "后半段"}}]}]),
        ]
        await _seed_provider_and_route(db, secrets, provider_id="prov_cancel", purpose="chat_main")
        with respx.mock(assert_all_called=True) as router:
            router.post("http://mock-aether.local/v1/chat/completions").mock(
                return_value=httpx.Response(
                    200,
                    headers={"Content-Type": "text/event-stream"},
                    stream=_ChunkedAsyncStream(two_chunks),
                )
            )
            with pytest.raises(asyncio.CancelledError):
                async for chunk in client.stream_chat(
                    purpose="chat_main",
                    system_prompt="sys",
                    messages=[{"role": "user", "content": "hi"}],
                    manifest={},
                    cancel_event=cancel_ev,
                ):
                    if chunk.kind == "content":
                        cancel_ev.set()

        aborted_trace = await inspector.get_latest_chat_trace()
        assert aborted_trace is not None
        assert aborted_trace["status"] == "aborted"
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 3. Providers & Model Routes FastAPI API tests (M1-03, M1-04)
# ---------------------------------------------------------------------------


def _build_providers_test_app(container: AppContainer, *, bypass_auth: bool = True) -> tuple[FastAPI, bool]:
    """Mount app.api.providers router; gracefully bridge auth.deps if peer module not yet present."""
    injected_stub = False
    try:
        from app.auth.deps import require_auth  # type: ignore[import-not-found]
    except ModuleNotFoundError:
        stub_mod = types.ModuleType("app.auth.deps")

        async def _stub_require_auth() -> dict[str, str]:
            return {"authenticated": "test"}

        def _stub_get_container(request: Any) -> AppContainer:
            return request.app.state.container

        stub_mod.require_auth = _stub_require_auth  # type: ignore[attr-defined]
        stub_mod.get_container = _stub_get_container  # type: ignore[attr-defined]
        sys.modules["app.auth.deps"] = stub_mod
        require_auth = _stub_require_auth
        injected_stub = True

    from app.api.providers import router as providers_router

    app = FastAPI()
    app.state.container = container

    @app.exception_handler(AppError)
    async def _handle_app_error(_request: Any, exc: AppError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content=exc.to_dict())

    if bypass_auth:
        app.dependency_overrides[require_auth] = lambda: {"authenticated": True}
    app.include_router(providers_router)
    return app, injected_stub


@_SKIP_WITHOUT_FASTAPI
@_SKIP_WITHOUT_RESPX
@pytest.mark.asyncio
async def test_providers_api_secret_isolation_probe_readonly_and_routes(tmp_path: Path) -> None:
    settings, db, secrets, inspector, llm_client = await _setup_env(tmp_path)
    container = AppContainer(
        settings=settings,
        db=db,
        secrets=secrets,
        wire_inspector=inspector,
        llm_client=llm_client,
    )
    app, injected_stub = _build_providers_test_app(container)

    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as api:
            # 1) Create main Aether tunnel provider with secret key
            secret_key = "sk-test-secret-9988"
            r_create = await api.post(
                "/api/providers",
                json={
                    "id": "prov_main",
                    "name": "兼容中转隧道",
                    "protocol": "openai_chat",
                    "base_url": "http://relay.example.com:8080/v1",
                    "api_key": secret_key,
                    "is_aether_tunnel": True,
                    "models": ["saved-only-model"],
                },
            )
            assert r_create.status_code == 201
            created = r_create.json()
            assert created["has_key"] is True
            assert created["key_hint"] == "****9988"
            assert "api_key" not in created
            assert "api_key_enc" not in created
            assert secret_key not in r_create.text

            # Create cheap utility provider
            r_cheap = await api.post(
                "/api/providers",
                json={
                    "id": "prov_cheap",
                    "name": "硅基流动小模型",
                    "protocol": "openai_chat",
                    "base_url": "http://mock-cheap.local/v1",
                    "api_key": "sk-cheap-5566",
                    "is_aether_tunnel": False,
                    "models": ["Qwen/Qwen2.5-7B-Instruct"],
                },
            )
            assert r_cheap.status_code == 201

            # 2) Verify DB ciphertext & zero plaintext on disk (M1-03)
            raw_row = await db.fetchone("SELECT api_key_enc, models_json FROM providers WHERE id = 'prov_main'")
            assert raw_row is not None
            assert raw_row["api_key_enc"].startswith(ENC_PREFIX)
            await db.conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            db_bytes = settings.db_path.read_bytes()
            assert secret_key.encode("utf-8") not in db_bytes

            # 3) GET /api/providers returns zero plaintext key
            r_list = await api.get("/api/providers")
            assert r_list.status_code == 200
            assert secret_key not in r_list.text
            assert "sk-cheap-5566" not in r_list.text
            provs = r_list.json()["providers"]
            assert len(provs) == 2
            for p in provs:
                assert "api_key" not in p
                assert "api_key_enc" not in p

            # 4) PUT /api/providers/{id}: keep key when api_key omitted, clear when clear_api_key=True
            r_upd = await api.put("/api/providers/prov_main", json={"name": "兼容中转主力"})
            assert r_upd.status_code == 200
            assert r_upd.json()["name"] == "兼容中转主力"
            assert r_upd.json()["has_key"] is True
            assert r_upd.json()["key_hint"] == "****9988"

            # 5) POST /api/providers/{id}/probe returns remote models & health WITHOUT mutating DB models_json (M1-04)
            with respx.mock(assert_all_called=True) as mock_http:
                mock_http.get("http://relay.example.com:8080/v1/models").mock(
                    return_value=httpx.Response(
                        200,
                        json={"data": [{"id": "remote-model-a"}, {"id": "remote-model-b"}]},
                    )
                )
                mock_http.get("http://relay.example.com:8080/health").mock(
                    return_value=httpx.Response(
                        200,
                        json={"status": "ok", "upstream_base_url": "http://127.0.0.1:2048/v1"},
                    )
                )

                r_probe = await api.post("/api/providers/prov_main/probe")
                assert r_probe.status_code == 200
                probe_data = r_probe.json()
                assert probe_data["ok"] is True
                assert probe_data["models"] == ["remote-model-a", "remote-model-b"]
                assert probe_data["health"]["ok"] is True

            after_probe_row = await db.fetchone("SELECT models_json FROM providers WHERE id = 'prov_main'")
            assert after_probe_row is not None
            assert json.loads(after_probe_row["models_json"]) == ["saved-only-model"]

            # 6) Model routes: 14 fixed routes + invalid purpose rejected + apply-utility-default does not touch chat_main
            r_routes = await api.get("/api/model-routes")
            assert r_routes.status_code == 200
            routes = r_routes.json()["routes"]
            assert [r["purpose"] for r in routes] == [
                "chat_main",
                "utility_default",
                "decision_default",
                "air_judge_a",
                "air_judge_b",
                "schedule_planner",
                "schedule_revisor",
                "memory_summarizer",
                "persona_judge",
                "backstage",
                "chat_image_prompt",
                "chat_assist",
                "embedding",
                "rerank",
            ]

            r_bad = await api.put(
                "/api/model-routes",
                json={"purpose": "nonexistent_purpose", "provider_id": "prov_main", "model_id": "x"},
            )
            assert r_bad.status_code == 400
            assert r_bad.json()["error"]["code"] == "ERR_INVALID_ROUTE_PURPOSE"

            # Verify chat_main does NOT fall back to utility_default
            await api.put(
                "/api/model-routes",
                json={
                    "routes": [
                        {
                            "purpose": "utility_default",
                            "provider_id": "prov_cheap",
                            "model_id": "Qwen/Qwen2.5-7B-Instruct",
                            "params": {"temperature": 0.2},
                        }
                    ]
                },
            )
            with pytest.raises(AppError) as uncfg_err:
                await llm_client.resolve_route("chat_main")
            assert uncfg_err.value.code == "ERR_MODEL_ROUTE_UNCONFIGURED"

            # While utility purpose DOES automatically fall back to utility_default
            fb_prov, fb_model, fb_params = await llm_client.resolve_route("schedule_revisor")
            assert fb_prov["id"] == "prov_cheap"
            assert fb_model == "Qwen/Qwen2.5-7B-Instruct"
            assert fb_params["temperature"] == 0.2

            # Also bind air_judge_a to a dedicated decision provider while keeping air_judge_b unset
            r_dec_prov = await api.post(
                "/api/providers",
                json={
                    "id": "prov_decision",
                    "name": "专职决策模型",
                    "protocol": "decision_systemone",
                    "base_url": "http://mock-decision.local/v1",
                    "api_key": "sk-decision-7788",
                    "models": ["jev-latest"],
                },
            )
            assert r_dec_prov.status_code == 201

            # Now configure chat_main + air_judge_a explicitly and call apply-utility-default
            r_set_main = await api.put(
                "/api/model-routes",
                json={
                    "routes": [
                        {
                            "purpose": "chat_main",
                            "provider_id": "prov_main",
                            "model_id": "saved-only-model",
                        },
                        {
                            "purpose": "air_judge_a",
                            "provider_id": "prov_decision",
                            "model_id": "jev-latest",
                        },
                    ]
                },
            )
            assert r_set_main.status_code == 200

            r_apply = await api.post("/api/model-routes/apply-utility-default")
            assert r_apply.status_code == 200
            apply_payload = r_apply.json()
            applied_routes = {r["purpose"]: r for r in apply_payload["routes"]}

            expected_utility_text_purposes = (
                "schedule_planner",
                "schedule_revisor",
                "memory_summarizer",
                "persona_judge",
                "backstage",
                "chat_image_prompt",
                "chat_assist",
            )
            assert set(apply_payload["applied_purposes"]) == set(expected_utility_text_purposes)
            assert apply_payload["applied_count"] == len(expected_utility_text_purposes)
            assert "air_judge_a" not in apply_payload["applied_purposes"]
            assert "air_judge_b" not in apply_payload["applied_purposes"]
            assert {"air_judge_a", "air_judge_b", "embedding", "rerank"} <= set(apply_payload["skipped_purposes"])

            assert applied_routes["chat_main"]["provider_id"] == "prov_main"
            assert applied_routes["chat_main"]["model_id"] == "saved-only-model"
            assert applied_routes["embedding"]["provider_id"] is None
            assert applied_routes["rerank"]["provider_id"] is None
            # Dedicated decision routes MUST NEVER be overwritten or polluted by apply-utility-default
            assert applied_routes["air_judge_a"]["provider_id"] == "prov_decision"
            assert applied_routes["air_judge_a"]["model_id"] == "jev-latest"
            assert applied_routes["air_judge_b"]["provider_id"] is None
            assert applied_routes["air_judge_b"]["model_id"] is None

            for p_name in expected_utility_text_purposes:
                assert applied_routes[p_name]["provider_id"] == "prov_cheap"
                assert applied_routes[p_name]["model_id"] == "Qwen/Qwen2.5-7B-Instruct"

            # 7) Disabled provider rejected by resolve_route
            r_disable = await api.put("/api/providers/prov_main", json={"enabled": False})
            assert r_disable.status_code == 200
            assert r_disable.json()["enabled"] is False
            with pytest.raises(AppError) as disabled_err:
                await llm_client.resolve_route("chat_main")
            assert disabled_err.value.code == "ERR_MODEL_ROUTE_UNCONFIGURED"

            # 8) Clear API key & delete provider
            r_clear = await api.put("/api/providers/prov_main", json={"clear_api_key": True})
            assert r_clear.status_code == 200
            assert r_clear.json()["has_key"] is False
            assert r_clear.json()["key_hint"] is None

            r_del = await api.delete("/api/providers/prov_main")
            assert r_del.status_code == 200
            assert r_del.json()["ok"] is True
    finally:
        if injected_stub:
            sys.modules.pop("app.auth.deps", None)
        await db.close()


@_SKIP_WITHOUT_FASTAPI
@pytest.mark.asyncio
async def test_providers_api_requires_auth_when_unauthenticated(tmp_path: Path) -> None:
    from app.auth.service import AuthService

    settings, db, secrets, inspector, llm_client = await _setup_env(tmp_path)
    auth_service = AuthService(db, settings)
    container = AppContainer(
        settings=settings,
        db=db,
        secrets=secrets,
        auth_service=auth_service,
        wire_inspector=inspector,
        llm_client=llm_client,
    )
    app, injected_stub = _build_providers_test_app(container, bypass_auth=False)
    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as api:
            resp = await api.get("/api/providers")
            assert resp.status_code == 401
            assert resp.json()["error"]["code"] == "ERR_UNAUTHORIZED"
    finally:
        if injected_stub:
            sys.modules.pop("app.auth.deps", None)
        await db.close()
