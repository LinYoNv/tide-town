"""Regression tests verifying proactive judge/draft & TV digest/STT omit hardcoded small max_tokens.

External LLM / HTTP endpoints use deterministic in-memory doubles explicitly marked ``[STUB]``.
All SQLite route storage, PersonaJudge, BackgroundLifeScheduler, TvDigestEngine, SttAdapter,
and LLMClient wire-request assembly execute against real production code.
"""

from __future__ import annotations

import asyncio
import base64
import json
import struct
import zlib
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import pytest

from app.config import AppError, Settings
from app.db.crypto import SecretManager
from app.db.database import Database, utc_now_iso
from app.db.migrations import run_migrations
from app.llm.client import LLMClient, LLMResult, ResolvedRoute
from app.llm.wire_inspector import WireInspector
from app.proactive.persona_judge import (
    DEFAULT_PERSONA_JUDGE_MAX_TOKENS,
    PersonaJudge,
)
from app.tv.digest import TvDigestEngine
from app.tv.models import DanmakuPeak, TimelineCue, TvConfig, TvMediaItem
from app.tv.stt import SttAdapter
from app.world.background_life import (
    DEFAULT_PROACTIVE_DRAFT_TIMEOUT_SECONDS,
    BackgroundLifeScheduler,
)
from app.world.schedule_service import ScheduleService

TZ = ZoneInfo("Asia/Shanghai")
TEST_PASSWORD = "OutputLimitTestPass!2026"
_FORBIDDEN_OUTPUT_LIMIT_KEYS = ("max_tokens", "max_output_tokens", "maxOutputTokens")


def _make_png_data_uri(width: int = 16, height: int = 12) -> str:
    """Build a valid minimal RGB PNG data URI for vision digest tests."""

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    raw_scanlines = (bytes([0]) + bytes((180, 120, 90)) * width) * height
    idat = zlib.compress(raw_scanlines, level=0)
    png_bytes = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")


def _assert_no_output_limit_keys(mapping: dict[str, Any], *, context: str) -> None:
    for key in _FORBIDDEN_OUTPUT_LIMIT_KEYS:
        assert key not in mapping, f"{context}: unexpected hardcoded output cap key {key!r} in {mapping!r}"


class _RecordingLLMClient:
    """In-memory LLMClient spy [STUB] recording exact params and kwargs passed by callers."""

    def __init__(
        self,
        responses: list[str | dict[str, Any] | Exception],
        *,
        route_identities: dict[str, tuple[str, str]] | None = None,
        db: Database | None = None,
    ) -> None:
        self._responses = list(responses)
        self._route_identities = dict(route_identities or {})
        self.db = db
        self.calls: list[dict[str, Any]] = []

    async def resolve_route(self, purpose: str) -> ResolvedRoute:
        if purpose in self._route_identities:
            pid, mid = self._route_identities[purpose]
            return ResolvedRoute(
                provider={"id": pid, "name": pid, "protocol": "openai_chat", "base_url": "https://stub.invalid"},
                model_id=mid,
                params={},
            )
        raise AppError("ERR_MODEL_ROUTE_UNCONFIGURED", f"route {purpose} not configured", status_code=400)

    async def resolve_explicit_route(
        self,
        provider_id: str,
        provider_key_id: str | None,
        model_id: str,
        *,
        purpose: str = "utility_default",
    ) -> ResolvedRoute:
        return ResolvedRoute(
            provider={
                "id": provider_id,
                "name": provider_id,
                "protocol": "gemini_native",
                "base_url": "https://stub.invalid",
            },
            model_id=model_id,
            params={},
            provider_key_id=provider_key_id,
        )

    async def complete(
        self,
        *,
        purpose: str,
        system_prompt: str,
        messages: list[dict[str, Any]],
        manifest: Any = None,
        character_id: str | None = None,
        params: dict[str, Any] | None = None,
        cancel_event: asyncio.Event | None = None,
        disable_thinking: bool | None = None,
        allow_fallback: bool = True,
        route_override: ResolvedRoute | None = None,
    ) -> LLMResult:
        self.calls.append(
            {
                "purpose": purpose,
                "system_prompt": system_prompt,
                "messages": messages,
                "manifest": manifest,
                "character_id": character_id,
                "params": dict(params) if params is not None else None,
                "disable_thinking": disable_thinking,
                "allow_fallback": allow_fallback,
                "route_override": route_override,
            }
        )
        if not self._responses:
            raise AssertionError("Unexpected extra LLM call in test")
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        content = json.dumps(nxt, ensure_ascii=False) if isinstance(nxt, dict) else str(nxt)
        return LLMResult(
            content=content,
            thought_content="",
            raw_reasoning="",
            trace_id=f"tr_outlim_{len(self.calls)}",
            provider_id="p_stub",
            model_id=f"model_{purpose}",
        )


class _RecordingWSHub:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    async def broadcast(self, event_type: str, payload: dict[str, Any]) -> None:
        self.events.append((event_type, payload))


async def _init_db(tmp_path: Path) -> tuple[Settings, Database, SecretManager]:
    settings = Settings(data_dir=tmp_path / "data", admin_password=TEST_PASSWORD)
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    await run_migrations(db)
    secrets = SecretManager(settings.secret_path)
    return settings, db, secrets


async def _seed_provider(
    db: Database,
    secrets: SecretManager,
    *,
    provider_id: str,
    protocol: str,
    base_url: str,
    api_key: str = "sk-stub-test-only",
) -> None:
    now = utc_now_iso()
    enc = secrets.encrypt(api_key) if api_key else None
    await db.execute_write(
        """
        INSERT INTO providers (id, name, protocol, base_url, api_key_enc, enabled, created_at, updated_at)
        VALUES (?, ?, ?, ?, ?, 1, ?, ?)
        """,
        (provider_id, f"Provider {provider_id}", protocol, base_url, enc, now, now),
    )


async def _set_route(
    db: Database,
    *,
    purpose: str,
    provider_id: str | None,
    model_id: str | None,
    params: dict[str, Any] | None = None,
) -> None:
    now = utc_now_iso()
    params_json = json.dumps(params or {}, ensure_ascii=False)
    await db.execute_write(
        """
        INSERT INTO model_routes (purpose, provider_id, model_id, params_json, updated_at)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(purpose) DO UPDATE SET
          provider_id = excluded.provider_id,
          model_id = excluded.model_id,
          params_json = excluded.params_json,
          updated_at = excluded.updated_at
        """,
        (purpose, provider_id, model_id, params_json, now),
    )


# ---------------------------------------------------------------------------
# 1. PersonaJudge: default omits max_tokens + disable_thinking=True; explicit override preserved
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_persona_judge_default_omits_max_tokens_and_respects_explicit_override(tmp_path: Path) -> None:
    assert DEFAULT_PERSONA_JUDGE_MAX_TOKENS == 256

    settings = Settings(data_dir=tmp_path / "data", admin_password=TEST_PASSWORD)
    settings.ensure_data_dirs()

    ok_verdict = {"decision": "send", "score": 88, "reason": "语气自然且契合当前情境"}
    stub_llm = _RecordingLLMClient([ok_verdict, ok_verdict, ok_verdict, ok_verdict, ok_verdict])

    # 1a) Default PersonaJudge sets safe max_tokens=256 (preventing thinking-model stalls) and disable_thinking=True
    default_judge = PersonaJudge(llm_client=stub_llm, settings=settings, timeout_seconds=5.0)
    assert default_judge.max_tokens == 256
    verdict_default = await default_judge.evaluate(
        character_id="char_alpha",
        character_name="测试居民甲",
        draft="窗外起风了，你那边忙完了吗？",
        intent="life",
    )
    assert verdict_default.allow is True
    default_params = stub_llm.calls[0]["params"]
    assert isinstance(default_params, dict)
    assert default_params["max_tokens"] == 256
    assert "max_output_tokens" not in default_params
    assert default_params["temperature"] == 0.0
    assert default_params["timeout_s"] == 5.0
    assert default_params["disable_thinking"] is True

    # 1b) Explicit max_tokens=2048 is forwarded without being clamped down to 512
    override_judge = PersonaJudge(llm_client=stub_llm, settings=settings, max_tokens=2048, timeout_seconds=5.0)
    assert override_judge.max_tokens == 2048
    verdict_override = await override_judge.evaluate(
        character_id="char_alpha",
        character_name="测试居民甲",
        draft="顺路经过书店想起你提过的那本画册。",
        intent="life",
    )
    assert verdict_override.allow is True
    override_params = stub_llm.calls[1]["params"]
    assert isinstance(override_params, dict)
    assert override_params["max_tokens"] == 2048
    assert "max_output_tokens" not in override_params
    assert override_params["disable_thinking"] is True

    # 1c) Small positive explicit override respects the 32-token floor
    floor_judge = PersonaJudge(llm_client=stub_llm, settings=settings, max_tokens=12, timeout_seconds=5.0)
    assert floor_judge.max_tokens == 32
    await floor_judge.evaluate(
        character_id="char_alpha",
        character_name="测试居民甲",
        draft="晚安，早点休息。",
        intent="care",
    )
    assert stub_llm.calls[2]["params"]["max_tokens"] == 32

    # 1d) Explicit None / non-positive / bool values normalize to None (no output cap forwarded)
    none_judge = PersonaJudge(llm_client=stub_llm, settings=settings, max_tokens=None, timeout_seconds=5.0)
    assert none_judge.max_tokens is None
    zero_judge = PersonaJudge(llm_client=stub_llm, settings=settings, max_tokens=0, timeout_seconds=5.0)
    assert zero_judge.max_tokens is None
    bool_judge = PersonaJudge(llm_client=stub_llm, settings=settings, max_tokens=True, timeout_seconds=5.0)
    assert bool_judge.max_tokens is None
    await zero_judge.evaluate(
        character_id="char_alpha",
        character_name="测试居民甲",
        draft="今天云很好看。",
        intent="life",
    )
    _assert_no_output_limit_keys(stub_llm.calls[3]["params"], context="PersonaJudge max_tokens=0")
    await none_judge.evaluate(
        character_id="char_alpha",
        character_name="测试居民甲",
        draft="晚风刚好。",
        intent="life",
    )
    _assert_no_output_limit_keys(stub_llm.calls[4]["params"], context="PersonaJudge max_tokens=None")


@pytest.mark.asyncio
async def test_persona_judge_wire_request_uses_native_limit_and_respects_route_params_json(tmp_path: Path) -> None:
    """Verify real LLMClient wire body omits output caps by default while preserving route params_json [STUB]."""
    settings, db, secrets = await _init_db(tmp_path)
    captured_bodies: list[dict[str, Any]] = []

    async def _mock_transport(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_bodies.append(body)
        if ":generateContent" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "content": {
                                "role": "model",
                                "parts": [
                                    {
                                        "text": json.dumps(
                                            {"decision": "send", "score": 90, "reason": "自然贴合"},
                                            ensure_ascii=False,
                                        )
                                    }
                                ],
                            }
                        }
                    ]
                },
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(
                                {"decision": "send", "score": 86, "reason": "自然贴合"},
                                ensure_ascii=False,
                            ),
                        }
                    }
                ]
            },
        )

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(_mock_transport))
    try:
        await _seed_provider(
            db,
            secrets,
            provider_id="p_gem",
            protocol="gemini_native",
            base_url="https://gem.stub.invalid",
        )
        await _seed_provider(
            db,
            secrets,
            provider_id="p_oai",
            protocol="openai_chat",
            base_url="https://oai.stub.invalid/v1",
        )
        llm_client = LLMClient(
            db=db,
            secrets=secrets,
            wire_inspector=WireInspector(db, settings),
            settings=settings,
            http_client=http_client,
        )
        judge = PersonaJudge(llm_client=llm_client, settings=settings, timeout_seconds=5.0)

        # Case 1: Gemini route with empty params_json -> applies safe default maxOutputTokens=256 and thinkingBudget=0
        await _set_route(
            db,
            purpose="persona_judge",
            provider_id="p_gem",
            model_id="gemini-2.5-flash",
            params={"stream": False},
        )
        verdict_gem = await judge.evaluate(
            character_id="char_alpha",
            character_name="测试居民甲",
            draft="外面刚停雨，空气凉丝丝的。",
            intent="life",
        )
        assert verdict_gem.allow is True
        gem_body = captured_bodies[0]
        _assert_no_output_limit_keys(gem_body, context="Gemini wire root")
        gem_gen_cfg = gem_body.get("generationConfig", {})
        assert gem_gen_cfg.get("maxOutputTokens") == 256
        assert gem_gen_cfg.get("thinkingConfig") == {"thinkingBudget": 0}

        # Case 2: OpenAI route with explicit route params_json {"max_tokens": 4096} -> preserved (not clobbered by default 256)
        await _set_route(
            db,
            purpose="persona_judge",
            provider_id="p_oai",
            model_id="gpt-route-test",
            params={"stream": False, "max_tokens": 4096},
        )
        verdict_oai = await judge.evaluate(
            character_id="char_alpha",
            character_name="测试居民甲",
            draft="等会儿打算泡杯热茶继续看书。",
            intent="life",
        )
        assert verdict_oai.allow is True
        oai_body = captured_bodies[1]
        assert oai_body.get("max_tokens") == 4096

        # Case 3: Explicit max_tokens=None opt-out omits output cap on Gemini wire generationConfig
        uncapped_judge = PersonaJudge(
            llm_client=llm_client,
            settings=settings,
            max_tokens=None,
            timeout_seconds=5.0,
        )
        await _set_route(
            db,
            purpose="persona_judge",
            provider_id="p_gem",
            model_id="gemini-2.5-flash",
            params={"stream": False},
        )
        verdict_uncapped = await uncapped_judge.evaluate(
            character_id="char_alpha",
            character_name="测试居民甲",
            draft="风里带着点青草味。",
            intent="life",
        )
        assert verdict_uncapped.allow is True
        _assert_no_output_limit_keys(
            captured_bodies[2].get("generationConfig", {}),
            context="Gemini wire generationConfig (explicit max_tokens=None)",
        )
    finally:
        await http_client.aclose()
        await db.close()


# ---------------------------------------------------------------------------
# 2. BackgroundLifeScheduler: proactive dynamic draft omits max_tokens
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_background_life_proactive_draft_omits_max_tokens(tmp_path: Path) -> None:
    settings, db, _secrets = await _init_db(tmp_path)
    try:
        now = utc_now_iso()
        await db.execute_write(
            """
            INSERT INTO characters (id, name, short_bio, persona_text, enabled, created_at, updated_at)
            VALUES ('char_alpha', '测试居民甲', '安静温和的书店常客', '<Role_Profile>喜欢雨天读散文与喝热茶。</Role_Profile>', 1, ?, ?)
            """,
            (now, now),
        )
        await db.execute_write(
            """
            INSERT INTO character_states (character_id, room_id, sleep_state, mood_updated_at, updated_at)
            VALUES ('char_alpha', 'home_living', 'awake', ?, ?)
            """,
            (now, now),
        )

        # First purpose (utility_default) fails -> falls back to backstage; verify BOTH omit max_tokens
        stub_llm = _RecordingLLMClient(
            [
                AppError("ERR_MODEL_ROUTE_UNCONFIGURED", "utility_default unconfigured", status_code=400),
                "窗外起了微风，你在忙手头的事吗？",
            ],
            db=db,
        )
        ws_hub = _RecordingWSHub()
        schedule_service = ScheduleService(db=db, settings=settings, llm_client=stub_llm, ws_hub=ws_hub)
        scheduler = BackgroundLifeScheduler(
            db=db,
            settings=settings,
            schedule_service=schedule_service,
            ws_hub=ws_hub,
            llm_client=stub_llm,
        )

        draft = await scheduler._draft_proactive_message(
            char_info={
                "id": "char_alpha",
                "name": "测试居民甲",
                "short_bio": "安静温和的书店常客",
                "persona_text": "<Role_Profile>喜欢雨天读散文与喝热茶。</Role_Profile>",
            },
            intent="life",
            natural_room="客厅",
            activity_text="靠窗整理书签",
            weather_text="微阴",
            context_summary="午后闲暇",
            has_execution_receipt=False,
            local_dt=datetime(2026, 12, 14, 15, 0, tzinfo=TZ),
        )

        assert draft == "窗外起了微风，你在忙手头的事吗？"
        assert [c["purpose"] for c in stub_llm.calls] == ["utility_default", "backstage"]
        for call in stub_llm.calls:
            params = call["params"]
            assert isinstance(params, dict)
            _assert_no_output_limit_keys(params, context=f"proactive_draft ({call['purpose']})")
            assert params["temperature"] == 0.75
            assert params["timeout_s"] == DEFAULT_PROACTIVE_DRAFT_TIMEOUT_SECONDS
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 3. TvDigestEngine: vision, text-only, and live-frame digest omit max_tokens & keep disable_thinking=True
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_tv_digest_engine_omits_max_tokens_and_preserves_disable_thinking(tmp_path: Path) -> None:
    _settings, db, secrets = await _init_db(tmp_path)
    try:
        await _seed_provider(
            db,
            secrets,
            provider_id="p_tv",
            protocol="openai_chat",
            base_url="https://tv.stub.invalid/v1",
        )
        await _set_route(db, purpose="schedule_revisor", provider_id=None, model_id=None)
        await _set_route(db, purpose="utility_default", provider_id="p_tv", model_id="tv-vlm-model")

        digest_json = json.dumps(
            {
                "summary": "短片展示了海边灯塔从黄昏到入夜的光影变化。",
                "visual_highlights": ["海面映出橘色晚霞"],
                "spoken_points": ["入夜后灯塔主灯准时点亮"],
                "timeline": [{"at_sec": 15, "text": "晚霞铺满海面", "kind": "scene"}],
            },
            ensure_ascii=False,
        )
        stub_llm = _RecordingLLMClient(
            [
                digest_json,  # Pass 1: vision_and_text
                digest_json,  # Pass 2: text_only
                "远处的灯塔旋转投出光束，浪花在礁石边泛起白沫。",  # Live frame
            ],
            route_identities={"utility_default": ("p_tv", "tv-vlm-model")},
            db=db,
        )
        engine = TvDigestEngine(db=db, secrets=secrets, llm_client=stub_llm)
        item = TvMediaItem(
            item_id="media_001",
            source_kind="bilibili",
            title="海边灯塔延时摄影",
            description="记录傍晚到深夜的海岸与灯塔光束。",
            duration_sec=120.0,
            playback_mode="proxy_video",
        )
        cfg = TvConfig(enabled=True)

        # 3a) Vision + text multimodal digest
        vision_digest = await engine.build_media_digest(
            item,
            subtitle_cues=[TimelineCue(at_sec=10.0, text="天色慢慢暗下来了", kind="subtitle")],
            danmaku_peaks=[DanmakuPeak(start_sec=0.0, end_sec=30.0, count=8, highlights=["好治愈"])],
            danmaku_summary="全片高频：好治愈×8",
            cover_data_uri=_make_png_data_uri(32, 24),
            config=cfg,
        )
        assert vision_digest.understanding_level == "vision_and_text"

        # 3b) Pure text digest (no cover image)
        text_digest = await engine.build_media_digest(
            item,
            subtitle_cues=[TimelineCue(at_sec=10.0, text="天色慢慢暗下来了", kind="subtitle")],
            danmaku_peaks=[DanmakuPeak(start_sec=0.0, end_sec=30.0, count=8, highlights=["好治愈"])],
            danmaku_summary="全片高频：好治愈×8",
            cover_data_uri=None,
            config=cfg,
        )
        assert text_digest.understanding_level == "text_only"

        # 3c) Live frame digest
        live_note, live_level, live_reason = await engine.digest_live_frame(
            image_data_uri=_make_png_data_uri(32, 24),
            current_time_sec=36.0,
            prev_notes=[],
            title="海边灯塔延时摄影",
            app_label="演示频道",
            subtitle_excerpt=None,
            config=cfg,
        )
        assert live_level == "vision_live"
        assert live_reason is None
        assert "灯塔" in live_note

        assert len(stub_llm.calls) == 3
        expected_timeouts = [45.0, 35.0, 30.0]
        labels = ["tv_media_digest_vision", "tv_media_digest_text", "tv_live_frame"]
        for call, expected_timeout, label in zip(stub_llm.calls, expected_timeouts, labels, strict=True):
            params = call["params"]
            assert isinstance(params, dict)
            _assert_no_output_limit_keys(params, context=label)
            assert params["temperature"] == 0.2
            assert params["timeout_s"] == expected_timeout
            assert call["disable_thinking"] is True
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 4. SttAdapter: Gemini path (llm_client & direct HTTP fallback) omits max_tokens & keeps disable_thinking=True
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_tv_stt_gemini_omits_max_tokens_and_preserves_disable_thinking(tmp_path: Path) -> None:
    _settings, db, secrets = await _init_db(tmp_path)
    try:
        await _seed_provider(
            db,
            secrets,
            provider_id="p_gem_stt",
            protocol="gemini_native",
            base_url="https://gem-stt.stub.invalid",
        )
        stt_cfg = TvConfig(
            stt_enabled=True,
            stt_provider_id="p_gem_stt",
            stt_model_id="gemini-2.5-flash",
        )

        # 4a) Gemini path via llm_client.complete(..., route_override=...)
        stub_llm = _RecordingLLMClient(["这段旁白讲解得很清楚"], db=db)
        adapter_via_client = SttAdapter(db=db, secrets=secrets, llm_client=stub_llm)
        res_client = await adapter_via_client.transcribe(
            audio_bytes=b"OggS-test-audio-clip",
            mime_type="audio/webm;codecs=opus",
            config=stt_cfg,
        )
        assert res_client.status == "ok"
        assert res_client.text == "这段旁白讲解得很清楚"
        assert len(stub_llm.calls) == 1
        stt_call = stub_llm.calls[0]
        assert isinstance(stt_call["params"], dict)
        _assert_no_output_limit_keys(stt_call["params"], context="SttAdapter Gemini llm_client")
        assert stt_call["params"]["temperature"] == 0.0
        assert stt_call["params"]["timeout_s"] == adapter_via_client._timeout_s
        assert stt_call["disable_thinking"] is True
        assert stt_call["allow_fallback"] is False
        assert stt_call["route_override"] is not None

        # 4b) Gemini direct HTTP compatibility path (when llm_client is absent)
        captured_direct_bodies: list[dict[str, Any]] = []

        async def _direct_handler(request: httpx.Request) -> httpx.Response:
            captured_direct_bodies.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "content": {
                                "role": "model",
                                "parts": [{"text": "现场响起了轻快的钢琴伴奏"}],
                            }
                        }
                    ]
                },
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(_direct_handler)) as mock_http:
            adapter_direct = SttAdapter(db=db, secrets=secrets, llm_client=None, http_client=mock_http)
            res_direct = await adapter_direct.transcribe(
                audio_bytes=b"OggS-test-audio-clip-2",
                mime_type="audio/webm",
                config=stt_cfg,
            )
        assert res_direct.status == "ok"
        assert res_direct.text == "现场响起了轻快的钢琴伴奏"
        assert len(captured_direct_bodies) == 1
        direct_body = captured_direct_bodies[0]
        _assert_no_output_limit_keys(direct_body, context="SttAdapter direct HTTP root")
        gen_cfg = direct_body.get("generationConfig", {})
        _assert_no_output_limit_keys(gen_cfg, context="SttAdapter direct HTTP generationConfig")
        assert gen_cfg.get("temperature") == 0.0
    finally:
        await db.close()
