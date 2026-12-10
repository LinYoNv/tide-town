"""Comprehensive pytest suite for Track C: proactive voice & timed <voice sec="N"> virtual tool.

Covers the full end-to-end pipeline against real local SQLite (`Database` + `run_migrations`),
real `TTSCacheService`, real `PromptComposer`, real `TimelineService`, real `TurnOrchestrator`,
and real FastAPI `TestClient` routes (`/api/tts/config`, `/api/chat/timeline`, `/api/audio/{id}`):

1. Audio duration probing (WAV/MP3/Ogg Opus + malformed), speech duration estimation & speed
   clamping (`[0.85, 1.20]` relative, `[0.70, 1.40]` absolute), `clamp_voice_text` emotion-tag
   preservation, `preprocess_tts_text` `<voice>` shell stripping, `TTSCacheService` 5 new config
   fields + boundary rejection, empty `tts_voice_id` default-voice fallback vs rejection, and
   lazy `duration_ms` backfill on legacy cache hits.
2. Zero-latency explicit voice intent detection (positives, negatives, duration clamping,
   temporal-offset guard) and `StreamingVoiceTagSplitter` (char-by-char, cross-chunk tags,
   case/quote variants, text+voice, pure-voice, emotion tags, literal `<` preservation).
3. KV-Cache zero-breakage in `PromptComposer` (byte-identical SHA-256 `static_prefix` across all
   4 `voice_directive` modes) and natural Chinese voice history markers without `<voice>` XML leak.
4. `TurnOrchestrator` end-to-end orchestration & API contracts: explicit voice + `auto_voice_in_phone`
   zero double billing, zero `<voice` delta leakage, L3 fallback when LLM omits `<voice>`, proactive
   cooldown enforcement + explicit bypass + prohibition suppression, non-silent failure broadcasting
   (`message.audio_failed` + warning log), `PUT/GET /api/tts/config` 5 fields, and
   `GET /api/chat/timeline` audio metadata + refresh-persistent `metadata.voice_only`.

Note: Only external LLM streaming and Fish Audio HTTP TTS endpoints are stubbed (`[STUB]`),
returning real spec-compliant WAV/MP3/Ogg Opus binary audio.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import struct
import threading
import wave
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, AsyncIterator, Callable
from zoneinfo import ZoneInfo

import pytest

from app.auth.service import AuthService
from app.chat.timeline_service import TimelineService
from app.chat.turn_orchestrator import TurnOrchestrator
from app.chat.voice_tag import (
    VOICE_MAX_CHARS_DEFAULT,
    VOICE_MAX_SECONDS_DEFAULT,
    VOICE_META_CONFIG_KEY,
    VOICE_MIN_SECONDS,
    StreamingVoiceTagSplitter,
    detect_explicit_voice_request,
    is_voice_prohibited_request,
    parse_voice_tags,
)
from app.config import AppError, Settings
from app.db.crypto import SecretManager
from app.db.database import Database, utc_now_iso
from app.db.migrations import run_migrations
from app.prompt.composer import (
    VOICE_TOOL_STATIC_SPEC,
    PromptComposer,
    format_voice_directive,
)
from app.prompt.templates import AETHER_LIVE_BLOCK_RE, split_system_like_aether_8320
from app.runtime import AppContainer
from app.tts.base import (
    TTSProvider,
    TTSRequest,
    TTSResult,
    clamp_voice_text,
    compute_target_speed_for_duration,
    estimate_speech_duration_sec,
    preprocess_tts_text,
    probe_audio_duration_ms,
)
from app.tts.cache import TTSCacheService

try:
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse
    from fastapi.testclient import TestClient

    from app.api import auth as auth_api
    from app.api import characters as characters_api
    from app.api import chat as chat_api
    from app.api import tts as tts_api

    _HAS_FASTAPI = True
except ImportError:  # pragma: no cover - allows non-HTTP tests on minimal local Python
    _HAS_FASTAPI = False

_SKIP_WITHOUT_FASTAPI = pytest.mark.skipif(
    not _HAS_FASTAPI,
    reason="fastapi not installed in local environment",
)

TEST_PASSWORD = "VoiceToolTestPassword!2026"
SH_TZ = ZoneInfo("Asia/Shanghai")


# ---------------------------------------------------------------------------
# Spec-compliant real binary audio generators (WAV / MP3 / Ogg Opus)
# ---------------------------------------------------------------------------


def _make_wav_bytes(duration_ms: int, *, sample_rate: int = 16000) -> bytes:
    """Generate genuine 16-bit mono PCM WAV bytes with exact duration ``duration_ms``."""
    num_frames = int(round((duration_ms / 1000.0) * sample_rate))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * num_frames)
    return buf.getvalue()


def _make_mp3_cbr_bytes(frame_count: int = 100, *, with_id3v2: bool = False) -> tuple[bytes, int]:
    """Generate genuine MPEG-1 Layer III 128 kbps 44.1 kHz CBR frames + expected duration_ms."""
    # Header: 0xFF 0xFB (MPEG-1, Layer 3, no CRC), 0x90 (128 kbps, 44100 Hz, pad=0), 0x00 (stereo)
    # frame_len = (144 * 128000) // 44100 = 417 bytes; samples_per_frame = 1152.
    single_frame = b"\xff\xfb\x90\x00" + (b"\x00" * (417 - 4))
    prefix = b""
    if with_id3v2:
        id3_payload = b"TPE1" + b"\x00" * 12  # 16 bytes
        # Synchsafe size for 16 is 0x00 0x00 0x00 0x10
        prefix = b"ID3\x03\x00\x00\x00\x00\x00\x10" + id3_payload
    expected_ms = max(1, int(round((frame_count * 1152 / 44100.0) * 1000.0)))
    return prefix + (single_frame * frame_count), expected_ms


def _make_mp3_xing_vbr_bytes(total_frames: int = 500) -> tuple[bytes, int]:
    """Generate MPEG-1 Layer III stereo frame with Xing VBR frame-count header + expected ms."""
    frame = bytearray(417)
    frame[0:4] = b"\xff\xfb\x90\x00"
    # Side info for MPEG-1 stereo is 32 bytes -> Xing header starts at offset 4 + 32 = 36
    frame[36:40] = b"Xing"
    struct.pack_into(">II", frame, 40, 0x00000001, total_frames)
    expected_ms = max(1, int(round((total_frames * 1152 / 44100.0) * 1000.0)))
    return bytes(frame), expected_ms


def _ogg_crc32(page_bytes: bytes) -> int:
    """Compute RFC 3533 Ogg page CRC-32 (non-reflected polynomial 0x04C11DB7)."""
    crc = 0
    for b in page_bytes:
        crc ^= b << 24
        for _ in range(8):
            if crc & 0x80000000:
                crc = ((crc << 1) ^ 0x04C11DB7) & 0xFFFFFFFF
            else:
                crc = (crc << 1) & 0xFFFFFFFF
    return crc


def _build_ogg_page(
    *,
    header_type: int,
    granule_pos: int,
    serial: int,
    page_seq: int,
    payload: bytes,
) -> bytes:
    """Build a single RFC 3533 Ogg page with valid CRC-32."""
    assert len(payload) < 255
    header_no_crc = (
        b"OggS"
        + struct.pack("<BBqIIIB", 0, header_type, granule_pos, serial, page_seq, 0, 1)
        + bytes([len(payload)])
    )
    raw = bytearray(header_no_crc + payload)
    crc = _ogg_crc32(bytes(raw))
    struct.pack_into("<I", raw, 22, crc)
    return bytes(raw)


def _make_ogg_opus_bytes(duration_ms: int, *, pre_skip: int = 312) -> bytes:
    """Generate a valid 3-page RFC 7845 Ogg Opus stream with exact duration ``duration_ms``."""
    serial = 0x42424242
    opus_head = b"OpusHead" + struct.pack("<BBHIhB", 1, 1, pre_skip, 48000, 0, 0)
    opus_tags = b"OpusTags" + struct.pack("<I", 4) + b"test" + struct.pack("<I", 0)
    # 3-byte valid Opus SILK/CELT silence packet; granule position advances at 48 kHz clock
    opus_packet = b"\xf8\xff\xfe"
    end_granule = pre_skip + int(round((duration_ms / 1000.0) * 48000.0))

    p0 = _build_ogg_page(header_type=0x02, granule_pos=0, serial=serial, page_seq=0, payload=opus_head)
    p1 = _build_ogg_page(header_type=0x00, granule_pos=0, serial=serial, page_seq=1, payload=opus_tags)
    p2 = _build_ogg_page(
        header_type=0x04,
        granule_pos=end_granule,
        serial=serial,
        page_seq=2,
        payload=opus_packet,
    )
    return p0 + p1 + p2


# ---------------------------------------------------------------------------
# [STUB] External Fish Audio HTTP server, TTSProvider, LLMClient & WS recorder
# ---------------------------------------------------------------------------


class _LocalFishStubServer:
    """[STUB] Ephemeral local TCP HTTP server mimicking Fish Audio POST /v1/tts."""

    def __init__(
        self,
        audio_bytes: bytes,
        *,
        content_type: str = "audio/wav",
    ) -> None:
        self._audio_bytes = audio_bytes
        self._content_type = content_type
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
                body = outer._audio_bytes
                self.send_response(200)
                self.send_header("Content-Type", outer._content_type)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        self._httpd = HTTPServer(("127.0.0.1", 0), _Handler)
        self.port = self._httpd.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def __enter__(self) -> _LocalFishStubServer:
        self._thread.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=3.0)


class _StubTTSProvider(TTSProvider):
    """[STUB] In-process TTS provider returning real WAV/MP3 bytes or raising configured error."""

    provider_name = "fish_audio"

    def __init__(
        self,
        *,
        audio_bytes: bytes | None = None,
        fmt: str = "wav",
        fail_with: Exception | None = None,
        calls: list[TTSRequest] | None = None,
    ) -> None:
        self._audio_bytes = audio_bytes if audio_bytes is not None else _make_wav_bytes(2500)
        self._fmt = fmt
        self._fail_with = fail_with
        self.calls: list[TTSRequest] = calls if calls is not None else []

    async def synthesize(self, req: TTSRequest) -> TTSResult:
        self.calls.append(req)
        if self._fail_with is not None:
            raise self._fail_with
        return TTSResult(
            audio_bytes=self._audio_bytes,
            format=self._fmt,
            provider=self.provider_name,
            model_id=req.model_id,
            voice_id=req.voice_id,
            duration_ms=None,  # Force real probe_audio_duration_ms path in TTSCacheService
            adapted_text=req.text,
            attempts=1,
        )


class _StubLLMClient:
    """[STUB] Deterministic scripted streaming LLM client capturing exact composed prompts."""

    def __init__(self, scripted_chunks: list[list[str]]) -> None:
        self._scripted = list(scripted_chunks)
        self.invocations: list[dict[str, Any]] = []

    async def stream_chat(
        self,
        *,
        purpose: str,
        system_prompt: str,
        messages: list[dict[str, Any]],
        manifest: dict[str, Any],
        character_id: str,
        cancel_event: Any = None,
    ) -> AsyncIterator[dict[str, Any]]:
        idx = len(self.invocations)
        self.invocations.append(
            {
                "purpose": purpose,
                "system_prompt": system_prompt,
                "messages": messages,
                "manifest": manifest,
                "character_id": character_id,
            }
        )
        chunks = self._scripted[idx] if idx < len(self._scripted) else ["默认回复。"]

        async def _gen() -> AsyncIterator[dict[str, Any]]:
            for piece in chunks:
                yield {"type": "content_delta", "delta": piece, "trace_id": f"tr_stub_{idx}"}
            yield {"type": "done", "trace_id": f"tr_stub_{idx}"}

        return _gen()


class _RecordingWSHub:
    """In-memory WebSocket hub recording all broadcasted `(event_type, payload)` frames."""

    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    async def broadcast(self, event_type: str, payload: dict[str, Any]) -> None:
        self.events.append((event_type, dict(payload)))

    def by_type(self, event_type: str) -> list[dict[str, Any]]:
        return [payload for kind, payload in self.events if kind == event_type]


# ---------------------------------------------------------------------------
# Real DB / Orchestrator / FastAPI App environment builders
# ---------------------------------------------------------------------------


async def _seed_base_world_and_chars(db: Database) -> None:
    """Seed deterministic characters (char_a without voice_id, char_b with voice_id) & rooms."""
    now = utc_now_iso()
    await db.set_config("system_timezone", "Asia/Shanghai")
    await db.set_config("user_persona", {"name": "林阳", "description": "住在海边小镇的作者。"})
    await db.set_config("user_room_id", "home_living")
    await db.set_config("phone_debounce_ms", 0)

    async with db.write_transaction() as conn:
        await conn.execute(
            """
            INSERT OR REPLACE INTO characters
              (id, name, aliases_json, short_bio, persona_text, tts_provider, tts_voice_id,
               sort_order, enabled, created_at, updated_at)
            VALUES
              ('char_a', '小满', '["小满"]', '温柔的室友',
               '  【原样人设】你是{{char}}，陪着{{user}}住在海边小镇。\n绝不破坏第0字节！  ',
               'fish_audio', NULL, 0, 1, ?, ?),
              ('char_b', '清秋', '["清秋"]', '活泼的咖啡师',
               '你是{{char}}，爱笑的咖啡师。',
               'fish_audio', 'voice_bound_b', 1, 1, ?, ?)
            """,
            (now, now, now, now),
        )
        await conn.execute(
            """
            INSERT OR REPLACE INTO character_states
              (character_id, room_id, activity_text, mood_updated_at, updated_at)
            VALUES
              ('char_a', 'cafe_window', '在咖啡馆窗边看海', ?, ?),
              ('char_b', 'cafe_window', '在咖啡馆手冲咖啡', ?, ?)
            """,
            (now, now, now, now),
        )


async def _setup_voice_orchestrator_env(
    tmp_path: Path,
    *,
    scripted_llm_chunks: list[list[str]],
    audio_bytes: bytes | None = None,
    audio_format: str = "wav",
    tts_fail_with: Exception | None = None,
    tts_config_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create a fully wired real SQLite + TTSCacheService + PromptComposer + TurnOrchestrator stack."""
    cfg = Settings(data_dir=tmp_path / "voice_env_data", admin_password=TEST_PASSWORD)
    cfg.ensure_data_dirs()
    db = Database(cfg.db_path)
    await db.connect()
    await run_migrations(db)
    await _seed_base_world_and_chars(db)

    secrets = SecretManager(cfg.secret_path)
    tts_calls: list[TTSRequest] = []
    stub_wav = audio_bytes if audio_bytes is not None else _make_wav_bytes(2500)

    def _provider_factory(_provider_cfg: dict[str, Any]) -> TTSProvider:
        return _StubTTSProvider(
            audio_bytes=stub_wav,
            fmt=audio_format,
            fail_with=tts_fail_with,
            calls=tts_calls,
        )

    tts_service = TTSCacheService(
        db=db,
        settings=cfg,
        secrets=secrets,
        provider_factory=_provider_factory,
    )
    init_tts_cfg: dict[str, Any] = {
        "enabled": True,
        "model_id": "drama-3",
        "format": audio_format,
        "speed": 1.0,
        "volume": 0.0,
        "auto_voice_in_phone": False,
        "llm_voice_enabled": True,
        "llm_voice_cooldown_turns": 2,
        "llm_voice_max_seconds": 60,
        "llm_voice_max_chars": 360,
        "allow_default_voice_fallback": True,
    }
    if tts_config_overrides:
        init_tts_cfg.update(tts_config_overrides)
    await tts_service.update_config(init_tts_cfg)

    timeline = TimelineService(db, cfg)
    composer = PromptComposer(db, cfg, timeline_service=timeline)
    llm_client = _StubLLMClient(scripted_llm_chunks)
    ws_hub = _RecordingWSHub()
    orchestrator = TurnOrchestrator(
        db=db,
        settings=cfg,
        llm_client=llm_client,
        prompt_composer=composer,
        timeline_service=timeline,
        ws_hub=ws_hub,
        tts_service=tts_service,
    )
    return {
        "db": db,
        "settings": cfg,
        "secrets": secrets,
        "tts_service": tts_service,
        "tts_calls": tts_calls,
        "timeline": timeline,
        "composer": composer,
        "llm_client": llm_client,
        "ws_hub": ws_hub,
        "orchestrator": orchestrator,
    }


def _build_voice_api_app(
    tmp_path: Path,
    *,
    scripted_llm_chunks: list[list[str]],
    audio_bytes: bytes,
    tts_calls: list[TTSRequest],
) -> FastAPI:
    """Build real FastAPI app mounting auth, characters, tts & chat routers."""
    cfg = Settings(data_dir=tmp_path / "api_data", admin_password=TEST_PASSWORD)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        cfg.ensure_data_dirs()
        db = Database(cfg.db_path)
        await db.connect()
        await run_migrations(db)
        await _seed_base_world_and_chars(db)

        secrets = SecretManager(cfg.secret_path)
        auth_service = AuthService(db=db, settings=cfg)
        await auth_service.ensure_password_initialized()

        def _provider_factory(_provider_cfg: dict[str, Any]) -> TTSProvider:
            return _StubTTSProvider(audio_bytes=audio_bytes, fmt="wav", calls=tts_calls)

        tts_service = TTSCacheService(
            db=db,
            settings=cfg,
            secrets=secrets,
            provider_factory=_provider_factory,
        )
        timeline = TimelineService(db, cfg)
        composer = PromptComposer(db, cfg, timeline_service=timeline)
        llm_client = _StubLLMClient(scripted_llm_chunks)
        ws_hub = _RecordingWSHub()
        orchestrator = TurnOrchestrator(
            db=db,
            settings=cfg,
            llm_client=llm_client,
            prompt_composer=composer,
            timeline_service=timeline,
            ws_hub=ws_hub,
            tts_service=tts_service,
        )
        app.state.container = AppContainer(
            settings=cfg,
            db=db,
            secrets=secrets,
            auth_service=auth_service,
            llm_client=llm_client,
            timeline_service=timeline,
            prompt_composer=composer,
            turn_orchestrator=orchestrator,
            ws_hub=ws_hub,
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
    app.include_router(characters_api.router)
    app.include_router(tts_api.router)
    app.include_router(chat_api.router)
    return app


def _login(client: TestClient) -> dict[str, str]:
    resp = client.post(
        "/api/auth/login",
        json={"password": TEST_PASSWORD, "device_name": "pytest-voice-tool", "issue_token": True},
    )
    assert resp.status_code == 200, resp.text
    return {"Authorization": f"Bearer {resp.json()['token']}"}


# ===========================================================================
# 1. Audio duration probing, speed alignment, guardrails & TTSCacheService
# ===========================================================================


def test_probe_audio_duration_wav_mp3_ogg_and_malformed(tmp_path: Path) -> None:
    # Real PCM WAV (exact ms from memory & from disk path)
    wav_2500 = _make_wav_bytes(2500, sample_rate=16000)
    wav_15000 = _make_wav_bytes(15000, sample_rate=24000)
    assert probe_audio_duration_ms(wav_2500, "wav") == 2500
    assert probe_audio_duration_ms(wav_15000, "wav") == 15000

    wav_file = tmp_path / "probe_disk.wav"
    wav_file.write_bytes(wav_2500)
    assert probe_audio_duration_ms(b"", "wav", file_path=wav_file) == 2500

    # Real MP3 CBR (plain + with ID3v2 prefix) and VBR Xing header
    mp3_cbr, expected_cbr_ms = _make_mp3_cbr_bytes(100, with_id3v2=False)
    mp3_id3, expected_id3_ms = _make_mp3_cbr_bytes(120, with_id3v2=True)
    mp3_xing, expected_xing_ms = _make_mp3_xing_vbr_bytes(500)
    assert abs((probe_audio_duration_ms(mp3_cbr, "mp3") or 0) - expected_cbr_ms) <= 10
    assert abs((probe_audio_duration_ms(mp3_id3, "mp3") or 0) - expected_id3_ms) <= 10
    assert abs((probe_audio_duration_ms(mp3_xing, "mp3") or 0) - expected_xing_ms) <= 10

    # Real Ogg Opus (RFC 7845 48kHz granule minus pre_skip)
    ogg_4000 = _make_ogg_opus_bytes(4000, pre_skip=312)
    ogg_12500 = _make_ogg_opus_bytes(12500, pre_skip=384)
    assert abs((probe_audio_duration_ms(ogg_4000, "ogg") or 0) - 4000) <= 5
    assert abs((probe_audio_duration_ms(ogg_12500, "opus") or 0) - 12500) <= 5

    # Malformed / truncated / empty data safely returns None without raising
    malformed_samples = [
        (b"", "wav"),
        (b"not-valid-audio-at-all", "wav"),
        (b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00", "wav"),
        (b"\xff\xfb\x00\x00\x00\x00", "mp3"),
        (b"ID3\x03\x00\x00\x00\x00\x00\x05abc", "mp3"),
        (b"OggS\x00\x02truncated-page", "ogg"),
    ]
    for raw, fmt in malformed_samples:
        assert probe_audio_duration_ms(raw, fmt) is None, f"Expected None for malformed {fmt}: {raw!r}"


def test_compute_target_speed_for_duration_bounds_and_estimation() -> None:
    # Emotion tags & <voice> shells must not inflate estimated duration
    plain = "今天傍晚海风好温柔，我们一起去散步吧"
    tagged = f'<voice sec="5">[whispering] {plain} (laughing)</voice>'
    assert estimate_speech_duration_sec(tagged) == pytest.approx(estimate_speech_duration_sec(plain))
    assert estimate_speech_duration_sec(plain, speed=2.0) == pytest.approx(
        estimate_speech_duration_sec(plain, speed=1.0) / 2.0, abs=0.01
    )
    assert estimate_speech_duration_sec("[whispering]") == 0.0

    # Moderate alignment within relative [0.85, 1.20]
    ten_sec_text = "海边小镇的晚风吹过窗台，我泡好了热茶等你回来聊聊天，顺便看看今晚的星星和月色。"
    est_1x = estimate_speech_duration_sec(ten_sec_text, speed=1.0)
    slightly_shorter = est_1x / 1.10
    aligned = compute_target_speed_for_duration(ten_sec_text, slightly_shorter, base_speed=1.0)
    assert 0.85 <= aligned <= 1.20
    assert aligned == pytest.approx(1.10, abs=0.02)

    # Relative upper clamp: 1.20 * base_speed
    very_long = "今天发生了很多有趣的事情，我想慢慢讲给你听。" * 12
    assert compute_target_speed_for_duration(very_long, 3.0, base_speed=1.0) == pytest.approx(1.20)
    assert compute_target_speed_for_duration(very_long, 3.0, base_speed=1.10) == pytest.approx(1.32)

    # Relative lower clamp: 0.85 * base_speed
    very_short = "晚安啦"
    assert compute_target_speed_for_duration(very_short, 45.0, base_speed=1.0) == pytest.approx(0.85)
    assert compute_target_speed_for_duration(very_short, 45.0, base_speed=1.10) == pytest.approx(0.94)

    # Absolute bounds [0.70, 1.40] enforced regardless of base_speed
    assert compute_target_speed_for_duration(very_long, 3.0, base_speed=1.30) == pytest.approx(1.40)
    assert compute_target_speed_for_duration(very_short, 45.0, base_speed=0.75) == pytest.approx(0.70)

    # Invalid target_sec or empty/tag-only text falls back safely to clamped base_speed
    for bad_sec in (0, -5.0, float("nan"), float("inf"), True):
        assert compute_target_speed_for_duration(ten_sec_text, bad_sec, base_speed=1.05) == pytest.approx(1.05)
    assert compute_target_speed_for_duration("[whispering]", 10.0, base_speed=1.05) == pytest.approx(1.05)


def test_clamp_voice_text_limit_and_preserves_emotion_tags() -> None:
    # Within budget -> untouched
    short = "[whispering] 晚安，好梦。"
    assert clamp_voice_text(short, 40) == short
    assert clamp_voice_text("", 40) == ""
    assert clamp_voice_text(short, 0) == ""

    # Emotion tag positioned before & across the budget boundary:
    # - [whispering] does NOT count toward max_chars
    # - [laughing] must NEVER be truncated mid-tag (e.g. "[laug")
    text = "[whispering] 今晚海风真舒服。我们去楼下买热牛奶吧，[laughing] 顺便看看港口亮起的灯塔和渔船。"
    clamped = clamp_voice_text(text, 20)
    assert "[whispering]" in clamped
    assert "[" not in clamped.replace("[whispering]", "").replace("[laughing]", "")
    assert "]" not in clamped.replace("[whispering]", "").replace("[laughing]", "")
    non_tag = clamped.replace("[whispering]", "").replace("[laughing]", "").strip()
    assert len(non_tag) <= 20
    # Sentence boundary preference: stops cleanly at "今晚海风真舒服。" or clause before 20 chars
    assert clamped.endswith("。") or not clamped.endswith("，")

    # Dangling emotion tag right at the cut point must be popped (never left trailing alone)
    dangling = "第一句正好十个字啦。[whispering] 第二句超出了字数限制很多很多。"
    clamped_dangling = clamp_voice_text(dangling, 10)
    assert clamped_dangling == "第一句正好十个字啦。"
    assert "[whispering]" not in clamped_dangling

    # Unpunctuated hard budget cut: emotion tag in the middle stays 100% intact & uncounted
    hard_cut_src = "零一二三四五六七八九[whispering]甲乙丙丁戊己庚辛壬癸"
    hard_cut_res = clamp_voice_text(hard_cut_src, 12)
    assert hard_cut_res == "零一二三四五六七八九[whispering]甲乙"
    assert len(hard_cut_res.replace("[whispering]", "")) == 12


def test_preprocess_tts_text_strips_voice_shell_keeps_dialogue_and_emotions() -> None:
    raw = (
        '<thought>先想想怎么温柔回复</thought>'
        '<image>咖啡杯特写</image>'
        '<voice sec="15">[whispering] 晚安啦，做个好梦。（轻轻拍了拍被子）</voice>'
    )
    processed = preprocess_tts_text(raw, model_id="drama-3")
    assert "<voice" not in processed.lower()
    assert "</voice" not in processed.lower()
    assert "先想想怎么温柔回复" not in processed
    assert "咖啡杯特写" not in processed
    assert "轻轻拍了拍被子" not in processed
    assert "[whispering]" in processed
    assert "晚安啦，做个好梦。" in processed

    # Case-insensitive <VOICE> shell & parenthesized emotion tag adaptation on s2.1-pro
    upper_raw = "<VOICE SEC='8'>(laughing) 哈哈，真的超开心呀！</VOICE>"
    upper_proc = preprocess_tts_text(upper_raw, model_id="s2.1-pro")
    assert upper_proc == "[laughing] 哈哈，真的超开心呀！"


@pytest.mark.asyncio
async def test_tts_cache_config_5_fields_and_invalid_boundary_rejection(tmp_path: Path) -> None:
    cfg = Settings(data_dir=tmp_path / "cfg_data", admin_password=TEST_PASSWORD)
    cfg.ensure_data_dirs()
    db = Database(cfg.db_path)
    await db.connect()
    await run_migrations(db)
    try:
        svc = TTSCacheService(db=db, settings=cfg, secrets=SecretManager(cfg.secret_path))

        # 1. Defaults for all 5 Track C fields
        pub0 = await svc.get_public_config()
        assert pub0["llm_voice_enabled"] is True
        assert pub0["llm_voice_cooldown_turns"] == 2
        assert pub0["llm_voice_max_seconds"] == VOICE_MAX_SECONDS_DEFAULT
        assert pub0["llm_voice_max_chars"] == VOICE_MAX_CHARS_DEFAULT
        assert pub0["allow_default_voice_fallback"] is True

        # 2. Valid boundary updates round-trip cleanly
        pub1 = await svc.update_config(
            {
                "llm_voice_enabled": False,
                "llm_voice_cooldown_turns": 0,
                "llm_voice_max_seconds": 5,
                "llm_voice_max_chars": 40,
                "allow_default_voice_fallback": False,
            }
        )
        assert pub1["llm_voice_enabled"] is False
        assert pub1["llm_voice_cooldown_turns"] == 0
        assert pub1["llm_voice_max_seconds"] == 5
        assert pub1["llm_voice_max_chars"] == 40
        assert pub1["allow_default_voice_fallback"] is False

        pub2 = await svc.update_config(
            {
                "llm_voice_enabled": True,
                "llm_voice_cooldown_turns": 20,
                "llm_voice_max_seconds": 120,
                "llm_voice_max_chars": 800,
                "allow_default_voice_fallback": True,
            }
        )
        assert pub2["llm_voice_cooldown_turns"] == 20
        assert pub2["llm_voice_max_seconds"] == 120
        assert pub2["llm_voice_max_chars"] == 800

        # 3. Invalid types and out-of-range boundaries rejected with ERR_TTS_INVALID_CONFIG
        invalid_payloads: list[dict[str, Any]] = [
            {"llm_voice_enabled": "yes"},
            {"allow_default_voice_fallback": 1},
            {"llm_voice_cooldown_turns": -1},
            {"llm_voice_cooldown_turns": 21},
            {"llm_voice_cooldown_turns": True},
            {"llm_voice_cooldown_turns": 1.5},
            {"llm_voice_max_seconds": 4},
            {"llm_voice_max_seconds": 121},
            {"llm_voice_max_seconds": False},
            {"llm_voice_max_chars": 39},
            {"llm_voice_max_chars": 801},
            {"llm_voice_max_chars": "abc"},
        ]
        for bad in invalid_payloads:
            with pytest.raises(AppError) as exc_info:
                await svc.update_config(bad)
            assert exc_info.value.code == "ERR_TTS_INVALID_CONFIG"
            assert exc_info.value.status_code == 400

        # Persisted values unaffected by rejected updates
        after = await svc.get_public_config()
        assert after["llm_voice_cooldown_turns"] == 20
        assert after["llm_voice_max_seconds"] == 120
        assert after["llm_voice_max_chars"] == 800
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_tts_cache_empty_voice_fallback_and_rejection_when_disabled(tmp_path: Path) -> None:
    cfg = Settings(data_dir=tmp_path / "fallback_data", admin_password=TEST_PASSWORD)
    cfg.ensure_data_dirs()
    db = Database(cfg.db_path)
    await db.connect()
    await run_migrations(db)
    await _seed_base_world_and_chars(db)

    real_wav = _make_wav_bytes(2500)
    try:
        with _LocalFishStubServer(real_wav, content_type="audio/wav") as stub_fish:
            svc = TTSCacheService(db=db, settings=cfg, secrets=SecretManager(cfg.secret_path))
            await svc.update_config(
                {
                    "enabled": True,
                    "base_url": stub_fish.base_url,
                    "proxy_url": "",
                    "api_key": "sk-fish-voice-fallback-test",
                    "model_id": "drama-3",
                    "format": "wav",
                    "speed": 1.0,
                    "allow_default_voice_fallback": True,
                }
            )

            # 1. Empty tts_voice_id on char_a + allow_default_voice_fallback=True -> succeeds via default voice
            res_default = await svc.synthesize(
                character_id="char_a",
                text="[whispering] 今晚风很舒服，早点睡吧。后面还有很长很长的补充台词会被字数保护截断。",
                target_duration_sec=3.0,
                max_chars=16,
            )
            assert res_default["cached"] is False
            assert res_default["voice_id"] is None
            assert res_default["used_default_voice"] is True
            assert res_default["duration_ms"] == 2500
            assert len(stub_fish.requests) == 1
            wire_body = stub_fish.requests[0]["body"]
            # Default Fish Audio voice omits reference_id completely
            assert "reference_id" not in wire_body
            assert "[whispering]" in wire_body["text"]
            assert len(wire_body["text"].replace("[whispering]", "").strip()) <= 16
            # target_duration_sec pre-adjusts speed within [0.85, 1.20]
            assert 0.85 <= wire_body["prosody"]["speed"] <= 1.20

            # 2. Disable allow_default_voice_fallback -> empty tts_voice_id MUST fail with ERR_TTS_VOICE_NOT_BOUND
            await svc.update_config({"allow_default_voice_fallback": False})
            with pytest.raises(AppError) as exc_info:
                await svc.synthesize(character_id="char_a", text="新的一句测试台词")
            assert exc_info.value.code == "ERR_TTS_VOICE_NOT_BOUND"
            assert exc_info.value.status_code == 400
            assert len(stub_fish.requests) == 1  # Zero upstream calls when rejected

            # 3. Bound character char_b still succeeds and sends reference_id with used_default_voice=False
            res_bound = await svc.synthesize(character_id="char_b", text="咖啡已经冲好啦！")
            assert res_bound["voice_id"] == "voice_bound_b"
            assert res_bound["used_default_voice"] is False
            assert res_bound["duration_ms"] == 2500
            assert len(stub_fish.requests) == 2
            assert stub_fish.requests[1]["body"]["reference_id"] == "voice_bound_b"
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_tts_cache_lazy_backfills_null_duration_ms_on_cache_hit(tmp_path: Path) -> None:
    cfg = Settings(data_dir=tmp_path / "backfill_data", admin_password=TEST_PASSWORD)
    cfg.ensure_data_dirs()
    db = Database(cfg.db_path)
    await db.connect()
    await run_migrations(db)
    await _seed_base_world_and_chars(db)

    real_wav = _make_wav_bytes(3200)
    calls: list[TTSRequest] = []
    try:
        svc = TTSCacheService(
            db=db,
            settings=cfg,
            secrets=SecretManager(cfg.secret_path),
            provider_factory=lambda _c: _StubTTSProvider(audio_bytes=real_wav, fmt="wav", calls=calls),
        )
        await svc.update_config({"enabled": True, "format": "wav", "allow_default_voice_fallback": True})

        first = await svc.synthesize(character_id="char_a", text="这条缓存行将模拟旧库缺失时长。")
        assert first["cached"] is False
        assert first["duration_ms"] == 3200
        assert len(calls) == 1
        asset_id = first["asset_id"]

        # Simulate legacy DB row with duration_ms IS NULL
        await db.execute_write("UPDATE audio_assets SET duration_ms = NULL WHERE id = ?", (asset_id,))
        before_row = await db.fetchone("SELECT duration_ms FROM audio_assets WHERE id = ?", (asset_id,))
        assert before_row is not None and before_row["duration_ms"] is None

        # Cache hit must lazily probe the disk file, return 3200ms, and backfill SQLite with 0 upstream calls
        second = await svc.synthesize(character_id="char_a", text="这条缓存行将模拟旧库缺失时长。")
        assert second["cached"] is True
        assert second["asset_id"] == asset_id
        assert second["duration_ms"] == 3200
        assert second["used_default_voice"] is True
        assert len(calls) == 1

        after_row = await db.fetchone("SELECT duration_ms FROM audio_assets WHERE id = ?", (asset_id,))
        assert after_row is not None and int(after_row["duration_ms"]) == 3200
    finally:
        await db.close()


# ===========================================================================
# 2. 0ms voice intent detection & StreamingVoiceTagSplitter
# ===========================================================================


@pytest.mark.parametrize(
    ("utterance", "expected_sec"),
    [
        ("发一段语音", None),
        ("给我发个15秒的语音", 15),
        ("说二十秒语音", 20),
        ("来半分钟语音", 30),
        ("发一分钟语音", 60),
        ("别打字，发10秒语音", 10),
        ("给我发个1秒语音", VOICE_MIN_SECONDS),       # clamped 1s -> 3s
        ("给我发个120秒语音", VOICE_MAX_SECONDS_DEFAULT),  # clamped 120s -> 60s
        ("一分钟后叫我，顺便发段语音", None),        # "一分钟后" is temporal offset, NOT duration
    ],
)
def test_detect_explicit_voice_request_positives_and_clamp_boundaries(
    utterance: str,
    expected_sec: int | None,
) -> None:
    req = detect_explicit_voice_request(utterance)
    assert req.requested is True, f"Expected requested=True for {utterance!r}"
    assert req.target_seconds == expected_sec, f"Mismatch for {utterance!r}: got {req.target_seconds}"
    assert req.target_min_chars > 0
    assert req.target_max_chars >= req.target_min_chars
    assert req.matched_phrase != ""

    # Custom ceiling validation (e.g. max_seconds=90, max_chars=200)
    custom = detect_explicit_voice_request("发120秒语音", max_seconds=90, max_chars=200)
    assert custom.requested is True
    assert custom.target_seconds == 90
    assert custom.target_max_chars <= 200
    assert custom.target_min_chars < custom.target_max_chars


@pytest.mark.parametrize(
    ("utterance", "expected_prohibited"),
    [
        ("别发语音", True),
        ("不要发语音", True),
        ("语音算了，打字聊吧", True),
        ("一分钟后叫我", False),
        ("我给你发了语音", False),
        ("刚才我向你发了一段语音，听到了吗", False),
        ("今天天气真好呀", False),
        ("", False),
    ],
)
def test_detect_explicit_voice_request_negatives_and_prohibition(
    utterance: str,
    expected_prohibited: bool,
) -> None:
    assert is_voice_prohibited_request(utterance) is expected_prohibited
    req = detect_explicit_voice_request(utterance)
    assert req.requested is False, f"Expected requested=False for {utterance!r}, got {req!r}"


def test_streaming_voice_tag_splitter_chunking_variants_and_lt_preservation() -> None:
    # 1. Text + voice fed char-by-char: zero <voice leakage, preserves [whispering] in voice.text
    mixed = '先抱抱你！<voice sec="15">[whispering] 今晚早点休息哦。</voice>晚安~'
    splitter = StreamingVoiceTagSplitter()
    streamed = "".join(splitter.feed(ch) for ch in mixed)
    res = splitter.finish()
    assert "<voice" not in streamed.lower()
    assert "</voice" not in streamed.lower()
    assert streamed == "先抱抱你！晚安~"
    assert res.voice_only is False
    assert res.display_text == "先抱抱你！晚安~"
    assert res.voice is not None
    assert res.voice.target_sec == pytest.approx(15.0)
    assert res.voice.text == "[whispering] 今晚早点休息哦。"

    # 2. Cross-chunk split directly across open/close tags + case/quote/unquoted attribute variants
    variants = [
        (['<VO', 'ICE SEC="12">', '[laughing] 哈哈哈！', '</VO', 'ICE>'], 12.0, "[laughing] 哈哈哈！", "哈哈哈！"),
        (["<voi", "ce sec='8'>", "悄悄告诉你", "</voi", "ce>"], 8.0, "悄悄告诉你", "悄悄告诉你"),
        (["<voice sec=10>", "[whispering] 别吵醒猫", "</voice>"], 10.0, "[whispering] 别吵醒猫", "别吵醒猫"),
        (["<voice duration=\"18s\">", "听海浪声吧", "</voice>"], 18.0, "听海浪声吧", "听海浪声吧"),
    ]
    for chunks, exp_sec, exp_voice_text, exp_display in variants:
        sp = StreamingVoiceTagSplitter()
        vis = "".join(sp.feed(c) for c in chunks)
        parsed = sp.finish()
        assert vis == ""
        assert parsed.voice_only is True
        assert parsed.display_text == exp_display
        assert parsed.display_text != ""
        assert parsed.voice is not None
        assert parsed.voice.target_sec == pytest.approx(exp_sec)
        assert parsed.voice.text == exp_voice_text

    # 3. Ordinary '<' characters (comparisons, hearts, HTML-like text, trailing '<'): ZERO loss
    lt_sample = "数学题 1 < 2 且 a < b，比心 <3，标签 <span>原文</span>，末尾单独<"
    sp_lt = StreamingVoiceTagSplitter()
    emitted_lt = "".join(sp_lt.feed(ch) for ch in lt_sample)
    res_lt = sp_lt.finish()
    full_streamed_lt = emitted_lt + sp_lt.trailing_visible
    assert full_streamed_lt == lt_sample
    assert res_lt.display_text == lt_sample
    assert res_lt.voice is None
    assert res_lt.voice_only is False

    # 4. Unclosed <voice> tag still commits cleanly on finish()
    unclosed = parse_voice_tags('<voice sec="9">[whispering] 忘记写闭合标签啦')
    assert unclosed.voice is not None
    assert unclosed.voice.target_sec == pytest.approx(9.0)
    assert unclosed.voice.text == "[whispering] 忘记写闭合标签啦"
    assert unclosed.voice_only is True
    assert unclosed.display_text == "忘记写闭合标签啦"


# ===========================================================================
# 3. PromptComposer KV-Cache zero-breakage & history voice markers
# ===========================================================================


@pytest.mark.asyncio
async def test_prompt_composer_kv_cache_static_prefix_sha256_invariant_across_voice_directives(
    tmp_path: Path,
) -> None:
    cfg = Settings(data_dir=tmp_path / "kv_data", admin_password=TEST_PASSWORD)
    cfg.ensure_data_dirs()
    db = Database(cfg.db_path)
    await db.connect()
    await run_migrations(db)
    await _seed_base_world_and_chars(db)

    try:
        composer = PromptComposer(db, cfg)
        now_utc = datetime(2026, 6, 1, 21, 0, tzinfo=SH_TZ).astimezone(timezone.utc)
        history = [
            {
                "id": 1,
                "channel": "phone",
                "sender_type": "user",
                "sender_id": "user",
                "visible_char_ids": ["char_a"],
                "content": "今晚有空吗？",
                "created_at": now_utc.isoformat().replace("+00:00", "Z"),
            }
        ]

        directives: dict[str, Any] = {
            "explicit": format_voice_directive(
                explicit_req=detect_explicit_voice_request("给我发个15秒的语音"),
                proactive_allowed=False,
                in_cooldown=False,
                enabled=True,
            ),
            "proactive": format_voice_directive(
                explicit_req=None,
                proactive_allowed=True,
                in_cooldown=False,
                enabled=True,
            ),
            "cooldown": format_voice_directive(
                explicit_req=None,
                proactive_allowed=False,
                in_cooldown=True,
                enabled=True,
            ),
            "none": None,
        }

        static_hashes: dict[str, str] = {}
        static_texts: dict[str, str] = {}
        live_blocks_by_mode: dict[str, str] = {}

        for mode, directive in directives.items():
            composed = await composer.build(
                character_id="char_a",
                channel="phone",
                room_key="phone:dm:char_a",
                history_messages=history,
                now_utc=now_utc,
                voice_directive=directive,
            )
            static_prefix, live_blocks = split_system_like_aether_8320(composed.system_prompt)
            static_texts[mode] = static_prefix
            static_hashes[mode] = hashlib.sha256(static_prefix.encode("utf-8")).hexdigest()

            # Byte-0 persona untouched & constant voice spec lives in static_prefix
            assert static_prefix.startswith("  【原样人设】你是小满，陪着林阳住在海边小镇。")
            assert VOICE_TOOL_STATIC_SPEC in static_prefix
            assert "语音指令：" not in static_prefix
            assert "语音提示：" not in static_prefix

            live_state = next(b for b in live_blocks if b.startswith("<live_state>"))
            assert "\n\n" not in live_state
            assert AETHER_LIVE_BLOCK_RE.match(live_state)
            live_blocks_by_mode[mode] = live_state

            if mode == "none":
                assert composed.manifest["voice_directive"] is None
            else:
                assert composed.manifest["voice_directive"] == directive

        # All 4 modes produce 100% byte-identical static_prefix (exact SHA-256 equality)
        assert len(set(static_hashes.values())) == 1, f"static_prefix SHA-256 diverged: {static_hashes}"
        assert (
            static_texts["explicit"]
            == static_texts["proactive"]
            == static_texts["cooldown"]
            == static_texts["none"]
        )

        # Dynamic directives land strictly inside <live_state>
        assert "语音指令：用户明确要求约 15 秒的语音" in live_blocks_by_mode["explicit"]
        assert "可偶尔主动附带一条 5–15 秒" in live_blocks_by_mode["proactive"]
        assert "本轮仅用纯文字回复，不要使用 <voice> 标签" in live_blocks_by_mode["cooldown"]
        assert "语音指令：" not in live_blocks_by_mode["none"]
        assert "语音提示：" not in live_blocks_by_mode["none"]
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_prompt_composer_history_renders_chinese_voice_markers_without_xml_leak(
    tmp_path: Path,
) -> None:
    cfg = Settings(data_dir=tmp_path / "hist_voice_data", admin_password=TEST_PASSWORD)
    cfg.ensure_data_dirs()
    db = Database(cfg.db_path)
    await db.connect()
    await run_migrations(db)
    await _seed_base_world_and_chars(db)

    try:
        now = utc_now_iso()
        # Seed real audio_assets rows with probed durations
        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO audio_assets
                  (id, content_hash, character_id, provider, model_id, voice_id,
                   format, file_path, byte_size, duration_ms, created_at)
                VALUES
                  ('aud_hist_pure', 'hash_pure_1', 'char_a', 'fish_audio', 'drama-3', NULL,
                   'wav', 'aud_hist_pure.wav', 1200, 15200, ?),
                  ('aud_hist_mix', 'hash_mix_2', 'char_a', 'fish_audio', 'drama-3', NULL,
                   'wav', 'aud_hist_mix.wav', 1000, 8100, ?)
                """,
                (now, now),
            )

        timeline = TimelineService(db, cfg)
        await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="发段语音哄我睡吧",
        )
        msg_pure = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="今晚早点睡，明天见哦。",
            audio_asset_id="aud_hist_pure",
        )
        await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="还有一句悄悄话吗",
        )
        msg_mixed = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="给你留了小纸条。",
            audio_asset_id="aud_hist_mix",
        )
        # Legacy/raw message containing literal <voice> XML must be stripped & rendered in Chinese
        await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="回顾一下旧消息",
        )
        await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content='旧文字。<voice sec="12">[whispering] 旧的语音内容</voice>',
        )

        await db.set_config(
            VOICE_META_CONFIG_KEY,
            {
                str(msg_pure["id"]): {
                    "voice_text": "[whispering] 今晚早点睡，明天见哦。",
                    "voice_target_sec": 15.0,
                    "voice_source": "user_requested",
                    "voice_only": True,
                },
                str(msg_mixed["id"]): {
                    "voice_text": "[whispering] 其实我很想你。",
                    "voice_target_sec": 8.0,
                    "voice_source": "llm_proactive",
                    "voice_only": False,
                },
            },
        )

        composer = PromptComposer(db, cfg, timeline_service=timeline)
        composed = await composer.build(
            character_id="char_a",
            channel="phone",
            room_key="phone:dm:char_a",
            now_utc=datetime(2026, 6, 1, 22, 0, tzinfo=SH_TZ).astimezone(timezone.utc),
        )

        assistant_texts = [
            str(m["content"]) for m in composed.messages if m["role"] == "assistant"
        ]
        assert len(assistant_texts) == 3

        # 1. Pure voice -> natural Chinese "(语音15秒)"
        assert assistant_texts[0] == "今晚早点睡，明天见哦。（语音15秒）"
        # 2. Text + attached voice -> natural Chinese "(附带语音8秒：其实我很想你。)" without [whispering]
        assert "给你留了小纸条。" in assistant_texts[1]
        assert "（附带语音8秒：其实我很想你。）" in assistant_texts[1]
        assert "[whispering]" not in assistant_texts[1]
        # 3. Legacy raw <voice> XML -> stripped & rendered as natural Chinese marker
        assert "旧文字。" in assistant_texts[2]
        assert "（附带语音12秒：旧的语音内容）" in assistant_texts[2]

        # Global invariant: ZERO raw <voice> XML leakage across every history message
        for msg in composed.messages:
            rendered = str(msg["content"]).lower()
            assert "<voice" not in rendered
            assert "</voice" not in rendered
    finally:
        await db.close()


# ===========================================================================
# 4. TurnOrchestrator E2E & FastAPI API contracts
# ===========================================================================


@pytest.mark.asyncio
async def test_orchestrator_explicit_voice_with_auto_phone_no_double_billing_and_no_delta_leak(
    tmp_path: Path,
) -> None:
    # Split <voice sec="15"> and </voice> right across chunk boundaries
    scripted = [
        [
            "先抱抱你！",
            "<vo",
            'ice sec="15">',
            "[whispering] 晚安啦，今天辛苦了，早点休息哦。",
            "</vo",
            "ice>",
        ]
    ]
    env = await _setup_voice_orchestrator_env(
        tmp_path,
        scripted_llm_chunks=scripted,
        audio_bytes=_make_wav_bytes(2500),
        tts_config_overrides={
            "auto_voice_in_phone": True,
            "llm_voice_enabled": True,
            "allow_default_voice_fallback": True,
        },
    )
    try:
        orch: TurnOrchestrator = env["orchestrator"]
        ws_hub: _RecordingWSHub = env["ws_hub"]
        tts_calls: list[TTSRequest] = env["tts_calls"]
        llm_client: _StubLLMClient = env["llm_client"]

        sse_events: list[dict[str, Any]] = []
        async for evt in orch.send_turn(
            channel="phone",
            room_key="phone:dm:char_a",
            visible_char_ids=["char_a"],
            content="给我发个15秒语音",
        ):
            sse_events.append(evt)
        await orch.flush_post_turn_tasks(timeout=5.0)

        # 1. Strictly ONE TTS call despite auto_voice_in_phone=True (zero double billing)
        assert len(tts_calls) == 1
        assert tts_calls[0].voice_id is None
        assert "[whispering]" in tts_calls[0].text

        # 2. Zero <voice> XML leakage in SSE content_delta AND WS chat.delta
        sse_deltas = "".join(e["delta"] for e in sse_events if e.get("type") == "content_delta")
        ws_deltas = "".join(
            p["delta"] for p in ws_hub.by_type("chat.delta") if p.get("kind") == "content"
        )
        assert sse_deltas == "先抱抱你！"
        assert ws_deltas == "先抱抱你！"
        assert "<voice" not in sse_deltas.lower() and "</voice" not in sse_deltas.lower()
        assert "<voice" not in ws_deltas.lower() and "</voice" not in ws_deltas.lower()

        # 3. Prompt carried explicit 15s directive inside dynamic tail
        assert "语音指令：用户明确要求约 15 秒的语音" in llm_client.invocations[0]["system_prompt"]

        # 4. WS broadcast sequence: message.audio_generating -> message.audio_ready
        audio_event_order = [
            (k, p) for k, p in ws_hub.events if k.startswith("message.audio_")
        ]
        assert [k for k, _ in audio_event_order] == [
            "message.audio_generating",
            "message.audio_ready",
        ]
        gen_payload = audio_event_order[0][1]
        ready_payload = audio_event_order[1][1]
        done_evt = next(e for e in sse_events if e.get("type") == "character_done")
        msg_id = int(done_evt["message_id"])

        assert gen_payload["message_id"] == msg_id
        assert gen_payload["character_id"] == "char_a"
        assert gen_payload["target_sec"] == pytest.approx(15.0)
        assert gen_payload["source"] == "user_requested"

        assert ready_payload["message_id"] == msg_id
        assert ready_payload["duration_ms"] == 2500
        assert ready_payload["used_default_voice"] is True
        assert ready_payload["source"] == "user_requested"
        assert ready_payload["audio_url"] == f"/api/audio/{ready_payload['audio_asset_id']}"

        # 5. DB row linked to audio_asset_id and voice_message_meta persisted
        row = await env["db"].fetchone(
            "SELECT content, audio_asset_id FROM timeline_messages WHERE id = ?",
            (msg_id,),
        )
        assert row is not None
        assert row["content"] == "先抱抱你！"
        assert row["audio_asset_id"] == ready_payload["audio_asset_id"]
    finally:
        await env["db"].close()


@pytest.mark.asyncio
async def test_orchestrator_l3_fallback_when_llm_omits_voice_tag(tmp_path: Path) -> None:
    # User explicitly requests a 10s voice message, but LLM forgets <voice> tag completely
    scripted = [["好呀，今晚的海风很温柔，你早点盖好被子休息吧。"]]
    env = await _setup_voice_orchestrator_env(
        tmp_path,
        scripted_llm_chunks=scripted,
        audio_bytes=_make_wav_bytes(2500),
        tts_config_overrides={"auto_voice_in_phone": False, "llm_voice_enabled": True},
    )
    try:
        orch: TurnOrchestrator = env["orchestrator"]
        ws_hub: _RecordingWSHub = env["ws_hub"]
        tts_calls: list[TTSRequest] = env["tts_calls"]

        done_evt: dict[str, Any] | None = None
        async for evt in orch.send_turn(
            channel="phone",
            room_key="phone:dm:char_a",
            visible_char_ids=["char_a"],
            content="给我发个10秒的语音",
        ):
            if evt.get("type") == "character_done":
                done_evt = evt
        await orch.flush_post_turn_tasks(timeout=5.0)

        assert done_evt is not None
        msg_id = int(done_evt["message_id"])

        # L3 strong fallback triggers TTS using cleaned reply text
        assert len(tts_calls) == 1
        assert "今晚的海风很温柔" in tts_calls[0].text
        assert 0.85 <= tts_calls[0].speed <= 1.20

        gen_evts = ws_hub.by_type("message.audio_generating")
        ready_evts = ws_hub.by_type("message.audio_ready")
        assert len(gen_evts) == 1
        assert len(ready_evts) == 1
        assert gen_evts[0]["source"] == "user_requested_fallback"
        assert gen_evts[0]["target_sec"] == pytest.approx(10.0)
        assert ready_evts[0]["source"] == "user_requested_fallback"
        assert ready_evts[0]["duration_ms"] == 2500
        assert ready_evts[0]["used_default_voice"] is True

        meta_map = await env["db"].get_config(VOICE_META_CONFIG_KEY, {})
        assert meta_map[str(msg_id)]["voice_source"] == "user_requested_fallback"
        assert meta_map[str(msg_id)]["voice_only"] is False
    finally:
        await env["db"].close()


@pytest.mark.asyncio
async def test_orchestrator_proactive_cooldown_explicit_bypass_and_prohibition(
    tmp_path: Path,
) -> None:
    scripted = [
        # Turn 1: proactive voice allowed -> synthesizes (calls=1)
        ['今晚月色真美。<voice sec="8">[whispering] 晚安好梦哦。</voice>'],
        # Turn 2: inside cooldown (cooldown_turns=2); LLM still emits <voice> -> intercepted, text rescued
        ['还没睡呢。<voice sec="6">快去盖好被子！</voice>'],
        # Turn 3: still inside cooldown window, but user explicitly asks for 12s voice -> bypasses cooldown! (calls=2)
        ['<voice sec="12">来啦来啦，给你录一段十二秒的晚安语音！</voice>'],
        # Turn 4: cooldown window now clear (last 2 replies = Turn 3 user_requested & Turn 2 plain),
        # but user says "别发语音" -> suppresses proactive voice even if LLM emits <voice>!
        ['明天九点出门。<voice sec="5">记得带伞哦。</voice>'],
        # Turn 5: cooldown clear & no prohibition -> proactive voice allowed again! (calls=3)
        ['<voice sec="6">早安，醒来啦！</voice>'],
    ]
    env = await _setup_voice_orchestrator_env(
        tmp_path,
        scripted_llm_chunks=scripted,
        audio_bytes=_make_wav_bytes(2500),
        tts_config_overrides={
            "auto_voice_in_phone": False,
            "llm_voice_enabled": True,
            "llm_voice_cooldown_turns": 2,
        },
    )
    try:
        orch: TurnOrchestrator = env["orchestrator"]
        ws_hub: _RecordingWSHub = env["ws_hub"]
        tts_calls: list[TTSRequest] = env["tts_calls"]
        llm_client: _StubLLMClient = env["llm_client"]

        async def _run_turn(user_text: str) -> dict[str, Any]:
            done_evt: dict[str, Any] | None = None
            async for evt in orch.send_turn(
                channel="phone",
                room_key="phone:dm:char_a",
                visible_char_ids=["char_a"],
                content=user_text,
            ):
                if evt.get("type") == "character_done":
                    done_evt = evt
            await orch.flush_post_turn_tasks(timeout=5.0)
            assert done_evt is not None
            return done_evt

        # Turn 1: proactive voice fires
        t1 = await _run_turn("今晚月亮好圆呀")
        assert len(tts_calls) == 1
        assert ws_hub.by_type("message.audio_ready")[-1]["source"] == "llm_proactive"
        assert ws_hub.by_type("message.audio_ready")[-1]["message_id"] == t1["message_id"]

        # Turn 2: cooldown intercepts proactive <voice> & rescues spoken dialogue into persisted content
        t2 = await _run_turn("你还没睡呀")
        assert "本轮仅用纯文字回复，不要使用 <voice> 标签" in llm_client.invocations[1]["system_prompt"]
        assert len(tts_calls) == 1  # ZERO new TTS call
        assert len(ws_hub.by_type("message.audio_ready")) == 1
        assert "还没睡呢。" in t2["content"]
        assert "快去盖好被子！" in t2["content"]
        assert "<voice" not in t2["content"].lower()

        # Turn 3: explicit request bypasses active cooldown immediately
        t3 = await _run_turn("给我发个12秒的语音")
        assert "语音指令：用户明确要求约 12 秒的语音" in llm_client.invocations[2]["system_prompt"]
        assert len(tts_calls) == 2
        ready_3 = ws_hub.by_type("message.audio_ready")[-1]
        assert ready_3["message_id"] == t3["message_id"]
        assert ready_3["source"] == "user_requested"

        # Turn 4: "别发语音" suppresses proactive voice & rescues spoken line into text
        t4 = await _run_turn("别发语音，打字告诉我明天几点出门")
        assert "本轮仅用纯文字回复，不要使用 <voice> 标签" in llm_client.invocations[3]["system_prompt"]
        assert len(tts_calls) == 2  # Still 2 -> suppressed!
        assert "明天九点出门。" in t4["content"]
        assert "记得带伞哦。" in t4["content"]

        # Turn 5: cooldown expired & no prohibition -> proactive voice resumes
        t5 = await _run_turn("早安呀")
        assert "可偶尔主动附带一条 5–15 秒" in llm_client.invocations[4]["system_prompt"]
        assert len(tts_calls) == 3
        ready_5 = ws_hub.by_type("message.audio_ready")[-1]
        assert ready_5["message_id"] == t5["message_id"]
        assert ready_5["source"] == "llm_proactive"
    finally:
        await env["db"].close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("exc_factory", "expected_error_substr"),
    [
        (
            lambda: AppError("ERR_TTS_UPSTREAM_ERROR", "Fish Audio 合成失败（HTTP 503）", status_code=502),
            "HTTP 503",
        ),
        (
            lambda: RuntimeError("unexpected transport reset"),
            "unexpected transport reset",
        ),
    ],
)
async def test_orchestrator_tts_failure_broadcasts_audio_failed_and_logs(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    exc_factory: Callable[[], Exception],
    expected_error_substr: str,
) -> None:
    env = await _setup_voice_orchestrator_env(
        tmp_path,
        scripted_llm_chunks=[['<voice sec="8">测试合成失败时的告警通道！</voice>']],
        tts_fail_with=exc_factory(),
    )
    try:
        orch: TurnOrchestrator = env["orchestrator"]
        ws_hub: _RecordingWSHub = env["ws_hub"]

        with caplog.at_level(logging.WARNING, logger="app.chat.turn_orchestrator"):
            done_evt: dict[str, Any] | None = None
            async for evt in orch.send_turn(
                channel="phone",
                room_key="phone:dm:char_a",
                visible_char_ids=["char_a"],
                content="给我发个8秒语音",
            ):
                if evt.get("type") == "character_done":
                    done_evt = evt
            await orch.flush_post_turn_tasks(timeout=5.0)

        assert done_evt is not None
        msg_id = int(done_evt["message_id"])

        # Main chat text reply stays persisted cleanly
        row = await env["db"].fetchone(
            "SELECT content, audio_asset_id FROM timeline_messages WHERE id = ?",
            (msg_id,),
        )
        assert row is not None
        assert row["content"] == "测试合成失败时的告警通道！"
        assert row["audio_asset_id"] is None

        # Non-silent failure contract: audio_generating -> audio_failed (ZERO audio_ready) + warning log
        audio_evts = [(k, p) for k, p in ws_hub.events if k.startswith("message.audio_")]
        assert [k for k, _ in audio_evts] == ["message.audio_generating", "message.audio_failed"]
        failed_payload = audio_evts[1][1]
        assert failed_payload["message_id"] == msg_id
        assert failed_payload["character_id"] == "char_a"
        assert failed_payload["room_key"] == "phone:dm:char_a"
        assert expected_error_substr in failed_payload["error"]
        assert any(
            "Async voice TTS synthesis failed" in rec.getMessage()
            for rec in caplog.records
            if rec.levelno >= logging.WARNING
        )
    finally:
        await env["db"].close()


@pytest.mark.asyncio
async def test_orchestrator_pure_voice_persists_voice_only_and_probed_audio_asset(
    tmp_path: Path,
) -> None:
    """Verify pure-voice turn persists voice_only=True, clean display text & audio_assets row."""
    env = await _setup_voice_orchestrator_env(
        tmp_path,
        scripted_llm_chunks=[['<voice sec="12">[whispering] 晚安啦，梦里见！</voice>']],
        audio_bytes=_make_wav_bytes(2500),
    )
    try:
        orch: TurnOrchestrator = env["orchestrator"]
        ws_hub: _RecordingWSHub = env["ws_hub"]
        sse_deltas: list[str] = []
        done_evt: dict[str, Any] | None = None
        async for evt in orch.send_turn(
            channel="phone",
            room_key="phone:dm:char_a",
            visible_char_ids=["char_a"],
            content="给我发个12秒的语音",
        ):
            if evt.get("type") == "content_delta":
                sse_deltas.append(str(evt["delta"]))
            elif evt.get("type") == "character_done":
                done_evt = evt
        await orch.flush_post_turn_tasks(timeout=5.0)

        assert done_evt is not None
        msg_id = int(done_evt["message_id"])
        # Pure voice emits zero visible content_delta during stream, yet persists clean non-empty transcript
        assert "".join(sse_deltas) == ""
        assert done_evt["content"] == "晚安啦，梦里见！"
        assert done_evt["message"]["metadata"]["voice_only"] is True

        ready_evt = ws_hub.by_type("message.audio_ready")[0]
        assert ready_evt["duration_ms"] == 2500
        assert ready_evt["used_default_voice"] is True

        # Verify persisted SQLite state survives fresh reads (page refresh baseline)
        asset_row = await env["db"].fetchone(
            "SELECT duration_ms, voice_id FROM audio_assets WHERE id = ?",
            (ready_evt["audio_asset_id"],),
        )
        assert asset_row is not None
        assert int(asset_row["duration_ms"]) == 2500
        assert asset_row["voice_id"] is None

        meta_map = await env["db"].get_config(VOICE_META_CONFIG_KEY, {})
        assert meta_map[str(msg_id)]["voice_only"] is True
        assert meta_map[str(msg_id)]["voice_source"] == "user_requested"
        assert meta_map[str(msg_id)]["voice_target_sec"] == pytest.approx(12.0)
    finally:
        await env["db"].close()


@_SKIP_WITHOUT_FASTAPI
def test_api_tts_config_5_fields_and_boundary_validation(tmp_path: Path) -> None:
    real_wav = _make_wav_bytes(2500)
    tts_calls: list[TTSRequest] = []
    app = _build_voice_api_app(
        tmp_path,
        scripted_llm_chunks=[],
        audio_bytes=real_wav,
        tts_calls=tts_calls,
    )

    with TestClient(app) as client:
        headers = _login(client)

        # 1. GET /api/tts/config exposes all 5 new fields with defaults
        r0 = client.get("/api/tts/config", headers=headers)
        assert r0.status_code == 200, r0.text
        c0 = r0.json()
        assert c0["llm_voice_enabled"] is True
        assert c0["llm_voice_cooldown_turns"] == 2
        assert c0["llm_voice_max_seconds"] == 60
        assert c0["llm_voice_max_chars"] == 360
        assert c0["allow_default_voice_fallback"] is True

        # 2. PUT /api/tts/config persists all 5 new fields and GET round-trips identically
        r1 = client.put(
            "/api/tts/config",
            headers=headers,
            json={
                "format": "wav",
                "model_id": "drama-3",
                "llm_voice_enabled": False,
                "llm_voice_cooldown_turns": 5,
                "llm_voice_max_seconds": 45,
                "llm_voice_max_chars": 240,
                "allow_default_voice_fallback": False,
            },
        )
        assert r1.status_code == 200, r1.text
        c1 = r1.json()
        assert c1["llm_voice_enabled"] is False
        assert c1["llm_voice_cooldown_turns"] == 5
        assert c1["llm_voice_max_seconds"] == 45
        assert c1["llm_voice_max_chars"] == 240
        assert c1["allow_default_voice_fallback"] is False

        r2 = client.get("/api/tts/config", headers=headers)
        assert r2.status_code == 200
        assert {
            k: r2.json()[k]
            for k in (
                "llm_voice_enabled",
                "llm_voice_cooldown_turns",
                "llm_voice_max_seconds",
                "llm_voice_max_chars",
                "allow_default_voice_fallback",
            )
        } == {
            "llm_voice_enabled": False,
            "llm_voice_cooldown_turns": 5,
            "llm_voice_max_seconds": 45,
            "llm_voice_max_chars": 240,
            "allow_default_voice_fallback": False,
        }

        # 3. Partial PUT updates one field while preserving the other 4 fields
        r_partial = client.put("/api/tts/config", headers=headers, json={"llm_voice_cooldown_turns": 3})
        assert r_partial.status_code == 200, r_partial.text
        assert r_partial.json()["llm_voice_cooldown_turns"] == 3
        assert r_partial.json()["llm_voice_enabled"] is False
        assert r_partial.json()["llm_voice_max_seconds"] == 45
        assert r_partial.json()["llm_voice_max_chars"] == 240
        assert r_partial.json()["allow_default_voice_fallback"] is False

        # 4. PUT /api/tts/config rejects out-of-range numeric boundaries with 400
        for bad_body in (
            {"llm_voice_cooldown_turns": -1},
            {"llm_voice_cooldown_turns": 21},
            {"llm_voice_max_seconds": 4},
            {"llm_voice_max_seconds": 121},
            {"llm_voice_max_chars": 39},
            {"llm_voice_max_chars": 801},
        ):
            bad_resp = client.put("/api/tts/config", headers=headers, json=bad_body)
            assert bad_resp.status_code == 400, f"Expected 400 for {bad_body}, got {bad_resp.status_code}"
            assert bad_resp.json()["error"]["code"] == "ERR_TTS_INVALID_CONFIG"


@_SKIP_WITHOUT_FASTAPI
def test_api_chat_timeline_audio_metadata_and_voice_only_after_refresh(
    tmp_path: Path,
) -> None:
    real_wav = _make_wav_bytes(2500)
    tts_calls: list[TTSRequest] = []
    scripted = [
        ['<voice sec="12">[whispering] 刷新页面后也要保留纯语音标记哦！</voice>'],
        ['<voice sec="10">绑定音色的角色也会显示准确时长！</voice>'],
    ]
    app = _build_voice_api_app(
        tmp_path,
        scripted_llm_chunks=scripted,
        audio_bytes=real_wav,
        tts_calls=tts_calls,
    )

    with TestClient(app) as client:
        headers = _login(client)
        cfg_resp = client.put(
            "/api/tts/config",
            headers=headers,
            json={
                "enabled": True,
                "format": "wav",
                "model_id": "drama-3",
                "llm_voice_enabled": True,
                "allow_default_voice_fallback": True,
            },
        )
        assert cfg_resp.status_code == 200

        container: AppContainer = app.state.container
        assert client.portal is not None

        async def _execute_turns() -> None:
            orch = container.turn_orchestrator
            assert orch is not None
            async for _ in orch.send_turn(
                channel="phone",
                room_key="phone:dm:char_a",
                visible_char_ids=["char_a"],
                content="给我发个12秒的语音",
            ):
                pass
            async for _ in orch.send_turn(
                channel="phone",
                room_key="phone:dm:char_b",
                visible_char_ids=["char_b"],
                content="给我发个10秒的语音",
            ):
                pass
            await orch.flush_post_turn_tasks(timeout=5.0)

        client.portal.call(_execute_turns)
        assert len(tts_calls) == 2

        # Simulate page refresh via GET /api/chat/timeline
        tl_a = client.get("/api/chat/timeline", params={"room_key": "phone:dm:char_a"}, headers=headers)
        assert tl_a.status_code == 200, tl_a.text
        msgs_a = tl_a.json()["messages"]
        assert len(msgs_a) == 2

        user_msg_a, char_msg_a = msgs_a[0], msgs_a[1]
        assert user_msg_a["sender_type"] == "user"
        assert user_msg_a["audio_asset_id"] is None
        assert user_msg_a["audio_duration_ms"] is None
        assert user_msg_a["audio_used_default_voice"] is False

        assert char_msg_a["sender_type"] == "character"
        assert char_msg_a["content"] == "刷新页面后也要保留纯语音标记哦！"
        assert char_msg_a["audio_asset_id"] is not None
        assert char_msg_a["audio_duration_ms"] == 2500
        assert char_msg_a["audio_used_default_voice"] is True
        assert char_msg_a["metadata"]["voice_only"] is True
        assert char_msg_a["metadata"]["voice_source"] == "user_requested"
        assert char_msg_a["metadata"]["voice_target_sec"] == pytest.approx(12.0)

        # Verify served audio endpoint returns exact WAV bytes
        audio_resp = client.get(f"/api/audio/{char_msg_a['audio_asset_id']}", headers=headers)
        assert audio_resp.status_code == 200
        assert audio_resp.headers["content-type"].startswith("audio/wav")
        assert audio_resp.content == real_wav

        # Verify GET /api/chat/search also enriches audio metadata & voice_only
        search_resp = client.get(
            "/api/chat/search",
            params={"q": "纯语音标记", "room_key": "phone:dm:char_a"},
            headers=headers,
        )
        assert search_resp.status_code == 200, search_resp.text
        found = search_resp.json()["messages"]
        assert len(found) == 1
        assert found[0]["audio_duration_ms"] == 2500
        assert found[0]["audio_used_default_voice"] is True
        assert found[0]["metadata"]["voice_only"] is True

        # Bound-voice character char_b reports audio_used_default_voice=False
        tl_b = client.get("/api/chat/timeline", params={"room_key": "phone:dm:char_b"}, headers=headers)
        assert tl_b.status_code == 200, tl_b.text
        char_msg_b = next(m for m in tl_b.json()["messages"] if m["sender_type"] == "character")
        assert char_msg_b["audio_asset_id"] is not None
        assert char_msg_b["audio_duration_ms"] == 2500
        assert char_msg_b["audio_used_default_voice"] is False
        assert char_msg_b["metadata"]["voice_only"] is True
