"""Comprehensive permanent pytest suite for Bug #1 (Scheme 1A wakeup catchup)
and Bug #2 (Scheme 2A symmetric phone:group visibility, strict channel isolation,
in-person sleep isolation, perspective guard, and 4 visibility filter regressions).

Architecture & Testing Guarantees:
- Exercises REAL production service classes against REAL SQLite (`Database` + `run_migrations`):
  `RestGate`, `ScheduleService`, `BackgroundLifeScheduler`, `TimelineService`, `PromptComposer`,
  `TurnOrchestrator`, `MemorySummarizer`, `BackstageService`, `ProactiveEngine`, `PushDispatcher`,
  and `wardrobe_ai._load_chat_images_with_lookback`.
- ONLY external network boundaries are replaced with explicit deterministic `[STUB]` doubles:
  1. `[STUB: LLM]` (`_StubLLM`) for upstream LLM streaming/completion endpoints;
  2. `[STUB: ntfy HTTP]` (`httpx.MockTransport`) for outbound ntfy webhook HTTP POSTs;
  3. In-memory `_RecordingWSHub` spy for capturing WebSocket frames without live sockets.
- FastAPI `TestClient` E2E tests are guarded with `@pytest.mark.skipif(not _HAS_FASTAPI, ...)` so
  all pure async/SQLite tests run cleanly in minimal local environments AND 0 tests are skipped
  when running in the full server `.venv`.
"""

from __future__ import annotations

import asyncio
import base64
import json
import struct
import time
import zlib
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Callable
from zoneinfo import ZoneInfo

import httpx
import pytest

from app.chat.timeline_service import (
    TimelineService,
    get_unread_sleep_group_floor_seq,
    validate_and_save_upload,
)
from app.chat.turn_orchestrator import TurnOrchestrator, is_in_person_wake_message
from app.config import AppError, Settings
from app.db.crypto import SecretManager
from app.db.database import Database, utc_now_iso
from app.db.migrations import run_migrations
from app.llm.client import (
    LLMResult,
    LLMStreamChunk,
    _normalize_gemini_contents,
    _normalize_openai_chat_messages,
    _normalize_openai_responses_input,
)
from app.memory.summarizer import MemorySummarizer
from app.proactive.dispatcher import (
    PROACTIVE_RUNTIME_STATE_KEY,
    USER_REST_SILENCE_KEY,
    PushDispatcher,
    save_proactive_config,
)
from app.proactive.engine import ProactiveEngine
from app.prompt.composer import PromptComposer
from app.prompt.templates import split_system_like_aether_8320
from app.world import background_life as background_life_mod
from app.world.background_life import BackgroundLifeScheduler
from app.world.backstage_service import BackstageService
from app.world.rest_gate import (
    PHONE_READ_SCOPE_PREFIX,
    WAKEUP_PENDING_SCOPE_PREFIX,
    RestGate,
)
from app.world.schedule_service import ScheduleService, sync_character_state_from_slot
from app.world.wardrobe_ai import _load_chat_images_with_lookback

try:
    from fastapi.testclient import TestClient

    from app.main import create_app

    _HAS_FASTAPI = True
except ImportError:  # pragma: no cover - allows non-HTTP suite execution without fastapi
    _HAS_FASTAPI = False

_SKIP_WITHOUT_FASTAPI = pytest.mark.skipif(
    not _HAS_FASTAPI,
    reason="fastapi not installed in local environment",
)

SH_TZ = ZoneInfo("Asia/Shanghai")
TEST_PASSWORD = "WakeupIsoTestPassword!2026"
BASE_DATE = "2026-12-09"

CHAR_LINXI = "char_linxi"
CHAR_BAITAO = "char_baitao"
CHAR_EXTRA = "char_extra"


# ---------------------------------------------------------------------------
# Shared Helpers & Explicit [STUB] External Network Boundaries
# ---------------------------------------------------------------------------


def _make_minimal_png(rgb: tuple[int, int, int] = (255, 0, 0)) -> bytes:
    """Create a genuine minimal 1x1 PNG with valid PNG signature and CRC."""
    r, g, b = rgb

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    raw_scanline = bytes([0, r, g, b])
    idat = zlib.compress(raw_scanline)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def _utc_iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


async def _collect_events(stream: AsyncIterator[dict[str, Any]]) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    async for evt in stream:
        events.append(evt)
    return events


def _flatten_messages_text_and_images(
    messages: list[dict[str, Any]],
) -> tuple[str, list[str]]:
    """Extract all text fragments and all `image_url` data URIs from composed OpenAI messages."""
    text_chunks: list[str] = []
    image_urls: list[str] = []
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, str):
            text_chunks.append(content)
        elif isinstance(content, list):
            for part in content:
                if not isinstance(part, dict):
                    continue
                if part.get("type") == "text":
                    text_chunks.append(str(part.get("text") or ""))
                elif part.get("type") == "image_url":
                    url = str((part.get("image_url") or {}).get("url") or "")
                    if url:
                        image_urls.append(url)
    return "\n".join(text_chunks), image_urls


def _parse_sse_events(body: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for block in body.split("\n\n"):
        block = block.strip()
        if not block:
            continue
        for line in block.splitlines():
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))
    return events


class _RecordingWSHub:
    """In-memory WebSocket broadcast spy compatible with WSHub & PushDispatcher."""

    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any], tuple[str, ...] | None]] = []

    async def broadcast(
        self,
        event_type: str,
        payload: dict[str, Any],
        *,
        client_types: tuple[str, ...] | None = None,
    ) -> int:
        self.events.append((event_type, dict(payload), client_types))
        return 1

    def active_count(self, client_type: str | None = None) -> int:
        return 0

    def by_type(self, event_type: str) -> list[dict[str, Any]]:
        return [payload for et, payload, _ct in self.events if et == event_type]

    def clear(self) -> None:
        self.events.clear()


class _StubLLM:
    """[STUB: LLM] Deterministic external LLM double for stream_chat() and complete()."""

    def __init__(
        self,
        *,
        stream_handler: Callable[[dict[str, Any], int], Any] | None = None,
        complete_handler: Callable[[dict[str, Any], int], Any] | None = None,
        default_reply: str = "刚看到你的消息啦，我现在回复你。",
    ) -> None:
        self._stream_handler = stream_handler
        self._complete_handler = complete_handler
        self.default_reply = default_reply
        self.stream_calls: list[dict[str, Any]] = []
        self.complete_calls: list[dict[str, Any]] = []

    async def stream_chat(
        self,
        *,
        purpose: str = "chat_main",
        system_prompt: str = "",
        messages: list[dict[str, Any]] | None = None,
        manifest: dict[str, Any] | None = None,
        character_id: str | None = None,
        cancel_event: asyncio.Event | None = None,
        **_kwargs: Any,
    ) -> AsyncIterator[LLMStreamChunk]:
        start_mono = time.monotonic()
        call_idx = len(self.stream_calls) + 1
        call_record: dict[str, Any] = {
            "idx": call_idx,
            "purpose": purpose,
            "system_prompt": system_prompt,
            "messages": list(messages or []),
            "manifest": manifest,
            "character_id": character_id,
            "start_mono": start_mono,
            "end_mono": start_mono,
        }
        self.stream_calls.append(call_record)

        if self._stream_handler is not None:
            spec = self._stream_handler(call_record, call_idx)
            if asyncio.iscoroutine(spec):
                spec = await spec
        else:
            spec = {"content": self.default_reply}

        if isinstance(spec, Exception):
            call_record["end_mono"] = time.monotonic()
            raise spec

        if isinstance(spec, str):
            spec = {"content": spec}

        delay_s = float(spec.get("delay_s", 0.0))
        if delay_s > 0:
            await asyncio.sleep(delay_s)

        trace_id = str(spec.get("trace_id") or f"tr_stub_stream_{call_idx}")
        if spec.get("raise_error"):
            call_record["end_mono"] = time.monotonic()
            raise AppError(
                str(spec["raise_error"]),
                str(spec.get("error_message") or "Simulated upstream LLM failure"),
                status_code=502,
                detail={"trace_id": trace_id},
            )

        content = str(spec.get("content", self.default_reply))
        if content:
            yield LLMStreamChunk(kind="content", delta=content)
        call_record["end_mono"] = time.monotonic()
        yield LLMStreamChunk(
            kind="done",
            result=LLMResult(
                content=content,
                thought_content="",
                raw_reasoning="",
                trace_id=trace_id,
                provider_id="stub_provider",
                model_id="stub_chat_main",
            ),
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
        **_kwargs: Any,
    ) -> LLMResult:
        call_idx = len(self.complete_calls) + 1
        call_record = {
            "idx": call_idx,
            "purpose": purpose,
            "system_prompt": system_prompt,
            "messages": list(messages),
            "manifest": manifest,
            "character_id": character_id,
            "params": dict(params or {}),
        }
        self.complete_calls.append(call_record)

        if self._complete_handler is not None:
            outcome = self._complete_handler(call_record, call_idx)
            if asyncio.iscoroutine(outcome):
                outcome = await outcome
        else:
            outcome = {
                "should_revise": False,
                "revisions": [],
                "changes": [],
                "gift": {"is_clothing_gift": False},
            }

        if isinstance(outcome, Exception):
            raise outcome
        if isinstance(outcome, LLMResult):
            return outcome
        text = outcome if isinstance(outcome, str) else json.dumps(outcome, ensure_ascii=False)
        return LLMResult(
            content=text,
            thought_content="",
            raw_reasoning="",
            trace_id=f"tr_stub_complete_{call_idx}",
            provider_id="stub_provider",
            model_id=f"stub_{purpose}",
        )


async def _seed_24h_slots(
    db: Database,
    character_id: str,
    local_date: str,
    *,
    default_room: str = "home_char_a_bedroom",
    default_activity: str = "在屋里休息看书",
    overrides: dict[int, tuple[str, str, str]] | None = None,
) -> None:
    """Seed 24 hourly schedule_slots for deterministic BackgroundLifeScheduler ticks.

    overrides maps hour -> (room_id, activity, detail_note).
    """
    now_iso = utc_now_iso()
    ov = overrides or {}
    async with db.write_transaction() as conn:
        await conn.execute(
            "DELETE FROM schedule_slots WHERE character_id = ? AND local_date = ?",
            (character_id, local_date),
        )
        for h in range(24):
            room_id, act, note = ov.get(h, (default_room, default_activity, ""))
            await conn.execute(
                """
                INSERT INTO schedule_slots (
                  character_id, local_date, hour, start_minute, duration_minutes,
                  room_id, activity, detail_note, companion_with_json,
                  status, execution_receipt, source, locked_by_user, updated_at
                )
                VALUES (?, ?, ?, 0, 60, ?, ?, ?, '[]', 'planned', NULL, 'daily_gen', 0, ?)
                """,
                (character_id, local_date, h, room_id, act, note, now_iso),
            )


async def _init_env(
    tmp_path: Path,
    *,
    stream_handler: Callable[[dict[str, Any], int], Any] | None = None,
    complete_handler: Callable[[dict[str, Any], int], Any] | None = None,
    default_reply: str = "刚看到你的消息啦，我现在回复你。",
    sleep_gate_enabled: bool = True,
    linxi_sleep: str = "asleep",
    baitao_sleep: str = "awake",
    linxi_room: str = "home_char_a_bedroom",
    baitao_room: str = "home_living",
    user_room_id: str = "home_my_bedroom",
    seed_extra_char: bool = False,
    with_proactive_engine: bool = False,
    wakeup_group_stagger_seconds: float = 0.0,
    wakeup_max_retries: int = 2,
    subdir: str = "data",
) -> dict[str, Any]:
    """Spin up real SQLite + real backend services with [STUB: LLM] and [STUB: ntfy HTTP]."""
    settings = Settings(data_dir=tmp_path / subdir, admin_password=TEST_PASSWORD)
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    await run_migrations(db)
    secrets = SecretManager(settings.secret_path)

    await db.set_config("sleep_gate_enabled", sleep_gate_enabled)
    await db.set_config("phone_debounce_enabled", False)
    await db.set_config("user_room_id", user_room_id)
    await db.set_config("user_persona", {"name": "林阳", "description": "潮汐小镇温柔的房东"})
    await db.set_config("system_timezone", "Asia/Shanghai")

    now_iso = utc_now_iso()
    chars: list[tuple[str, str, str, str, str, str, int, str, str]] = [
        (
            CHAR_LINXI,
            "林汐",
            json.dumps(["小莉"], ensure_ascii=False),
            "昼伏夜出的傲娇吸血鬼插画师",
            "<Role_Profile>\n林汐是嘴硬心软的傲娇吸血鬼插画师，白天习惯补眠，醒来后会认真回复手机消息。\n</Role_Profile>",
            '{"bedroom_room_id":"home_char_a_bedroom","wake_hour":12,"sleep_hour":3}',
            0,
            linxi_room,
            linxi_sleep,
        ),
        (
            CHAR_BAITAO,
            "白桃",
            json.dumps(["米茨"], ensure_ascii=False),
            "软乎乎元气的室友",
            "<Role_Profile>\n白桃是元气温软的室友，作息规律，喜欢在客厅和大家聊日常。\n</Role_Profile>",
            '{"bedroom_room_id":"home_char_b_bedroom","wake_hour":8,"sleep_hour":23}',
            1,
            baitao_room,
            baitao_sleep,
        ),
    ]
    if seed_extra_char:
        chars.append(
            (
                CHAR_EXTRA,
                "苏清禾",
                json.dumps(["清禾"], ensure_ascii=False),
                "冷静细心的邻居",
                "<Role_Profile>\n苏清禾经常在厨房泡茶看书。\n</Role_Profile>",
                '{"bedroom_room_id":"home_kitchen","wake_hour":7,"sleep_hour":22}',
                2,
                "home_kitchen",
                "awake",
            )
        )

    async with db.write_transaction() as conn:
        for cid, name, aliases_json, bio, persona, routine, sort_ord, room_id, slp in chars:
            await conn.execute(
                """
                INSERT INTO characters (
                  id, name, aliases_json, short_bio, persona_text,
                  default_routine_json, sort_order, enabled, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
                """,
                (cid, name, aliases_json, bio, persona, routine, sort_ord, now_iso, now_iso),
            )
            await conn.execute(
                """
                INSERT INTO character_states (
                  character_id, room_id, activity_text, activity_basis,
                  energy, mood_joy, mood_anger, mood_sorrow, mood_fear,
                  mood_updated_at, sleep_state, busy_until, conditions_json,
                  input_epoch, updated_at
                )
                VALUES (?, ?, ?, 'planned', 80, 6.0, 6.0, 6.0, 6.0, ?, ?, NULL, '[]', 1, ?)
                """,
                (
                    cid,
                    room_id,
                    "在卧室熟睡" if slp == "asleep" else "在屋里闲坐",
                    now_iso,
                    slp,
                    now_iso,
                ),
            )

    ws_hub = _RecordingWSHub()
    stub_llm = _StubLLM(
        stream_handler=stream_handler,
        complete_handler=complete_handler,
        default_reply=default_reply,
    )

    ntfy_requests: list[dict[str, Any]] = []

    def _ntfy_mock_handler(request: httpx.Request) -> httpx.Response:
        # [STUB: ntfy HTTP] Record outbound webhook POST without hitting real network.
        ntfy_requests.append(
            {
                "method": request.method,
                "url": str(request.url),
                "headers": dict(request.headers),
                "body": request.content.decode("utf-8", errors="replace"),
            }
        )
        return httpx.Response(200, text="ok")

    ntfy_http_client = httpx.AsyncClient(transport=httpx.MockTransport(_ntfy_mock_handler))
    await save_proactive_config(
        db,
        secrets,
        {
            "enabled": True,
            "quiet_start": "23:30",
            "quiet_end": "08:00",
            "ntfy_enabled": True,
            "ntfy_url": "http://stub-ntfy.local",
            "ntfy_topic": "rp-town-wakeup-test",
            "public_base_url": "https://town.example.test",
            "native_apk_push_enabled": False,
        },
    )

    timeline = TimelineService(db, settings)
    rest_gate = RestGate(db, settings)
    composer = PromptComposer(db, settings, timeline)
    schedule_service = ScheduleService(
        db,
        settings,
        llm_client=stub_llm,
        rest_gate=rest_gate,
        ws_hub=ws_hub,
    )
    push_dispatcher = PushDispatcher(
        db,
        settings,
        secrets,
        ws_hub=ws_hub,
        http_client=ntfy_http_client,
    )
    proactive_engine = (
        ProactiveEngine(
            db,
            settings,
            secrets,
            timeline_service=timeline,
            dispatcher=push_dispatcher,
            ws_hub=ws_hub,
        )
        if with_proactive_engine
        else None
    )
    orchestrator = TurnOrchestrator(
        db=db,
        settings=settings,
        llm_client=stub_llm,
        prompt_composer=composer,
        timeline_service=timeline,
        rest_gate=rest_gate,
        ws_hub=ws_hub,
        proactive_engine=proactive_engine,
    )
    scheduler = BackgroundLifeScheduler(
        db=db,
        settings=settings,
        schedule_service=schedule_service,
        rest_gate=rest_gate,
        ws_hub=ws_hub,
        llm_client=stub_llm,
        turn_orchestrator=orchestrator,
        push_dispatcher=push_dispatcher,
        wakeup_group_stagger_seconds=wakeup_group_stagger_seconds,
        wakeup_max_retries=wakeup_max_retries,
    )
    schedule_service.set_wakeup_callback(scheduler.handle_external_wakeup)

    summarizer = MemorySummarizer(db, settings, stub_llm, ws_hub=ws_hub)
    backstage = BackstageService(db, settings, stub_llm, timeline_service=timeline, ws_hub=ws_hub)

    return {
        "settings": settings,
        "db": db,
        "secrets": secrets,
        "ws_hub": ws_hub,
        "llm": stub_llm,
        "ntfy_requests": ntfy_requests,
        "ntfy_http_client": ntfy_http_client,
        "timeline": timeline,
        "rest_gate": rest_gate,
        "composer": composer,
        "schedule_service": schedule_service,
        "push_dispatcher": push_dispatcher,
        "proactive_engine": proactive_engine,
        "orchestrator": orchestrator,
        "scheduler": scheduler,
        "summarizer": summarizer,
        "backstage": backstage,
    }


async def _close_env(env: dict[str, Any]) -> None:
    await env["scheduler"].stop()
    await env["orchestrator"].flush_post_turn_tasks(timeout=3.0)
    await env["ntfy_http_client"].aclose()
    await env["db"].close()


async def _get_cursor_seq(db: Database, character_id: str, scope_key: str) -> int | None:
    row = await db.fetchone(
        "SELECT last_seen_seq FROM character_read_cursors WHERE character_id = ? AND scope_key = ?",
        (character_id, scope_key),
    )
    return int(row["last_seen_seq"]) if row is not None else None


# ===========================================================================
# PART 1: Bug #1 — Scheme 1A Wakeup Automatic Catchup Full Pipeline
# ===========================================================================


async def test_wakeup_transition_asleep_to_drowsy_triggers_once_and_drowsy_to_awake_never_retriggers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`asleep -> drowsy` sets woke_up=True; `drowsy -> awake` sets woke_up=False (zero duplicate catchup)."""
    env = await _init_env(
        tmp_path,
        linxi_sleep="asleep",
        baitao_sleep="awake",
        default_reply="唔…刚迷迷糊糊醒来就看到你的消息了。",
    )
    try:
        db: Database = env["db"]
        rest_gate: RestGate = env["rest_gate"]
        orchestrator: TurnOrchestrator = env["orchestrator"]
        scheduler: BackgroundLifeScheduler = env["scheduler"]
        ws_hub: _RecordingWSHub = env["ws_hub"]
        llm: _StubLLM = env["llm"]

        # 1. Direct RestGate.set_sleep_state state-machine contract
        r_stay_asleep = await rest_gate.set_sleep_state(CHAR_LINXI, "asleep")
        assert r_stay_asleep == {"prev_state": "asleep", "new_state": "asleep", "woke_up": False}

        r_asleep_to_drowsy = await rest_gate.set_sleep_state(CHAR_LINXI, "drowsy")
        assert r_asleep_to_drowsy == {"prev_state": "asleep", "new_state": "drowsy", "woke_up": True}

        r_drowsy_to_awake = await rest_gate.set_sleep_state(CHAR_LINXI, "awake")
        assert r_drowsy_to_awake == {"prev_state": "drowsy", "new_state": "awake", "woke_up": False}

        r_awake_to_awake = await rest_gate.set_sleep_state(CHAR_LINXI, "awake")
        assert r_awake_to_awake == {"prev_state": "awake", "new_state": "awake", "woke_up": False}

        # Direct asleep -> awake also returns woke_up=True
        await rest_gate.set_sleep_state(CHAR_LINXI, "asleep")
        r_direct_awake = await rest_gate.set_sleep_state(CHAR_LINXI, "awake")
        assert r_direct_awake == {"prev_state": "asleep", "new_state": "awake", "woke_up": True}

        # 2. sync_character_state_from_slot contract: asleep -> drowsy (True) -> awake (False)
        await rest_gate.set_sleep_state(CHAR_LINXI, "asleep")
        drowsy_slot = {
            "hour": 11,
            "room_id": "home_char_a_bedroom",
            "activity": "迷迷糊糊赖床",
            "detail_note": "刚睁开眼还犯困",
            "execution_receipt": None,
        }
        awake_slot = {
            "hour": 12,
            "room_id": "home_char_a_bedroom",
            "activity": "起床洗漱整理",
            "detail_note": "",
            "execution_receipt": None,
        }
        async with db.write_transaction() as conn:
            diff_1 = await sync_character_state_from_slot(conn, CHAR_LINXI, drowsy_slot)
            diff_2 = await sync_character_state_from_slot(conn, CHAR_LINXI, awake_slot)
        assert diff_1["old_sleep_state"] == "asleep"
        assert diff_1["new_sleep_state"] == "drowsy"
        assert diff_1["woke_up"] is True
        assert diff_2["old_sleep_state"] == "drowsy"
        assert diff_2["new_sleep_state"] == "awake"
        assert diff_2["woke_up"] is False

        # 3. Full BackgroundLifeScheduler minute-sync tick: asleep -> drowsy triggers catchup ONCE,
        #    subsequent drowsy -> awake NEVER retriggers character.woke_up or catchup LLM.
        daytime_dt = datetime(2026, 12, 9, 11, 5, tzinfo=SH_TZ)
        monkeypatch.setattr(
            background_life_mod,
            "_resolve_local_dt",
            lambda tz, now=None: daytime_dt if now is None else now.astimezone(tz),
        )
        await rest_gate.set_sleep_state(CHAR_LINXI, "asleep")
        await _seed_24h_slots(
            db,
            CHAR_LINXI,
            BASE_DATE,
            overrides={
                10: ("home_char_a_bedroom", "在卧室深度睡眠", ""),
                11: ("home_char_a_bedroom", "迷迷糊糊赖床", "有点困倦"),
                12: ("home_living", "起床吃早午饭", ""),
            },
        )
        await _seed_24h_slots(db, CHAR_BAITAO, BASE_DATE, default_room="home_living", default_activity="在客厅看书")

        # Send a phone DM while Linxi is asleep
        dm_events = await _collect_events(
            orchestrator.send_turn(
                channel="phone",
                room_key=f"phone:dm:{CHAR_LINXI}",
                visible_char_ids=[CHAR_LINXI],
                content="林汐，醒来记得喝温水呀。",
            )
        )
        assert any(e.get("type") == "defer_asleep" and e.get("character_id") == CHAR_LINXI for e in dm_events)
        assert len(llm.stream_calls) == 0

        ws_hub.clear()
        tick_drowsy = await scheduler.run_minute_sync_tick(now=datetime(2026, 12, 9, 11, 5, tzinfo=SH_TZ))
        await scheduler.flush_wakeup_tasks(timeout=5.0)

        woke_events_1 = ws_hub.by_type("character.woke_up")
        assert len(woke_events_1) == 1
        assert woke_events_1[0]["character_id"] == CHAR_LINXI
        assert woke_events_1[0]["sleep_state"] == "drowsy"
        assert woke_events_1[0]["unread_count"] == 1
        assert woke_events_1[0]["catching_up"] is True
        assert len(tick_drowsy["woke_up"]) == 1
        assert len(llm.stream_calls) == 1

        # Next hour: drowsy -> awake MUST NOT fire character.woke_up or another catchup
        ws_hub.clear()
        tick_awake = await scheduler.run_minute_sync_tick(now=datetime(2026, 12, 9, 12, 5, tzinfo=SH_TZ))
        await scheduler.flush_wakeup_tasks(timeout=5.0)

        assert tick_awake["woke_up"] == []
        assert ws_hub.by_type("character.woke_up") == []
        assert len(llm.stream_calls) == 1
    finally:
        await _close_env(env)


async def test_per_channel_wakeup_cursors_and_unread_isolation_dm_vs_group(tmp_path: Path) -> None:
    """Replying in `phone:dm:{cid}` clears ONLY DM pending/cursor and NEVER swallows `phone:group` unread."""
    env = await _init_env(tmp_path, linxi_sleep="asleep", baitao_sleep="awake")
    try:
        db: Database = env["db"]
        rest_gate: RestGate = env["rest_gate"]
        orchestrator: TurnOrchestrator = env["orchestrator"]

        dm_room = f"phone:dm:{CHAR_LINXI}"
        group_room = "phone:group"

        # 1. While Linxi sleeps, send 2 messages in DM and 2 messages in group
        dm_ev1 = await _collect_events(
            orchestrator.send_turn(
                channel="phone", room_key=dm_room, visible_char_ids=[CHAR_LINXI], content="私聊消息1"
            )
        )
        dm_ev2 = await _collect_events(
            orchestrator.send_turn(
                channel="phone", room_key=dm_room, visible_char_ids=[CHAR_LINXI], content="私聊消息2"
            )
        )
        grp_ev1 = await _collect_events(
            orchestrator.send_turn(
                channel="phone",
                room_key=group_room,
                visible_char_ids=[CHAR_BAITAO, CHAR_LINXI],
                content="群聊消息1：晚上吃火锅吗",
            )
        )
        grp_ev2 = await _collect_events(
            orchestrator.send_turn(
                channel="phone",
                room_key=group_room,
                visible_char_ids=[CHAR_BAITAO, CHAR_LINXI],
                content="群聊消息2：买了草莓蛋糕",
            )
        )

        dm_seq1 = next(e["seq"] for e in dm_ev1 if e.get("type") == "user_saved")
        dm_seq2 = next(e["seq"] for e in dm_ev2 if e.get("type") == "user_saved")
        grp_seq1 = next(e["seq"] for e in grp_ev1 if e.get("type") == "user_saved")
        grp_seq2 = next(e["seq"] for e in grp_ev2 if e.get("type") == "user_saved")

        pending_before = await rest_gate.get_pending_wakeup_rooms(CHAR_LINXI)
        assert set(pending_before.keys()) == {dm_room, group_room}
        assert pending_before[dm_room] == dm_seq2
        assert pending_before[group_room] == grp_seq2

        unread_before = await rest_gate.collect_wakeup_unread_by_room(CHAR_LINXI)
        assert set(unread_before.keys()) == {dm_room, group_room}
        assert [m["seq"] for m in unread_before[dm_room]] == [dm_seq1, dm_seq2]
        assert [m["seq"] for m in unread_before[group_room]] == [grp_seq1, grp_seq2]

        # 2. Linxi wakes to drowsy and user chats with her in DM first -> Linxi replies in DM only
        await rest_gate.set_sleep_state(CHAR_LINXI, "drowsy")
        dm_reply_events = await _collect_events(
            orchestrator.send_turn(
                channel="phone",
                room_key=dm_room,
                visible_char_ids=[CHAR_LINXI],
                content="醒啦？先跟我私聊两句",
            )
        )
        dm_reply_done = next(
            e for e in dm_reply_events if e.get("type") == "character_done" and e.get("character_id") == CHAR_LINXI
        )
        dm_reply_seq = int(dm_reply_done["seq"])

        # DM pending is cleared and phone_read cursor advanced; group pending & unread remain 100% intact!
        pending_after_dm = await rest_gate.get_pending_wakeup_rooms(CHAR_LINXI)
        assert set(pending_after_dm.keys()) == {group_room}
        assert pending_after_dm[group_room] == grp_seq2
        assert await _get_cursor_seq(db, CHAR_LINXI, f"{WAKEUP_PENDING_SCOPE_PREFIX}{dm_room}") is None
        dm_read_cursor = await _get_cursor_seq(db, CHAR_LINXI, f"{PHONE_READ_SCOPE_PREFIX}{dm_room}")
        assert dm_read_cursor is not None and dm_read_cursor >= dm_reply_seq

        unread_after_dm = await rest_gate.collect_wakeup_unread_by_room(CHAR_LINXI)
        assert set(unread_after_dm.keys()) == {group_room}
        assert [m["seq"] for m in unread_after_dm[group_room]] == [grp_seq1, grp_seq2]

        # 3. Concurrency fence: clear_wakeup_pending with older up_to_seq MUST preserve newer pending_seq
        await rest_gate.clear_wakeup_pending(CHAR_LINXI, group_room, up_to_seq=grp_seq1)
        assert await _get_cursor_seq(db, CHAR_LINXI, f"{WAKEUP_PENDING_SCOPE_PREFIX}{group_room}") == grp_seq2
    finally:
        await _close_env(env)


async def test_background_scheduler_wakeup_catchup_and_push_positive_and_dnd_silence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """BackgroundLifeScheduler executes TurnOrchestrator catchup (`is_proactive=0`), broadcasts
    real unread_count/catching_up, and dispatches PushDispatcher (positive + DND quiet_hours + user_rest_silence)."""
    env = await _init_env(
        tmp_path,
        linxi_sleep="asleep",
        baitao_sleep="awake",
        default_reply="揉揉眼睛刚醒来，你留的两条消息我都看见啦！",
    )
    try:
        db: Database = env["db"]
        rest_gate: RestGate = env["rest_gate"]
        orchestrator: TurnOrchestrator = env["orchestrator"]
        scheduler: BackgroundLifeScheduler = env["scheduler"]
        ws_hub: _RecordingWSHub = env["ws_hub"]
        llm: _StubLLM = env["llm"]
        ntfy_requests: list[dict[str, Any]] = env["ntfy_requests"]

        dm_room = f"phone:dm:{CHAR_LINXI}"
        await _seed_24h_slots(
            db,
            CHAR_LINXI,
            BASE_DATE,
            overrides={
                13: ("home_char_a_bedroom", "迷迷糊糊赖床", "刚睁眼"),
                14: ("home_char_a_bedroom", "醒来喝水", ""),
                15: ("home_char_a_bedroom", "起床整理画具", ""),
            },
        )
        await _seed_24h_slots(db, CHAR_BAITAO, BASE_DATE, default_room="home_living", default_activity="在客厅看书")

        # ---- Case A: Positive daytime wakeup catchup + real PushDispatcher push ----
        daytime_13 = datetime(2026, 12, 9, 13, 10, tzinfo=SH_TZ)
        monkeypatch.setattr(
            background_life_mod,
            "_resolve_local_dt",
            lambda tz, now=None: daytime_13 if now is None else now.astimezone(tz),
        )

        ev1 = await _collect_events(
            orchestrator.send_turn(
                channel="phone", room_key=dm_room, visible_char_ids=[CHAR_LINXI], content="午休醒来记得看画稿"
            )
        )
        ev2 = await _collect_events(
            orchestrator.send_turn(
                channel="phone", room_key=dm_room, visible_char_ids=[CHAR_LINXI], content="顺便回我一下晚饭吃啥"
            )
        )
        seq1 = next(e["seq"] for e in ev1 if e.get("type") == "user_saved")
        seq2 = next(e["seq"] for e in ev2 if e.get("type") == "user_saved")

        ws_hub.clear()
        ntfy_requests.clear()
        await scheduler.run_minute_sync_tick(now=daytime_13)
        await scheduler.flush_wakeup_tasks(timeout=5.0)

        woke_payloads = ws_hub.by_type("character.woke_up")
        assert len(woke_payloads) == 1
        wp = woke_payloads[0]
        assert wp["character_id"] == CHAR_LINXI
        assert wp["unread_count"] == 2
        assert wp["unread_rooms"] == [dm_room]
        assert wp["catching_up"] is True
        assert [m["seq"] for m in wp["unread_messages"]] == [seq1, seq2]

        # Verify persisted reply in original DM channel with is_proactive=0
        reply_row = await db.fetchone(
            """
            SELECT id, seq, room_key, channel, sender_type, sender_id, is_proactive, content
            FROM timeline_messages
            WHERE room_key = ? AND sender_type = 'character' AND sender_id = ? AND recalled_at IS NULL
            ORDER BY seq DESC LIMIT 1
            """,
            (dm_room, CHAR_LINXI),
        )
        assert reply_row is not None
        assert int(reply_row["is_proactive"]) == 0
        assert int(reply_row["seq"]) > seq2
        assert "刚醒来" in str(reply_row["content"])

        # Prompt passed to [STUB: LLM] carried wakeup hint and both deferred user messages
        assert len(llm.stream_calls) == 1
        assert "【刚刚睡醒看手机】" in llm.stream_calls[0]["system_prompt"]
        call_text, _ = _flatten_messages_text_and_images(llm.stream_calls[0]["messages"])
        assert "午休醒来记得看画稿" in call_text
        assert "顺便回我一下晚饭吃啥" in call_text

        # Cursors updated & pending cleared
        assert await _get_cursor_seq(db, CHAR_LINXI, f"{WAKEUP_PENDING_SCOPE_PREFIX}{dm_room}") is None
        read_seq = await _get_cursor_seq(db, CHAR_LINXI, f"{PHONE_READ_SCOPE_PREFIX}{dm_room}")
        assert read_seq is not None and read_seq >= int(reply_row["seq"])

        # Real PushDispatcher delivered both Web WS proactive.push AND ntfy HTTP POST (with room_key & click_url)
        push_ws = ws_hub.by_type("proactive.push")
        assert len(push_ws) == 1
        assert push_ws[0]["intent"] == "wakeup_catchup"
        assert push_ws[0]["character_id"] == CHAR_LINXI
        assert push_ws[0]["message_id"] == int(reply_row["id"])
        assert push_ws[0]["room_key"] == dm_room
        assert push_ws[0]["click_url"] == f"https://town.example.test/phone/{CHAR_LINXI}"
        assert len(ntfy_requests) == 1
        assert ntfy_requests[0]["body"].startswith("睡醒回复了你的留言")
        assert "揉揉眼睛刚醒来" in ntfy_requests[0]["body"]
        assert ntfy_requests[0]["headers"].get("click") == f"https://town.example.test/phone/{CHAR_LINXI}"

        # ---- Case B: Negative DND (quiet_hours 23:30-08:00 at local 02:00) suppresses push ----
        quiet_02 = datetime(2026, 12, 9, 2, 15, tzinfo=SH_TZ)
        monkeypatch.setattr(
            background_life_mod,
            "_resolve_local_dt",
            lambda tz, now=None: quiet_02 if now is None else now.astimezone(tz),
        )
        await rest_gate.set_sleep_state(CHAR_LINXI, "asleep")
        await _collect_events(
            orchestrator.send_turn(
                channel="phone", room_key=dm_room, visible_char_ids=[CHAR_LINXI], content="凌晨留一条勿扰测试"
            )
        )
        ws_hub.clear()
        ntfy_requests.clear()
        await scheduler.run_minute_sync_tick(now=datetime(2026, 12, 9, 14, 10, tzinfo=SH_TZ))
        await scheduler.flush_wakeup_tasks(timeout=5.0)

        # Reply still persisted & pending cleared, but 0 push notifications during quiet_hours!
        assert len(llm.stream_calls) == 2
        assert await _get_cursor_seq(db, CHAR_LINXI, f"{WAKEUP_PENDING_SCOPE_PREFIX}{dm_room}") is None
        assert ws_hub.by_type("proactive.push") == []
        assert ntfy_requests == []

        # ---- Case C: Negative user_rest_silence_until (future UTC) suppresses push even in daytime ----
        daytime_15 = datetime(2026, 12, 9, 15, 10, tzinfo=SH_TZ)
        monkeypatch.setattr(
            background_life_mod,
            "_resolve_local_dt",
            lambda tz, now=None: daytime_15 if now is None else now.astimezone(tz),
        )
        future_silence = _utc_iso(datetime.now(timezone.utc) + timedelta(hours=2))
        await db.set_config(USER_REST_SILENCE_KEY, {"until": future_silence, "reason": "nap"})

        await rest_gate.set_sleep_state(CHAR_LINXI, "asleep")
        await _collect_events(
            orchestrator.send_turn(
                channel="phone", room_key=dm_room, visible_char_ids=[CHAR_LINXI], content="我在午休别推通知"
            )
        )
        ws_hub.clear()
        ntfy_requests.clear()
        await scheduler.run_minute_sync_tick(now=daytime_15)
        await scheduler.flush_wakeup_tasks(timeout=5.0)

        assert len(llm.stream_calls) == 3
        assert await _get_cursor_seq(db, CHAR_LINXI, f"{WAKEUP_PENDING_SCOPE_PREFIX}{dm_room}") is None
        assert ws_hub.by_type("proactive.push") == []
        assert ntfy_requests == []
    finally:
        await _close_env(env)


async def test_dual_character_simultaneous_wakeup_in_phone_group_serial_staggered(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two characters waking simultaneously into `phone:group` catch up serially with stagger so #2 sees #1's reply."""
    stagger_s = 0.15
    reply_by_char = {
        CHAR_LINXI: "LINXI_FIRST_GROUP_WAKEUP_REPLY_901：刚醒来，蛋糕我也要吃一口。",
        CHAR_BAITAO: "BAITAO_GROUP_WAKEUP_REPLY_902：哈哈我也刚醒，看到群里消息啦！",
    }

    def _stream_handler(call: dict[str, Any], _n: int) -> dict[str, Any]:
        cid = str(call["character_id"] or "")
        return {"content": reply_by_char[cid], "delay_s": 0.03}

    env = await _init_env(
        tmp_path,
        stream_handler=_stream_handler,
        linxi_sleep="asleep",
        baitao_sleep="asleep",
        wakeup_group_stagger_seconds=stagger_s,
    )
    try:
        db: Database = env["db"]
        orchestrator: TurnOrchestrator = env["orchestrator"]
        scheduler: BackgroundLifeScheduler = env["scheduler"]
        llm: _StubLLM = env["llm"]
        ntfy_requests: list[dict[str, Any]] = env["ntfy_requests"]

        daytime_09 = datetime(2026, 12, 9, 9, 10, tzinfo=SH_TZ)
        monkeypatch.setattr(
            background_life_mod,
            "_resolve_local_dt",
            lambda tz, now=None: daytime_09 if now is None else now.astimezone(tz),
        )

        # Both characters wake up at 09:00
        await _seed_24h_slots(
            db, CHAR_LINXI, BASE_DATE, overrides={9: ("home_char_a_bedroom", "起床伸懒腰", "")}
        )
        await _seed_24h_slots(
            db, CHAR_BAITAO, BASE_DATE, overrides={9: ("home_living", "起床吃早饭", "")}
        )

        # User sends a message in phone:group while BOTH are asleep
        evts = await _collect_events(
            orchestrator.send_turn(
                channel="phone",
                room_key="phone:group",
                visible_char_ids=[CHAR_LINXI, CHAR_BAITAO],
                content="早安小家伙们，桌上留了草莓可颂。",
            )
        )
        deferred_cids = {e["character_id"] for e in evts if e.get("type") == "defer_asleep"}
        assert deferred_cids == {CHAR_LINXI, CHAR_BAITAO}
        assert len(llm.stream_calls) == 0

        await scheduler.run_minute_sync_tick(now=daytime_09)
        await scheduler.flush_wakeup_tasks(timeout=5.0)

        assert len(llm.stream_calls) == 2
        first_call, second_call = llm.stream_calls[0], llm.stream_calls[1]
        assert {first_call["character_id"], second_call["character_id"]} == {CHAR_LINXI, CHAR_BAITAO}

        # Strict serialization & stagger gap: call #2 started strictly after call #1 finished + stagger
        assert second_call["start_mono"] >= first_call["end_mono"]
        assert (second_call["start_mono"] - first_call["end_mono"]) >= stagger_s * 0.7

        # Character #2 MUST see character #1's persisted reply in its prompt messages!
        first_reply_text = reply_by_char[str(first_call["character_id"])]
        second_prompt_text, _ = _flatten_messages_text_and_images(second_call["messages"])
        assert first_reply_text in second_prompt_text

        # Both replies persisted in phone:group with is_proactive=0 and symmetric visibility
        rows = await db.fetchall(
            """
            SELECT sender_id, visible_char_ids_json, is_proactive
            FROM timeline_messages
            WHERE room_key = 'phone:group' AND sender_type = 'character' AND recalled_at IS NULL
            ORDER BY seq ASC
            """
        )
        assert len(rows) == 2
        assert {str(r["sender_id"]) for r in rows} == {CHAR_LINXI, CHAR_BAITAO}
        for r in rows:
            assert int(r["is_proactive"]) == 0
            assert set(json.loads(r["visible_char_ids_json"])) == {CHAR_LINXI, CHAR_BAITAO}

        # Pending markers cleared for both & group push routing/wording dispatched (P1-2)
        assert await _get_cursor_seq(db, CHAR_LINXI, f"{WAKEUP_PENDING_SCOPE_PREFIX}phone:group") is None
        assert await _get_cursor_seq(db, CHAR_BAITAO, f"{WAKEUP_PENDING_SCOPE_PREFIX}phone:group") is None
        group_push_ws = env["ws_hub"].by_type("proactive.push")
        assert len(group_push_ws) == 2
        assert all(p["room_key"] == "phone:group" for p in group_push_ws)
        assert all(p["click_url"] == "https://town.example.test/phone/group" for p in group_push_ws)
        assert len(ntfy_requests) == 2
        assert all(req["body"].startswith("睡醒在群里回复了你的留言") for req in ntfy_requests)
        assert all(req["headers"].get("click") == "https://town.example.test/phone/group" for req in ntfy_requests)
    finally:
        await _close_env(env)


async def test_restart_recovery_sweep_idempotent_and_never_replays_history(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """After process restart, `_sweep_pending_wakeup_catchups()` catches up ONLY explicit
    `wakeup_pending:*` rooms, NEVER replays ancient unanswered history, and is idempotent."""
    env = await _init_env(
        tmp_path,
        linxi_sleep="awake",
        baitao_sleep="drowsy",
        default_reply="重启后补回你刚才的留言啦！",
    )
    try:
        db: Database = env["db"]
        timeline: TimelineService = env["timeline"]
        rest_gate: RestGate = env["rest_gate"]
        llm: _StubLLM = env["llm"]

        daytime = datetime(2026, 12, 9, 14, 0, tzinfo=SH_TZ)
        monkeypatch.setattr(
            background_life_mod,
            "_resolve_local_dt",
            lambda tz, now=None: daytime if now is None else now.astimezone(tz),
        )

        # Linxi (awake) has 2 old unanswered phone user messages with NO wakeup_pending:* row
        await timeline.append_message(
            channel="phone",
            room_key=f"phone:dm:{CHAR_LINXI}",
            sender_type="user",
            sender_id="user",
            visible_char_ids=[CHAR_LINXI],
            content="历史旧消息A（无 pending 标记，绝不能翻旧账）",
        )
        await timeline.append_message(
            channel="phone",
            room_key=f"phone:dm:{CHAR_LINXI}",
            sender_type="user",
            sender_id="user",
            visible_char_ids=[CHAR_LINXI],
            content="历史旧消息B（无 pending 标记，绝不能翻旧账）",
        )

        # Baitao (drowsy) has 1 deferred message WITH an explicit wakeup_pending:* row (crash mid-wakeup)
        baitao_dm = f"phone:dm:{CHAR_BAITAO}"
        pending_msg = await timeline.append_message(
            channel="phone",
            room_key=baitao_dm,
            sender_type="user",
            sender_id="user",
            visible_char_ids=[CHAR_BAITAO],
            content="白桃醒来帮我看下快递到了没",
        )
        await rest_gate.record_deferred_phone_message(CHAR_BAITAO, baitao_dm, int(pending_msg["seq"]))

        # Simulate process restart with a brand-new BackgroundLifeScheduler instance on the same DB
        restarted_scheduler = BackgroundLifeScheduler(
            db=db,
            settings=env["settings"],
            schedule_service=env["schedule_service"],
            rest_gate=rest_gate,
            ws_hub=env["ws_hub"],
            llm_client=llm,
            turn_orchestrator=env["orchestrator"],
            push_dispatcher=env["push_dispatcher"],
        )
        try:
            swept_1 = await restarted_scheduler._sweep_pending_wakeup_catchups()
            await restarted_scheduler.flush_wakeup_tasks(timeout=5.0)

            assert [item["character_id"] for item in swept_1] == [CHAR_BAITAO]
            assert swept_1[0]["rooms"] == [baitao_dm]
            assert len(llm.stream_calls) == 1
            assert llm.stream_calls[0]["character_id"] == CHAR_BAITAO

            # Zero replies generated for Linxi's historical unanswered messages!
            linxi_replies = await db.fetchall(
                "SELECT id FROM timeline_messages WHERE room_key = ? AND sender_type = 'character'",
                (f"phone:dm:{CHAR_LINXI}",),
            )
            assert linxi_replies == []

            # Baitao received 1 reply and pending was cleared
            baitao_replies = await db.fetchall(
                "SELECT id, is_proactive FROM timeline_messages WHERE room_key = ? AND sender_type = 'character'",
                (baitao_dm,),
            )
            assert len(baitao_replies) == 1
            assert int(baitao_replies[0]["is_proactive"]) == 0
            assert await _get_cursor_seq(db, CHAR_BAITAO, f"{WAKEUP_PENDING_SCOPE_PREFIX}{baitao_dm}") is None

            # Second sweep is strictly idempotent (0 rooms, 0 extra LLM calls)
            swept_2 = await restarted_scheduler._sweep_pending_wakeup_catchups()
            await restarted_scheduler.flush_wakeup_tasks(timeout=5.0)
            assert swept_2 == []
            assert len(llm.stream_calls) == 1
        finally:
            await restarted_scheduler.stop()
    finally:
        await _close_env(env)


async def test_wakeup_catchup_retry_cap_clears_pending_and_already_replied_skips(tmp_path: Path) -> None:
    """3 consecutive failures (max 2 retries) auto-clear pending to prevent retry storms;
    `already_replied` skips idempotently with 0 LLM calls and clears pending."""

    def _always_fail(_call: dict[str, Any], _n: int) -> dict[str, Any]:
        return {"raise_error": "ERR_UPSTREAM_TIMEOUT", "error_message": "Simulated LLM outage"}

    env = await _init_env(
        tmp_path,
        stream_handler=_always_fail,
        linxi_sleep="awake",
        baitao_sleep="awake",
        wakeup_max_retries=2,
    )
    try:
        db: Database = env["db"]
        timeline: TimelineService = env["timeline"]
        rest_gate: RestGate = env["rest_gate"]
        orchestrator: TurnOrchestrator = env["orchestrator"]
        scheduler: BackgroundLifeScheduler = env["scheduler"]
        llm: _StubLLM = env["llm"]

        # ---- Part A: 3 consecutive failures (1 initial + 2 retries) -> auto-clear pending ----
        linxi_dm = f"phone:dm:{CHAR_LINXI}"
        u_msg = await timeline.append_message(
            channel="phone",
            room_key=linxi_dm,
            sender_type="user",
            sender_id="user",
            visible_char_ids=[CHAR_LINXI],
            content="测试连续失败清理",
        )
        await rest_gate.record_deferred_phone_message(CHAR_LINXI, linxi_dm, int(u_msg["seq"]))

        # Attempt 1/3 -> fails, pending preserved
        await scheduler._sweep_pending_wakeup_catchups()
        await scheduler.flush_wakeup_tasks(timeout=5.0)
        assert len(llm.stream_calls) == 1
        assert await _get_cursor_seq(db, CHAR_LINXI, f"{WAKEUP_PENDING_SCOPE_PREFIX}{linxi_dm}") == int(u_msg["seq"])

        # Attempt 2/3 (retry 1/2) -> fails, pending preserved
        await scheduler._sweep_pending_wakeup_catchups()
        await scheduler.flush_wakeup_tasks(timeout=5.0)
        assert len(llm.stream_calls) == 2
        assert await _get_cursor_seq(db, CHAR_LINXI, f"{WAKEUP_PENDING_SCOPE_PREFIX}{linxi_dm}") == int(u_msg["seq"])

        # Attempt 3/3 (retry 2/2, exhausted!) -> fails & AUTO-CLEARS wakeup_pending
        await scheduler._sweep_pending_wakeup_catchups()
        await scheduler.flush_wakeup_tasks(timeout=5.0)
        assert len(llm.stream_calls) == 3
        assert await _get_cursor_seq(db, CHAR_LINXI, f"{WAKEUP_PENDING_SCOPE_PREFIX}{linxi_dm}") is None

        # Attempt 4 -> nothing pending, 0 extra LLM calls (no retry storm!)
        swept_4 = await scheduler._sweep_pending_wakeup_catchups()
        await scheduler.flush_wakeup_tasks(timeout=5.0)
        assert swept_4 == []
        assert len(llm.stream_calls) == 3

        # ---- Part B: `already_replied` idempotent skip ----
        baitao_dm = f"phone:dm:{CHAR_BAITAO}"
        u_msg_n = await timeline.append_message(
            channel="phone",
            room_key=baitao_dm,
            sender_type="user",
            sender_id="user",
            visible_char_ids=[CHAR_BAITAO],
            content="白桃在吗",
        )
        await rest_gate.record_deferred_phone_message(CHAR_BAITAO, baitao_dm, int(u_msg_n["seq"]))
        reply_n = await timeline.append_message(
            channel="phone",
            room_key=baitao_dm,
            sender_type="character",
            sender_id=CHAR_BAITAO,
            visible_char_ids=[CHAR_BAITAO],
            content="在的呀，我刚才已经回过啦。",
        )

        calls_before = len(llm.stream_calls)
        skip_res = await orchestrator.run_wakeup_catchup_turn(
            character_id=CHAR_BAITAO,
            room_key=baitao_dm,
            unread_messages=[u_msg_n],
            sleep_state="awake",
        )
        assert skip_res["status"] == "skipped"
        assert skip_res["reason"] == "already_replied"
        assert skip_res["seq"] == int(reply_n["seq"])
        assert len(llm.stream_calls) == calls_before
        assert await _get_cursor_seq(db, CHAR_BAITAO, f"{WAKEUP_PENDING_SCOPE_PREFIX}{baitao_dm}") is None
    finally:
        await _close_env(env)


# ===========================================================================
# PART 2: Bug #2 — Scheme 2A (12-09 Incident, Channel Isolation, Perspective,
#         In-Person Sleep Isolation, and 4 Visibility Filter Regressions)
# ===========================================================================


async def test_phone_group_semi_asleep_symmetric_visibility_and_asleep_side_effect_isolation(
    tmp_path: Path,
) -> None:
    """12-09 Incident Part A: Baitao awake + Linxi asleep in `phone:group` with image ->
    BOTH user msg & Baitao's reply carry both IDs in `visible_char_ids`, SSE emits `defer_asleep`,
    and Linxi's `input_epoch` & proactive state/pending records are completely untouched."""
    env = await _init_env(
        tmp_path,
        linxi_sleep="asleep",
        baitao_sleep="awake",
        linxi_room="home_char_a_bedroom",
        baitao_room="home_living",
        user_room_id="home_my_bedroom",
        with_proactive_engine=True,
        default_reply="BAITAO_GROUP_REPLY_1209：哇这个蛋糕看着好香呀！",
    )
    try:
        db: Database = env["db"]
        settings: Settings = env["settings"]
        orchestrator: TurnOrchestrator = env["orchestrator"]
        llm: _StubLLM = env["llm"]

        # Seed initial proactive runtime state and pending proactive records for BOTH characters
        old_ts = _utc_iso(datetime.now(timezone.utc) - timedelta(hours=3))
        await db.set_config(
            PROACTIVE_RUNTIME_STATE_KEY,
            {
                "characters": {
                    CHAR_LINXI: {"last_user_message_at": old_ts, "unanswered_reset_at": old_ts},
                    CHAR_BAITAO: {"last_user_message_at": old_ts, "unanswered_reset_at": old_ts},
                }
            },
        )
        now_iso = utc_now_iso()
        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO proactive_records (
                  character_id, intent, dedupe_key, status, delivery_channel,
                  fallback_used, created_at, updated_at
                )
                VALUES (?, 'care', 'dedupe_linxi_pending', 'pending', 'ntfy', 0, ?, ?)
                """,
                (CHAR_LINXI, now_iso, now_iso),
            )
            await conn.execute(
                """
                INSERT INTO proactive_records (
                  character_id, intent, dedupe_key, status, delivery_channel,
                  fallback_used, created_at, updated_at
                )
                VALUES (?, 'care', 'dedupe_baitao_pending', 'pending', 'ntfy', 0, ?, ?)
                """,
                (CHAR_BAITAO, now_iso, now_iso),
            )

        # Capture initial input_epoch
        ep_rows = await db.fetchall("SELECT character_id, input_epoch FROM character_states")
        init_epoch = {str(r["character_id"]): int(r["input_epoch"]) for r in ep_rows}

        # Upload real PNG image and send text+image to phone:group
        att = validate_and_save_upload(settings, "cake.png", _make_minimal_png((240, 80, 80)))
        events = await _collect_events(
            orchestrator.send_turn(
                channel="phone",
                room_key="phone:group",
                visible_char_ids=[CHAR_BAITAO, CHAR_LINXI],
                content="GROUP_SECRET_CAKE_1209：买了个大草莓蛋糕！",
                attachments=[att],
            )
        )

        # SSE emits user_saved, defer_asleep for Linxi, character_done ONLY for Baitao, done
        event_types = [e.get("type") for e in events]
        assert "user_saved" in event_types
        assert "done" in event_types
        defer_evts = [e for e in events if e.get("type") == "defer_asleep"]
        assert len(defer_evts) == 1
        assert defer_evts[0]["character_id"] == CHAR_LINXI
        done_evts = [e for e in events if e.get("type") == "character_done"]
        assert [e["character_id"] for e in done_evts] == [CHAR_BAITAO]
        assert [c["character_id"] for c in llm.stream_calls] == [CHAR_BAITAO]

        # Symmetric visibility: BOTH user message AND Baitao's reply include BOTH characters!
        user_saved = next(e for e in events if e.get("type") == "user_saved")
        baitao_done = done_evts[0]
        user_row = await db.fetchone(
            "SELECT visible_char_ids_json, attachments_json FROM timeline_messages WHERE id = ?",
            (int(user_saved["message_id"]),),
        )
        reply_row = await db.fetchone(
            "SELECT visible_char_ids_json FROM timeline_messages WHERE id = ?",
            (int(baitao_done["message_id"]),),
        )
        assert user_row is not None and reply_row is not None
        assert set(json.loads(user_row["visible_char_ids_json"])) == {CHAR_BAITAO, CHAR_LINXI}
        assert len(json.loads(user_row["attachments_json"])) == 1
        assert set(json.loads(reply_row["visible_char_ids_json"])) == {CHAR_BAITAO, CHAR_LINXI}

        # Linxi got wakeup_pending:phone:group recorded at user_saved seq
        assert await _get_cursor_seq(db, CHAR_LINXI, f"{WAKEUP_PENDING_SCOPE_PREFIX}phone:group") == int(
            user_saved["seq"]
        )

        # Linxi's input_epoch NOT bumped (Baitao's WAS bumped by +1)
        ep_after_rows = await db.fetchall("SELECT character_id, input_epoch FROM character_states")
        after_epoch = {str(r["character_id"]): int(r["input_epoch"]) for r in ep_after_rows}
        assert after_epoch[CHAR_LINXI] == init_epoch[CHAR_LINXI]
        assert after_epoch[CHAR_BAITAO] == init_epoch[CHAR_BAITAO] + 1

        # Linxi's proactive runtime timestamps & pending proactive record NOT mutated (Baitao's WERE!)
        rt_after = await db.get_config(PROACTIVE_RUNTIME_STATE_KEY, {})
        assert rt_after["characters"][CHAR_LINXI]["last_user_message_at"] == old_ts
        assert rt_after["characters"][CHAR_LINXI]["unanswered_reset_at"] == old_ts
        assert rt_after["characters"][CHAR_BAITAO]["last_user_message_at"] != old_ts

        rec_rows = await db.fetchall(
            "SELECT character_id, status FROM proactive_records WHERE dedupe_key IN ('dedupe_linxi_pending', 'dedupe_baitao_pending')"
        )
        status_by_char = {str(r["character_id"]): str(r["status"]) for r in rec_rows}
        assert status_by_char[CHAR_LINXI] == "pending"
        assert status_by_char[CHAR_BAITAO] == "judged_drop"
    finally:
        await _close_env(env)


async def test_drowsy_dm_before_reading_group_zero_leak_in_composer_summarizer_and_diary(
    tmp_path: Path,
) -> None:
    """12-09 Incident Part B: Linxi enters `drowsy` and user DMs her BEFORE she reads `phone:group` ->
    PromptComposer (`history` + `vision`), MemorySummarizer, and BackstageService diary ALL strictly
    exclude unread `phone:group` messages & images (zero leak, positive DM inclusion verified)."""

    def _complete_handler(call: dict[str, Any], _n: int) -> Any:
        if call["purpose"] == "memory_summarizer":
            return {
                "summary": "早上在私聊里和林阳互相问好。",
                "self_experience": "刚醒来就收到林阳发来的私聊问候，心里暖呼呼的。",
                "key_facts": [],
                "entities_relations": [],
            }
        return "今天刚迷糊醒来就在私聊里看到林阳的早安问候，窗帘外光线很柔和，决定先喝口温水慢慢清醒。"

    env = await _init_env(
        tmp_path,
        complete_handler=_complete_handler,
        linxi_sleep="asleep",
        baitao_sleep="awake",
        default_reply="BAITAO_GROUP_REPLY_SECRET_1209：草莓蛋糕我帮留一块！",
    )
    try:
        db: Database = env["db"]
        settings: Settings = env["settings"]
        rest_gate: RestGate = env["rest_gate"]
        timeline: TimelineService = env["timeline"]
        composer: PromptComposer = env["composer"]
        orchestrator: TurnOrchestrator = env["orchestrator"]
        summarizer: MemorySummarizer = env["summarizer"]
        backstage: BackstageService = env["backstage"]
        llm: _StubLLM = env["llm"]

        # 1. While Linxi is asleep, user sends image+text to phone:group and Baitao replies
        grp_png = validate_and_save_upload(settings, "group_cake.png", _make_minimal_png((255, 64, 64)))
        grp_evts = await _collect_events(
            orchestrator.send_turn(
                channel="phone",
                room_key="phone:group",
                visible_char_ids=[CHAR_BAITAO, CHAR_LINXI],
                content="GROUP_SECRET_CAKE_1209：群里发的抹茶草莓蛋糕照片",
                attachments=[grp_png],
            )
        )
        grp_user_id = int(next(e["message_id"] for e in grp_evts if e.get("type") == "user_saved"))
        grp_reply_id = int(
            next(e["message_id"] for e in grp_evts if e.get("type") == "character_done")
        )

        # 2. Linxi enters drowsy, STILL has wakeup_pending:phone:group (has NOT read group yet!)
        await rest_gate.set_sleep_state(CHAR_LINXI, "drowsy")
        floor = await get_unread_sleep_group_floor_seq(db, CHAR_LINXI)
        assert floor == 0

        # User DMs Linxi directly before she looks at the group
        dm_room = f"phone:dm:{CHAR_LINXI}"
        dm_msg = await timeline.append_message(
            channel="phone",
            room_key=dm_room,
            sender_type="user",
            sender_id="user",
            visible_char_ids=[CHAR_LINXI],
            content="DM_ONLY_HELLO_1209：刚睡醒呀？昨晚睡得好不好",
        )

        # (a) PromptComposer.build (DB history path) -> DM included, unread group text & image 0% leaked!
        composed = await composer.build(
            character_id=CHAR_LINXI,
            channel="phone",
            room_key=dm_room,
        )
        hist_text, hist_images = _flatten_messages_text_and_images(composed.messages)
        assert "DM_ONLY_HELLO_1209" in hist_text
        assert "GROUP_SECRET_CAKE_1209" not in hist_text
        assert "BAITAO_GROUP_REPLY_SECRET_1209" not in hist_text
        assert "GROUP_SECRET_CAKE_1209" not in composed.system_prompt
        assert "BAITAO_GROUP_REPLY_SECRET_1209" not in composed.system_prompt
        assert hist_images == []
        assert composed.manifest["vision"]["attached_image_count"] == 0
        assert composed.manifest["vision"]["degraded_image_count"] == 0

        # (a-2) PromptComposer.build (caller-supplied history_messages path) -> equally 0% leak!
        all_visible_raw = await timeline.list_messages(character_id=CHAR_LINXI, limit=50)
        assert any(m["id"] == grp_user_id for m in all_visible_raw)  # sanity: exists in DB
        composed_supplied = await composer.build(
            character_id=CHAR_LINXI,
            channel="phone",
            room_key=dm_room,
            history_messages=all_visible_raw,
        )
        sup_text, sup_images = _flatten_messages_text_and_images(composed_supplied.messages)
        assert "DM_ONLY_HELLO_1209" in sup_text
        assert "GROUP_SECRET_CAKE_1209" not in sup_text
        assert "BAITAO_GROUP_REPLY_SECRET_1209" not in sup_text
        assert sup_images == []

        # (b) MemorySummarizer.summarize_character_batch -> DM included, unread group 0% leaked!
        llm.complete_calls.clear()
        sum_res = await summarizer.summarize_character_batch(CHAR_LINXI, force=True)
        assert sum_res["ok"] is True
        assert sum_res["processed_messages"] == 1
        sum_calls = [c for c in llm.complete_calls if c["purpose"] == "memory_summarizer"]
        assert len(sum_calls) == 1
        sum_prompt_text, _ = _flatten_messages_text_and_images(sum_calls[0]["messages"])
        assert "DM_ONLY_HELLO_1209" in sum_prompt_text
        assert "[手机私聊]" in sum_prompt_text
        assert "GROUP_SECRET_CAKE_1209" not in sum_prompt_text
        assert "BAITAO_GROUP_REPLY_SECRET_1209" not in sum_prompt_text

        # (c) BackstageService.generate_daily_diary -> DM included in evidence & source_msg_ids, unread group 0% leaked!
        llm.complete_calls.clear()
        now_sh = datetime.now(SH_TZ)
        today_str = now_sh.strftime("%Y-%m-%d")
        diary_res = await backstage.generate_daily_diary(CHAR_LINXI, local_date=today_str, now=now_sh)
        assert diary_res["created"] is True
        assert int(dm_msg["id"]) in diary_res["source_msg_ids"]
        assert grp_user_id not in diary_res["source_msg_ids"]
        assert grp_reply_id not in diary_res["source_msg_ids"]
        diary_calls = [c for c in llm.complete_calls if c["purpose"] == "backstage"]
        assert len(diary_calls) == 1
        diary_prompt_text, _ = _flatten_messages_text_and_images(diary_calls[0]["messages"])
        assert "DM_ONLY_HELLO_1209" in diary_prompt_text
        assert "GROUP_SECRET_CAKE_1209" not in diary_prompt_text
        assert "BAITAO_GROUP_REPLY_SECRET_1209" not in diary_prompt_text
    finally:
        await _close_env(env)


async def test_post_wakeup_dm_channel_labels_no_cross_room_merge_and_cross_channel_image_isolation(
    tmp_path: Path,
) -> None:
    """12-09 Incident Part C: After Linxi catches up in `phone:group` (pending cleared),
    PromptComposer in `phone:dm:char_linxi`:
    - labels `[手机群聊]` vs `[手机私聊]` explicitly;
    - NEVER merges consecutive `role='user'` messages across different `room_key`s (while still merging same-room bursts);
    - degrades cross-channel group images to text placeholder (0 `image_url`), while attaching same-channel DM images."""
    env = await _init_env(
        tmp_path,
        linxi_sleep="asleep",
        baitao_sleep="awake",
        default_reply="好的收到啦！",
    )
    try:
        settings: Settings = env["settings"]
        rest_gate: RestGate = env["rest_gate"]
        timeline: TimelineService = env["timeline"]
        composer: PromptComposer = env["composer"]
        orchestrator: TurnOrchestrator = env["orchestrator"]

        dm_room = f"phone:dm:{CHAR_LINXI}"
        red_png_bytes = _make_minimal_png((255, 10, 10))
        blue_png_bytes = _make_minimal_png((10, 10, 255))
        red_b64 = base64.b64encode(red_png_bytes).decode("ascii")
        blue_b64 = base64.b64encode(blue_png_bytes).decode("ascii")

        group_att = validate_and_save_upload(settings, "group_red.png", red_png_bytes)
        dm_att = validate_and_save_upload(settings, "dm_blue.png", blue_png_bytes)

        # 1. User sends group message with RED image while Linxi sleeps; Baitao replies
        await _collect_events(
            orchestrator.send_turn(
                channel="phone",
                room_key="phone:group",
                visible_char_ids=[CHAR_BAITAO, CHAR_LINXI],
                content="GROUP_RED_IMG_TURN：看看群里的红丝绒蛋糕",
                attachments=[group_att],
            )
        )

        # 2. Linxi wakes & catches up in phone:group (clears wakeup_pending:phone:group)
        await rest_gate.set_sleep_state(CHAR_LINXI, "awake")
        unread_by_room = await rest_gate.collect_wakeup_unread_by_room(CHAR_LINXI)
        assert "phone:group" in unread_by_room
        catchup_res = await orchestrator.run_wakeup_catchup_turn(
            character_id=CHAR_LINXI,
            room_key="phone:group",
            unread_messages=unread_by_room["phone:group"],
            sleep_state="awake",
        )
        assert catchup_res["status"] == "replied"
        assert await get_unread_sleep_group_floor_seq(env["db"], CHAR_LINXI) is None

        # 3. Append a trailing group user message followed IMMEDIATELY by two consecutive DM user messages
        #    (first DM carries BLUE image) to exercise cross-room non-merge AND same-room merge!
        await timeline.append_message(
            channel="phone",
            room_key="phone:group",
            sender_type="user",
            sender_id="user",
            visible_char_ids=[CHAR_BAITAO, CHAR_LINXI],
            content="GROUP_TRAILING_USER_MSG",
        )
        await timeline.append_message(
            channel="phone",
            room_key=dm_room,
            sender_type="user",
            sender_id="user",
            visible_char_ids=[CHAR_LINXI],
            content="DM_BLUE_IMG_TURN_1：私聊给你看蓝色画板",
            attachments=[dm_att],
        )
        await timeline.append_message(
            channel="phone",
            room_key=dm_room,
            sender_type="user",
            sender_id="user",
            visible_char_ids=[CHAR_LINXI],
            content="DM_FOLLOWUP_SAME_ROOM_2：顺便问下你喜欢这个配色吗",
        )

        # 4. Compose in phone:dm:char_linxi
        composed_dm = await composer.build(
            character_id=CHAR_LINXI,
            channel="phone",
            room_key=dm_room,
        )

        # Zero internal _room_key / room_key metadata leaked onto wire messages
        for msg in composed_dm.messages:
            assert set(msg.keys()) == {"role", "content"}

        # Verify explicit channel labels [手机群聊] vs [手机私聊]
        full_dm_text, dm_image_urls = _flatten_messages_text_and_images(composed_dm.messages)
        assert "手机群聊]" in full_dm_text
        assert "手机群聊 · 白桃]" in full_dm_text
        assert "手机私聊]" in full_dm_text

        # Verify cross-room consecutive user messages did NOT merge, while same-room DM burst DID merge!
        user_msgs = [m for m in composed_dm.messages if m["role"] == "user"]
        idx_group_trailing = next(
            i for i, m in enumerate(composed_dm.messages) if "GROUP_TRAILING_USER_MSG" in str(m["content"])
        )
        idx_dm_burst = next(
            i for i, m in enumerate(composed_dm.messages) if "DM_BLUE_IMG_TURN_1" in str(m["content"])
        )
        assert idx_dm_burst == idx_group_trailing + 1
        assert composed_dm.messages[idx_group_trailing]["role"] == "user"
        assert composed_dm.messages[idx_dm_burst]["role"] == "user"
        # Group trailing msg MUST NOT contain DM text, and DM burst MUST contain both DM lines!
        assert "DM_BLUE_IMG_TURN_1" not in str(composed_dm.messages[idx_group_trailing]["content"])
        assert "GROUP_TRAILING_USER_MSG" not in str(composed_dm.messages[idx_dm_burst]["content"])
        assert "DM_FOLLOWUP_SAME_ROOM_2" in str(composed_dm.messages[idx_dm_burst]["content"])
        assert len(user_msgs) == 3  # [initial group turn, trailing group user, merged DM burst]

        # Verify vision isolation: group RED image degraded to text placeholder; DM BLUE image sent as image_url!
        assert "[你在手机群聊发了一张图片]" in full_dm_text
        assert len(dm_image_urls) == 1
        assert blue_b64 in dm_image_urls[0]
        assert red_b64 not in dm_image_urls[0]
        assert composed_dm.manifest["vision"]["attached_image_count"] == 1
        assert composed_dm.manifest["vision"]["degraded_image_count"] == 1
        assert any(
            d.get("reason") == "cross_channel_image_isolated"
            for d in composed_dm.manifest["dropped_items"]
        )

        # 5. Wire-layer alternation compatibility (P1-1): feeding cross-room adjacent `role='user'`
        #    messages (text + multimodal) into all 3 LLM wire normalizers produces strictly alternating roles
        #    joined by `\n---\n` while preserving both channel labels and the DM image!
        oa_chat = _normalize_openai_chat_messages("SYS", composed_dm.messages)
        oa_chat_roles = [m["role"] for m in oa_chat if m["role"] != "system"]
        assert oa_chat_roles == ["user", "assistant", "user"]
        assert isinstance(oa_chat[-1]["content"], list)
        assert any(p.get("type") == "text" and "---" in p.get("text", "") for p in oa_chat[-1]["content"])
        assert any(
            p.get("type") == "image_url" and blue_b64 in (p.get("image_url") or {}).get("url", "")
            for p in oa_chat[-1]["content"]
        )

        oa_resp = _normalize_openai_responses_input(composed_dm.messages)
        assert [m["role"] for m in oa_resp] == ["user", "assistant", "user"]
        assert any(p.get("type") == "input_text" and "---" in p.get("text", "") for p in oa_resp[-1]["content"])
        assert any(
            p.get("type") == "input_image" and blue_b64 in str(p.get("image_url") or "")
            for p in oa_resp[-1]["content"]
        )

        gem = _normalize_gemini_contents(composed_dm.messages)
        assert [m["role"] for m in gem] == ["user", "model", "user"]
        assert any("---" in p.get("text", "") for p in gem[-1]["parts"])
        assert any(
            (p.get("inline_data") or {}).get("data") == blue_b64
            for p in gem[-1]["parts"]
        )

        # 6. Reverse check: composing in phone:group attaches RED group image and degrades BLUE DM image!
        composed_grp = await composer.build(
            character_id=CHAR_LINXI,
            channel="phone",
            room_key="phone:group",
        )
        full_grp_text, grp_image_urls = _flatten_messages_text_and_images(composed_grp.messages)
        assert "[你在手机私聊发了一张图片]" in full_grp_text
        assert len(grp_image_urls) == 1
        assert red_b64 in grp_image_urls[0]
        assert blue_b64 not in grp_image_urls[0]
    finally:
        await _close_env(env)


async def test_phone_perspective_preserved_and_static_prefix_kv_cache_stable(tmp_path: Path) -> None:
    """`不关透视` guard: phone `live_state` keeps `{user_name}位于「...」` AND `static_prefix` is byte-stable."""
    env = await _init_env(
        tmp_path,
        linxi_sleep="drowsy",
        linxi_room="home_char_a_bedroom",
        user_room_id="home_kitchen",
    )
    try:
        db: Database = env["db"]
        composer: PromptComposer = env["composer"]
        rest_gate: RestGate = env["rest_gate"]
        timeline: TimelineService = env["timeline"]

        # Seed a pending phone:group message to test stability across pending vs cleared states
        gmsg = await timeline.append_message(
            channel="phone",
            room_key="phone:group",
            sender_type="user",
            sender_id="user",
            visible_char_ids=[CHAR_BAITAO, CHAR_LINXI],
            content="厨房刚泡好红茶",
        )
        await rest_gate.record_deferred_phone_message(CHAR_LINXI, "phone:group", int(gmsg["seq"]))

        c_dm_pending = await composer.build(
            character_id=CHAR_LINXI,
            channel="phone",
            room_key=f"phone:dm:{CHAR_LINXI}",
        )
        c_group = await composer.build(
            character_id=CHAR_LINXI,
            channel="phone",
            room_key="phone:group",
        )
        await rest_gate.clear_wakeup_pending(CHAR_LINXI, "phone:group", up_to_seq=int(gmsg["seq"]))
        c_dm_cleared = await composer.build(
            character_id=CHAR_LINXI,
            channel="phone",
            room_key=f"phone:dm:{CHAR_LINXI}",
        )
        c_in_person = await composer.build(
            character_id=CHAR_LINXI,
            channel="in_person",
            room_id="home_char_a_bedroom",
            room_key="room:home_char_a_bedroom",
        )

        # `不关透视` guard: every phone prompt's <live_state> explicitly tells character where user is!
        for prompt_obj in (c_dm_pending, c_group, c_dm_cleared):
            assert "林阳位于「主角的家 · 厨房」" in prompt_obj.system_prompt

        # KV-Cache stability: static_prefix before dynamic_tail is 100% byte-for-byte identical!
        prefixes = [
            split_system_like_aether_8320(p.system_prompt)[0]
            for p in (c_dm_pending, c_group, c_dm_cleared, c_in_person)
        ]
        assert prefixes[0] != ""
        assert all(p == prefixes[0] for p in prefixes[1:])
        assert db is not None
    finally:
        await _close_env(env)


async def test_in_person_same_room_sleep_isolation_wakeup_negation_and_forged_room_rejection(
    tmp_path: Path,
) -> None:
    """In-person same-room sleep isolation:
    - Mixed room (1 awake + 1 asleep): asleep excluded from visible_char_ids & replies, awake prompt shows `（正在熟睡）`;
    - Solo-asleep room without wake words: visible_char_ids=[] + defer_asleep + 0 LLM calls;
    - Negated wake phrases (`别叫醒` / `不要摇醒` / `还没起床`) NEVER wake sleeping character;
    - Explicit name + wake word in mixed room wakes sleeping character;
    - Forged other-room character ID stripped or rejected with ERR_NO_TARGET_CHARACTER (400)."""
    env = await _init_env(
        tmp_path,
        linxi_sleep="asleep",
        baitao_sleep="awake",
        linxi_room="home_living",
        baitao_room="home_living",
        user_room_id="home_living",
        seed_extra_char=True,  # CHAR_EXTRA is in home_kitchen
        default_reply="轻声回复你呀。",
    )
    try:
        db: Database = env["db"]
        rest_gate: RestGate = env["rest_gate"]
        orchestrator: TurnOrchestrator = env["orchestrator"]
        llm: _StubLLM = env["llm"]

        # 0ms detector sanity on negated vs positive wake phrases
        assert is_in_person_wake_message("别叫醒林汐，让她再睡会儿") is False
        assert is_in_person_wake_message("不要摇醒她") is False
        assert is_in_person_wake_message("她还没起床呢") is False
        assert is_in_person_wake_message("林汐醒醒，快起床啦") is True

        # ---- 1. Mixed room (home_living: Baitao awake + Linxi asleep), ordinary chat ----
        linxi_ep_before = int(
            (await db.fetchone("SELECT input_epoch FROM character_states WHERE character_id = ?", (CHAR_LINXI,)))[
                "input_epoch"
            ]
        )
        ev_mixed = await _collect_events(
            orchestrator.send_turn(
                channel="in_person",
                room_key="room:home_living",
                room_id="home_living",
                visible_char_ids=[CHAR_BAITAO, CHAR_LINXI],
                content="白桃，我们小声聊聊午饭吃什么",
            )
        )
        u_mixed = next(e for e in ev_mixed if e.get("type") == "user_saved")
        done_mixed = [e for e in ev_mixed if e.get("type") == "character_done"]
        assert u_mixed["message"]["visible_char_ids"] == [CHAR_BAITAO]
        assert [e["character_id"] for e in done_mixed] == [CHAR_BAITAO]
        assert done_mixed[0]["message"]["visible_char_ids"] == [CHAR_BAITAO]

        # Baitao's prompt <live_state> labels Linxi with `（正在熟睡）`
        assert len(llm.stream_calls) == 1
        assert llm.stream_calls[0]["character_id"] == CHAR_BAITAO
        assert "林汐（正在熟睡）" in llm.stream_calls[0]["system_prompt"]
        assert "熟睡中的同伴听不见你们说话" in llm.stream_calls[0]["system_prompt"]

        # Linxi stayed asleep & her input_epoch was NOT bumped
        st_linxi = await db.fetchone(
            "SELECT sleep_state, input_epoch FROM character_states WHERE character_id = ?",
            (CHAR_LINXI,),
        )
        assert st_linxi is not None
        assert st_linxi["sleep_state"] == "asleep"
        assert int(st_linxi["input_epoch"]) == linxi_ep_before

        # ---- 2. Mixed room: negated wake phrase ("别叫醒林汐") & unaddressed wake ("快起床") DO NOT wake ----
        for non_wake_text in ("别叫醒林汐，让她多睡会儿", "快起床啦，太阳晒屁股了"):
            ev_nw = await _collect_events(
                orchestrator.send_turn(
                    channel="in_person",
                    room_key="room:home_living",
                    room_id="home_living",
                    visible_char_ids=[CHAR_BAITAO, CHAR_LINXI],
                    content=non_wake_text,
                )
            )
            u_nw = next(e for e in ev_nw if e.get("type") == "user_saved")
            assert u_nw["message"]["visible_char_ids"] == [CHAR_BAITAO]
            st_check = await db.fetchone(
                "SELECT sleep_state FROM character_states WHERE character_id = ?", (CHAR_LINXI,)
            )
            assert st_check["sleep_state"] == "asleep"

        # ---- 3. Mixed room: explicit name + wake word ("林汐醒醒，快起床") DOES wake Linxi ----
        ev_wake = await _collect_events(
            orchestrator.send_turn(
                channel="in_person",
                room_key="room:home_living",
                room_id="home_living",
                visible_char_ids=[CHAR_BAITAO, CHAR_LINXI],
                content="林汐醒醒，快起床啦，午饭做好了",
            )
        )
        u_wake = next(e for e in ev_wake if e.get("type") == "user_saved")
        done_wake = [e for e in ev_wake if e.get("type") == "character_done"]
        assert set(u_wake["message"]["visible_char_ids"]) == {CHAR_BAITAO, CHAR_LINXI}
        assert {e["character_id"] for e in done_wake} == {CHAR_BAITAO, CHAR_LINXI}
        st_woken = await db.fetchone(
            "SELECT sleep_state FROM character_states WHERE character_id = ?", (CHAR_LINXI,)
        )
        assert st_woken["sleep_state"] == "awake"

        # ---- 4. Solo-asleep room (move Linxi alone to home_char_a_bedroom & sleep) ----
        await db.execute_write(
            "UPDATE character_states SET room_id = 'home_char_a_bedroom', sleep_state = 'asleep' WHERE character_id = ?",
            (CHAR_LINXI,),
        )
        await db.set_config("user_room_id", "home_char_a_bedroom")

        calls_before_solo = len(llm.stream_calls)
        for quiet_msg in ("轻轻帮你拉好被角", "别叫醒林汐，让她继续睡"):
            ev_solo = await _collect_events(
                orchestrator.send_turn(
                    channel="in_person",
                    room_key="room:home_char_a_bedroom",
                    room_id="home_char_a_bedroom",
                    visible_char_ids=[CHAR_LINXI],
                    content=quiet_msg,
                )
            )
            u_solo = next(e for e in ev_solo if e.get("type") == "user_saved")
            assert u_solo["message"]["visible_char_ids"] == []
            defer_solo = [e for e in ev_solo if e.get("type") == "defer_asleep"]
            assert len(defer_solo) == 1
            assert defer_solo[0]["character_id"] == CHAR_LINXI
            assert "正在熟睡" in defer_solo[0]["notice"]
        assert len(llm.stream_calls) == calls_before_solo
        st_still_asleep = await db.fetchone(
            "SELECT sleep_state FROM character_states WHERE character_id = ?", (CHAR_LINXI,)
        )
        assert st_still_asleep["sleep_state"] == "asleep"

        # Explicit wake in solo-asleep room wakes her
        ev_solo_wake = await _collect_events(
            orchestrator.send_turn(
                channel="in_person",
                room_key="room:home_char_a_bedroom",
                room_id="home_char_a_bedroom",
                visible_char_ids=[CHAR_LINXI],
                content="林汐醒醒，该起床啦",
            )
        )
        u_sw = next(e for e in ev_solo_wake if e.get("type") == "user_saved")
        assert u_sw["message"]["visible_char_ids"] == [CHAR_LINXI]
        assert len(llm.stream_calls) == calls_before_solo + 1
        assert (
            await db.fetchone("SELECT sleep_state FROM character_states WHERE character_id = ?", (CHAR_LINXI,))
        )["sleep_state"] == "awake"

        # ---- 5. Forged other-room character ID rejected ----
        # CHAR_EXTRA is in home_kitchen; user is chatting in room:home_living (where only CHAR_BAITAO is present)
        await db.set_config("user_room_id", "home_living")
        ev_mixed_forged = await _collect_events(
            orchestrator.send_turn(
                channel="in_person",
                room_key="room:home_living",
                room_id="home_living",
                visible_char_ids=[CHAR_BAITAO, CHAR_EXTRA],
                content="客厅聊天，伪造厨房角色ID应该被剥离",
            )
        )
        u_mf = next(e for e in ev_mixed_forged if e.get("type") == "user_saved")
        assert u_mf["message"]["visible_char_ids"] == [CHAR_BAITAO]

        # Passing ONLY a forged other-room character ID must raise AppError(ERR_NO_TARGET_CHARACTER, 400)
        with pytest.raises(AppError) as exc_info:
            await orchestrator.start_send_turn(
                channel="in_person",
                room_key="room:home_living",
                room_id="home_living",
                visible_char_ids=[CHAR_EXTRA],
                content="试图向不在客厅的苏清禾当面说话",
            )
        assert exc_info.value.code == "ERR_NO_TARGET_CHARACTER"
        assert exc_info.value.status_code == 400
        assert rest_gate is not None
    finally:
        await _close_env(env)


async def test_four_visibility_filter_regressions(tmp_path: Path) -> None:
    """Regression suite for all 4 previously-missing visibility filter queries:
    1. TurnOrchestrator._collect_pending_user_turn_text
    2. TurnOrchestrator._resolve_trigger_user_context
    3. TurnOrchestrator._load_recent_room_messages_for_image_intent (strict intersection + reply_to)
    4. wardrobe_ai._load_chat_images_with_lookback (shared room character swap -> zero image leak)"""
    env = await _init_env(
        tmp_path,
        linxi_sleep="awake",
        baitao_sleep="awake",
        linxi_room="home_living",
        baitao_room="home_living",
        user_room_id="home_living",
    )
    try:
        db: Database = env["db"]
        settings: Settings = env["settings"]
        timeline: TimelineService = env["timeline"]
        orchestrator: TurnOrchestrator = env["orchestrator"]

        room_key = "room:home_living"

        # ---- Regression 1: _collect_pending_user_turn_text respects visibility boundary ----
        m_only_linxi = await timeline.append_message(
            channel="in_person",
            room_key=room_key,
            room_id="home_living",
            sender_type="user",
            sender_id="user",
            visible_char_ids=[CHAR_LINXI],
            content="SECRET_FOR_LINXI_ONLY",
        )
        m_shared = await timeline.append_message(
            channel="in_person",
            room_key=room_key,
            room_id="home_living",
            sender_type="user",
            sender_id="user",
            visible_char_ids=[CHAR_LINXI, CHAR_BAITAO],
            content="SHARED_LIVING_HELLO",
        )

        # For Baitao: stops at visibility boundary, NEVER merges SECRET_FOR_LINXI_ONLY!
        pending_baitao = await orchestrator._collect_pending_user_turn_text(
            room_key,
            fallback="FALLBACK",
            visible_char_ids=[CHAR_BAITAO],
        )
        assert pending_baitao == "SHARED_LIVING_HELLO"
        assert "SECRET_FOR_LINXI_ONLY" not in pending_baitao

        # For intersection [CHAR_LINXI, CHAR_BAITAO]: also stops at boundary!
        pending_both = await orchestrator._collect_pending_user_turn_text(
            room_key,
            fallback="FALLBACK",
            visible_char_ids=[CHAR_LINXI, CHAR_BAITAO],
        )
        assert pending_both == "SHARED_LIVING_HELLO"

        # Positive control for Linxi: sees and merges both contiguous messages
        pending_linxi = await orchestrator._collect_pending_user_turn_text(
            room_key,
            fallback="FALLBACK",
            visible_char_ids=[CHAR_LINXI],
        )
        assert pending_linxi == "SECRET_FOR_LINXI_ONLY\nSHARED_LIVING_HELLO"

        # ---- Regression 2: _resolve_trigger_user_context (explicit & None fallback) ----
        # (2a) Explicit trigger_message_id invisible to Baitao -> strictly blocked!
        txt_blk, mid_blk, atts_blk = await orchestrator._resolve_trigger_user_context(
            char_id=CHAR_BAITAO,
            room_key=room_key,
            trigger_message_id=int(m_only_linxi["id"]),
            merged_from_superseded=False,
        )
        assert (txt_blk, mid_blk, atts_blk) == ("", None, [])

        # (2a-2) Empty visible_char_ids=[] (e.g. solo-asleep deferred message) MUST fail-closed (P2-3)!
        m_empty_vis = await timeline.append_message(
            channel="in_person",
            room_key=room_key,
            room_id="home_living",
            sender_type="user",
            sender_id="user",
            visible_char_ids=[],
            content="EMPTY_VIS_SILENT_MSG",
        )
        txt_emp, mid_emp, atts_emp = await orchestrator._resolve_trigger_user_context(
            char_id=CHAR_BAITAO,
            room_key=room_key,
            trigger_message_id=int(m_empty_vis["id"]),
            merged_from_superseded=False,
        )
        assert (txt_emp, mid_emp, atts_emp) == ("", None, [])

        # (2b) Fallback trigger_message_id=None when LATEST user msg is invisible to Baitao:
        m_latest_only_linxi = await timeline.append_message(
            channel="in_person",
            room_key=room_key,
            room_id="home_living",
            sender_type="user",
            sender_id="user",
            visible_char_ids=[CHAR_LINXI],
            content="LATEST_WHISPER_ONLY_LINXI",
        )
        txt_fb, mid_fb, _atts_fb = await orchestrator._resolve_trigger_user_context(
            char_id=CHAR_BAITAO,
            room_key=room_key,
            trigger_message_id=None,
            merged_from_superseded=False,
        )
        assert mid_fb == int(m_shared["id"])
        assert txt_fb == "SHARED_LIVING_HELLO"
        assert "LATEST_WHISPER_ONLY_LINXI" not in txt_fb

        # Positive control for Linxi with trigger_message_id=None returns the latest Linxi-visible msg
        txt_fb_l, mid_fb_l, _ = await orchestrator._resolve_trigger_user_context(
            char_id=CHAR_LINXI,
            room_key=room_key,
            trigger_message_id=None,
            merged_from_superseded=False,
        )
        assert mid_fb_l == int(m_latest_only_linxi["id"])
        assert txt_fb_l == "LATEST_WHISPER_ONLY_LINXI"

        # ---- Regression 3: _load_recent_room_messages_for_image_intent (strict intersection) ----
        m_only_baitao = await timeline.append_message(
            channel="in_person",
            room_key=room_key,
            room_id="home_living",
            sender_type="user",
            sender_id="user",
            visible_char_ids=[CHAR_BAITAO],
            content="ONLY_BAITAO_MSG",
        )
        m_shared_2 = await timeline.append_message(
            channel="in_person",
            room_key=room_key,
            room_id="home_living",
            sender_type="user",
            sender_id="user",
            visible_char_ids=[CHAR_LINXI, CHAR_BAITAO],
            content="SHARED_LIVING_MSG_2",
        )

        # Strict intersection for [CHAR_LINXI, CHAR_BAITAO] -> ONLY exact shared IDs!
        recent_both = await orchestrator._load_recent_room_messages_for_image_intent(
            room_key=room_key,
            visible_char_ids=[CHAR_LINXI, CHAR_BAITAO],
            limit=4,
        )
        assert [m["id"] for m in recent_both] == [int(m_shared["id"]), int(m_shared_2["id"])]

        # Quoted reply_to pointing to a Linxi-only message is blocked for [CHAR_LINXI, CHAR_BAITAO]
        private_quote = {
            "id": int(m_only_linxi["id"]),
            "seq": int(m_only_linxi["seq"]),
            "sender_type": "user",
            "sender_id": "user",
            "sender_name": "林阳",
            "excerpt": "SECRET_FOR_LINXI_ONLY",
            "recalled": False,
        }
        recent_both_q = await orchestrator._load_recent_room_messages_for_image_intent(
            room_key=room_key,
            visible_char_ids=[CHAR_LINXI, CHAR_BAITAO],
            reply_to=private_quote,
            limit=4,
        )
        assert int(m_only_linxi["id"]) not in [m["id"] for m in recent_both_q]
        assert int(m_only_baitao["id"]) not in [m["id"] for m in recent_both_q]

        # Missing/non-existent reply_to.id MUST fail-closed (P2-4)
        missing_quote = {
            "id": 999999,
            "seq": 999999,
            "sender_type": "user",
            "sender_id": "user",
            "sender_name": "林阳",
            "excerpt": "FORGED_MISSING_QUOTE",
            "recalled": False,
        }
        recent_missing_q = await orchestrator._load_recent_room_messages_for_image_intent(
            room_key=room_key,
            visible_char_ids=[CHAR_LINXI, CHAR_BAITAO],
            reply_to=missing_quote,
            limit=4,
        )
        assert 999999 not in [m["id"] for m in recent_missing_q]

        # Positive control: single-char [CHAR_LINXI] CAN see her own quoted message
        recent_linxi_q = await orchestrator._load_recent_room_messages_for_image_intent(
            room_key=room_key,
            visible_char_ids=[CHAR_LINXI],
            exclude_message_id=int(m_shared_2["id"]),
            reply_to=private_quote,
            limit=2,
        )
        assert int(m_only_linxi["id"]) in [m["id"] for m in recent_linxi_q]

        # ---- Regression 4: wardrobe_ai._load_chat_images_with_lookback (shared room swap-char isolation) ----
        dress_att = validate_and_save_upload(settings, "linxi_dress.png", _make_minimal_png((180, 40, 220)))
        img_msg_linxi_only = await timeline.append_message(
            channel="in_person",
            room_key=room_key,
            room_id="home_living",
            sender_type="user",
            sender_id="user",
            visible_char_ids=[CHAR_LINXI],
            content="林汐你看这件紫裙子",
            attachments=[dress_att],
        )
        # Linxi leaves living room; Baitao enters living room; user asks a lookback-triggering question
        trig_baitao = await timeline.append_message(
            channel="in_person",
            room_key=room_key,
            room_id="home_living",
            sender_type="user",
            sender_id="user",
            visible_char_ids=[CHAR_BAITAO],
            content="刚才那张照片里的裙子你试穿看看",
        )

        # For Baitao: MUST NOT cross-leak Linxi's private photo in the same public room!
        imgs_baitao, used_baitao, lb_id_baitao = await _load_chat_images_with_lookback(
            db,
            settings,
            room_key=room_key,
            trigger_message_id=int(trig_baitao["id"]),
            user_text=str(trig_baitao["content"]),
            user_attachments=[],
            character_id=CHAR_BAITAO,
            visible_char_ids=[CHAR_BAITAO],
        )
        assert imgs_baitao == []
        assert used_baitao is False
        assert lb_id_baitao is None

        # Positive control for Linxi: DOES find her own visible photo within 3-min lookback window
        imgs_linxi, used_linxi, lb_id_linxi = await _load_chat_images_with_lookback(
            db,
            settings,
            room_key=room_key,
            trigger_message_id=int(trig_baitao["id"]),
            user_text=str(trig_baitao["content"]),
            user_attachments=[],
            character_id=CHAR_LINXI,
            visible_char_ids=[CHAR_LINXI],
        )
        assert used_linxi is True
        assert lb_id_linxi == int(img_msg_linxi_only["id"])
        assert len(imgs_linxi) == 1
        assert imgs_linxi[0]["upload_id"] == dress_att["id"]
    finally:
        await _close_env(env)


# ===========================================================================
# PART 3: FastAPI TestClient E2E Integration Tests (0 skipped on full .venv)
# ===========================================================================


def _run_portal(client: Any, coro_factory: Callable[[], Any]) -> Any:
    portal = getattr(client, "portal", None)
    assert portal is not None
    return portal.call(coro_factory)


def _login_testclient(client: Any) -> dict[str, str]:
    resp = client.post(
        "/api/auth/login",
        json={"password": TEST_PASSWORD, "device_name": "wakeup-iso-pytest", "issue_token": True},
    )
    assert resp.status_code == 200
    token = resp.json()["token"]
    assert isinstance(token, str) and token
    return {"Authorization": f"Bearer {token}"}


def _wire_stub_llm_into_container(container: Any, stub_llm: _StubLLM) -> None:
    container.llm_client = stub_llm
    for attr in (
        "turn_orchestrator",
        "schedule_service",
        "memory_retriever",
        "memory_summarizer",
        "air_coordinator",
        "background_life",
        "backstage_service",
        "wardrobe_service",
        "proactive_engine",
    ):
        svc = getattr(container, attr, None)
        if svc is not None and hasattr(svc, "llm_client"):
            svc.llm_client = stub_llm
        judge = getattr(svc, "persona_judge", None) if svc is not None else None
        if judge is not None and hasattr(judge, "llm_client"):
            judge.llm_client = stub_llm


@_SKIP_WITHOUT_FASTAPI
def test_e2e_http_phone_group_semi_asleep_symmetric_visibility_and_upload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FastAPI TestClient E2E: `/api/chat/uploads` + `/api/chat/send` SSE for semi-asleep `phone:group`."""
    monkeypatch.setenv("RP_TOWN_DISABLE_SCHEDULER", "1")
    settings = Settings(data_dir=tmp_path / "e2e_group", admin_password=TEST_PASSWORD)
    app = create_app(settings)
    stub_llm = _StubLLM(default_reply="HTTP_BAITAO_REPLY：蛋糕照片真好看！")

    with TestClient(app) as client:
        container = app.state.container
        _wire_stub_llm_into_container(container, stub_llm)
        headers = _login_testclient(client)

        async def _seed() -> None:
            now_iso = utc_now_iso()
            await container.db.set_config("sleep_gate_enabled", True)
            await container.db.set_config("phone_debounce_enabled", False)
            await container.db.set_config("user_room_id", "home_my_bedroom")
            async with container.db.write_transaction() as conn:
                for cid, name, room_id, slp, sort_ord in (
                    (CHAR_LINXI, "林汐", "home_char_a_bedroom", "asleep", 0),
                    (CHAR_BAITAO, "白桃", "home_living", "awake", 1),
                ):
                    await conn.execute(
                        """
                        INSERT INTO characters (id, name, short_bio, persona_text, sort_order, enabled, created_at, updated_at)
                        VALUES (?, ?, '室友', ?, ?, 1, ?, ?)
                        """,
                        (cid, name, f"你是{name}。", sort_ord, now_iso, now_iso),
                    )
                    await conn.execute(
                        """
                        INSERT INTO character_states (
                          character_id, room_id, activity_text, activity_basis,
                          sleep_state, input_epoch, mood_updated_at, updated_at
                        )
                        VALUES (?, ?, '休息', 'planned', ?, 1, ?, ?)
                        """,
                        (cid, room_id, slp, now_iso, now_iso),
                    )

        _run_portal(client, _seed)

        # 1. Upload PNG via real HTTP endpoint
        up_resp = client.post(
            "/api/chat/uploads",
            headers=headers,
            files={"file": ("cake.png", _make_minimal_png((200, 50, 90)), "image/png")},
        )
        assert up_resp.status_code == 200
        upload_id = up_resp.json()["id"]

        # 2. Send phone:group message via real HTTP SSE endpoint
        send_resp = client.post(
            "/api/chat/send",
            headers=headers,
            json={
                "channel": "phone",
                "room_key": "phone:group",
                "content": "群里发张蛋糕图",
                "attachment_ids": [upload_id],
                "visible_char_ids": [CHAR_BAITAO, CHAR_LINXI],
            },
        )
        assert send_resp.status_code == 200
        sse_events = _parse_sse_events(send_resp.text)

        defer_evts = [e for e in sse_events if e.get("type") == "defer_asleep"]
        done_evts = [e for e in sse_events if e.get("type") == "character_done"]
        user_saved = next(e for e in sse_events if e.get("type") == "user_saved")

        assert [e["character_id"] for e in defer_evts] == [CHAR_LINXI]
        assert [e["character_id"] for e in done_evts] == [CHAR_BAITAO]
        assert set(user_saved["message"]["visible_char_ids"]) == {CHAR_BAITAO, CHAR_LINXI}
        assert set(done_evts[0]["message"]["visible_char_ids"]) == {CHAR_BAITAO, CHAR_LINXI}

        async def _verify_db() -> tuple[int | None]:
            await container.turn_orchestrator.flush_post_turn_tasks(timeout=3.0)
            p_seq = await _get_cursor_seq(
                container.db, CHAR_LINXI, f"{WAKEUP_PENDING_SCOPE_PREFIX}phone:group"
            )
            return (p_seq,)

        (pending_seq,) = _run_portal(client, _verify_db)
        assert pending_seq == int(user_saved["seq"])


@_SKIP_WITHOUT_FASTAPI
def test_e2e_http_in_person_forged_char_rejected_and_solo_asleep_deferred(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FastAPI TestClient E2E: `/api/chat/send` rejects forged other-room ID (400) and defers solo-asleep room."""
    monkeypatch.setenv("RP_TOWN_DISABLE_SCHEDULER", "1")
    settings = Settings(data_dir=tmp_path / "e2e_in_person", admin_password=TEST_PASSWORD)
    app = create_app(settings)
    stub_llm = _StubLLM(default_reply="不应该被调用")

    with TestClient(app) as client:
        container = app.state.container
        _wire_stub_llm_into_container(container, stub_llm)
        headers = _login_testclient(client)

        async def _seed() -> None:
            now_iso = utc_now_iso()
            await container.db.set_config("sleep_gate_enabled", True)
            await container.db.set_config("user_room_id", "home_char_a_bedroom")
            async with container.db.write_transaction() as conn:
                for cid, name, room_id, slp, sort_ord in (
                    (CHAR_LINXI, "林汐", "home_char_a_bedroom", "asleep", 0),
                    (CHAR_EXTRA, "苏清禾", "home_kitchen", "awake", 1),
                ):
                    await conn.execute(
                        """
                        INSERT INTO characters (id, name, short_bio, persona_text, sort_order, enabled, created_at, updated_at)
                        VALUES (?, ?, '室友', ?, ?, 1, ?, ?)
                        """,
                        (cid, name, f"你是{name}。", sort_ord, now_iso, now_iso),
                    )
                    await conn.execute(
                        """
                        INSERT INTO character_states (
                          character_id, room_id, activity_text, activity_basis,
                          sleep_state, input_epoch, mood_updated_at, updated_at
                        )
                        VALUES (?, ?, '休息', 'planned', ?, 1, ?, ?)
                        """,
                        (cid, room_id, slp, now_iso, now_iso),
                    )

        _run_portal(client, _seed)

        # 1. Forged other-room character ID (CHAR_EXTRA is in home_kitchen, not home_char_a_bedroom) -> 400
        forged_resp = client.post(
            "/api/chat/send",
            headers=headers,
            json={
                "channel": "in_person",
                "room_key": "room:home_char_a_bedroom",
                "room_id": "home_char_a_bedroom",
                "content": "伪造异房角色",
                "visible_char_ids": [CHAR_EXTRA],
            },
        )
        assert forged_resp.status_code == 400
        assert forged_resp.json().get("error", {}).get("code") == "ERR_NO_TARGET_CHARACTER"

        # 2. Solo-asleep bedroom without wake keyword -> 200 SSE defer_asleep + visible_char_ids=[]
        solo_resp = client.post(
            "/api/chat/send",
            headers=headers,
            json={
                "channel": "in_person",
                "room_key": "room:home_char_a_bedroom",
                "room_id": "home_char_a_bedroom",
                "content": "别叫醒林汐，轻轻盖好被子",
                "visible_char_ids": [CHAR_LINXI],
            },
        )
        assert solo_resp.status_code == 200
        sse_events = _parse_sse_events(solo_resp.text)
        user_saved = next(e for e in sse_events if e.get("type") == "user_saved")
        defer_evts = [e for e in sse_events if e.get("type") == "defer_asleep"]
        assert user_saved["message"]["visible_char_ids"] == []
        assert len(defer_evts) == 1
        assert defer_evts[0]["character_id"] == CHAR_LINXI
        assert len(stub_llm.stream_calls) == 0

        _run_portal(client, lambda: container.turn_orchestrator.flush_post_turn_tasks(timeout=3.0))
