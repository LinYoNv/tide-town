"""Regression suite for Scheme A 4-layer sleep & in-person wake fix:

1. Tightened `infer_sleep_state()` (stops night false-asleep on "休息" / "暖被窝" / cozy companion cues
   while keeping genuine sleep slots and pre-sleep "准备睡觉" accurate);
2. Single-source-of-truth `sleep_state` & `is_sleep` emitted by `serialize_slot_row()` and `/api/schedules`;
3. Humanized in-person wake keyword/touch detection with strict "do not wake" negation protection,
   `defer_asleep` SSE event carrying `message_id`, and `POST /api/chat/wake-in-person` one-click wake & reply;
4. 20-minute same-room hot-chat anti-instant-sleep guard + manual-wake 60-second anti-re-sleep hold
   (with natural sleep resuming after sleep closing or 25 minutes idle).

External boundaries replaced with explicit deterministic `[STUB]`:
- `[STUB: LLM]` (`_StubLLM`) for upstream chat/utility completions;
- In-memory `_RecordingWSHub` spy for capturing WebSocket broadcasts.
All SQLite, FastAPI, ScheduleService, BackgroundLifeScheduler, RestGate, TimelineService,
PromptComposer, and TurnOrchestrator paths execute real production code.
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Callable
from zoneinfo import ZoneInfo

import pytest

from app.chat.timeline_service import TimelineService
from app.chat.turn_orchestrator import TurnOrchestrator, is_in_person_wake_message
from app.config import Settings
from app.db.database import Database, utc_now_iso
from app.db.migrations import run_migrations
from app.llm.client import LLMResult, LLMStreamChunk
from app.prompt.composer import PromptComposer
from app.world.background_life import BackgroundLifeScheduler
from app.world.rest_gate import RestGate
from app.world.schedule_service import (
    ScheduleService,
    infer_sleep_state,
    is_sleep_slot,
    serialize_slot_row,
    sync_character_state_from_slot,
)

try:
    from fastapi.testclient import TestClient

    from app.main import create_app

    _HAS_FASTAPI = True
except ImportError:  # pragma: no cover
    _HAS_FASTAPI = False

_SKIP_WITHOUT_FASTAPI = pytest.mark.skipif(
    not _HAS_FASTAPI,
    reason="fastapi not installed in local environment",
)

SH_TZ = ZoneInfo("Asia/Shanghai")
TEST_PASSWORD = "SleepWakeFixTestPassword!2026"
BASE_DATE = "2026-12-12"

CHAR_SERENA = "char_serena"
CHAR_ARIA = "char_aria"


def _utc_iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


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


async def _collect_events(stream: AsyncIterator[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    async for evt in stream:
        out.append(evt)
    return out


class _RecordingWSHub:
    """In-memory WebSocket broadcast spy."""

    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    async def broadcast(
        self,
        event_type: str,
        payload: dict[str, Any],
        *,
        client_types: tuple[str, ...] | None = None,
    ) -> int:
        self.events.append((event_type, dict(payload)))
        return 1

    def active_count(self, client_type: str | None = None) -> int:
        return 1

    def by_type(self, event_type: str) -> list[dict[str, Any]]:
        return [payload for et, payload in self.events if et == event_type]

    def clear(self) -> None:
        self.events.clear()


class _StubLLM:
    """[STUB: LLM] Deterministic upstream LLM stub for chat streaming & utility calls."""

    def __init__(self, default_reply: str = "唔…刚醒过来，我听见你叫我啦。") -> None:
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
        idx = len(self.stream_calls) + 1
        self.stream_calls.append(
            {
                "idx": idx,
                "purpose": purpose,
                "system_prompt": system_prompt,
                "messages": list(messages or []),
                "character_id": character_id,
            }
        )
        content = self.default_reply
        yield LLMStreamChunk(kind="content", delta=content)
        yield LLMStreamChunk(
            kind="done",
            result=LLMResult(
                content=content,
                thought_content="",
                raw_reasoning="",
                trace_id=f"tr_stub_sleep_fix_{idx}",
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
        **_kwargs: Any,
    ) -> LLMResult:
        idx = len(self.complete_calls) + 1
        self.complete_calls.append({"idx": idx, "purpose": purpose, "messages": list(messages)})
        return LLMResult(
            content=json.dumps({"should_revise": False, "revisions": []}, ensure_ascii=False),
            thought_content="",
            raw_reasoning="",
            trace_id=f"tr_stub_complete_{idx}",
            provider_id="stub_provider",
            model_id=f"stub_{purpose}",
        )


async def _seed_24h_slots(
    db: Database,
    character_id: str,
    local_date: str,
    *,
    default_room: str = "home_char_a_bedroom",
    default_activity: str = "在屋里看书听歌",
    overrides: dict[int, tuple[str, str, str]] | None = None,
) -> None:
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
    serena_sleep: str = "asleep",
    aria_sleep: str = "awake",
    serena_room: str = "home_char_a_bedroom",
    aria_room: str = "home_living",
    user_room_id: str = "home_char_a_bedroom",
    default_reply: str = "唔…刚醒过来，我听见你叫我啦。",
    subdir: str = "data",
) -> dict[str, Any]:
    settings = Settings(data_dir=tmp_path / subdir, admin_password=TEST_PASSWORD)
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    await run_migrations(db)

    await db.set_config("sleep_gate_enabled", True)
    await db.set_config("phone_debounce_enabled", False)
    await db.set_config("user_room_id", user_room_id)
    await db.set_config("user_persona", {"name": "主角", "description": "潮汐小镇的房东"})
    await db.set_config("system_timezone", "Asia/Shanghai")

    now_iso = utc_now_iso()
    async with db.write_transaction() as conn:
        for cid, name, aliases, room_id, slp, sort_ord in (
            (CHAR_SERENA, "塞蕾娜", ["蕾娜"], serena_room, serena_sleep, 0),
            (CHAR_ARIA, "艾莉娅", ["莉娅"], aria_room, aria_sleep, 1),
        ):
            await conn.execute(
                """
                INSERT INTO characters (
                  id, name, aliases_json, short_bio, persona_text,
                  default_routine_json, sort_order, enabled, created_at, updated_at
                )
                VALUES (?, ?, ?, '室友', ?, '{"bedroom_room_id":"home_char_a_bedroom"}', ?, 1, ?, ?)
                """,
                (
                    cid,
                    name,
                    json.dumps(aliases, ensure_ascii=False),
                    f"<Role_Profile>\n你是{name}。\n</Role_Profile>",
                    sort_ord,
                    now_iso,
                    now_iso,
                ),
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
                    "在卧室熟睡" if slp == "asleep" else "在房间陪伴互动",
                    now_iso,
                    slp,
                    now_iso,
                ),
            )

    ws_hub = _RecordingWSHub()
    stub_llm = _StubLLM(default_reply=default_reply)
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
    orchestrator = TurnOrchestrator(
        db=db,
        settings=settings,
        llm_client=stub_llm,
        prompt_composer=composer,
        timeline_service=timeline,
        rest_gate=rest_gate,
        ws_hub=ws_hub,
    )
    scheduler = BackgroundLifeScheduler(
        db=db,
        settings=settings,
        schedule_service=schedule_service,
        rest_gate=rest_gate,
        ws_hub=ws_hub,
        llm_client=stub_llm,
        turn_orchestrator=orchestrator,
    )
    return {
        "settings": settings,
        "db": db,
        "ws_hub": ws_hub,
        "llm": stub_llm,
        "timeline": timeline,
        "rest_gate": rest_gate,
        "schedule_service": schedule_service,
        "orchestrator": orchestrator,
        "scheduler": scheduler,
    }


async def _close_env(env: dict[str, Any]) -> None:
    await env["scheduler"].stop()
    await env["orchestrator"].flush_post_turn_tasks(timeout=3.0)
    await env["db"].close()


def _run_portal(client: Any, coro_factory: Callable[[], Any]) -> Any:
    portal = getattr(client, "portal", None)
    assert portal is not None
    return portal.call(coro_factory)


def _login_testclient(client: Any) -> dict[str, str]:
    resp = client.post(
        "/api/auth/login",
        json={"password": TEST_PASSWORD, "device_name": "sleep-fix-pytest", "issue_token": True},
    )
    assert resp.status_code == 200
    token = resp.json()["token"]
    assert isinstance(token, str) and token
    return {"Authorization": f"Bearer {token}"}


def _wire_stub_into_container(container: Any, stub_llm: _StubLLM, ws_hub: _RecordingWSHub) -> None:
    container.llm_client = stub_llm
    container.ws_hub = ws_hub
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
        if svc is not None:
            if hasattr(svc, "llm_client"):
                svc.llm_client = stub_llm
            if hasattr(svc, "ws_hub"):
                svc.ws_hub = ws_hub


# ===========================================================================
# Layer 1: Tightened `infer_sleep_state()` night classification
# ===========================================================================


@pytest.mark.parametrize(
    ("hour", "activity", "detail_note"),
    [
        # Reproduction Scenario 1: cozy cuddling & rest in bed at 22:00 must NEVER lock asleep
        (22, "和用户一起赖在角色A的卧室被窝里依偎休息", ""),
        (22, "和用户一起赖在卧室被窝里依偎休息", ""),
        (22, "穿着白丝依偎在用户怀里取暖贴贴", ""),
        (22, "在卧室休息", ""),
        (23, "在卧室歇息", ""),
        (22, "钻进被窝", ""),
        (22, "窝在被窝里发呆", ""),
        (22, "盖好被子", ""),
        (23, "和用户关灯躺下依偎撒娇", ""),
        (22, "关灯躺下准备睡觉", ""),
        # Reproduction Scenario 2: warming bed & chatting at 22:00 must NEVER lock asleep
        (22, "回房间暖被窝并陪对方聊天", ""),
        (22, "回房间暖被窝并陪对方聊会儿", ""),
        (22, "回房间暖被窝", ""),
        # Explicit insomnia / anti-sleep
        (23, "在卧室失眠休息", ""),
        (1, "熬夜不睡窝在被窝", ""),
    ],
)
def test_layer1_night_cozy_rest_and_companion_never_false_asleep(
    hour: int,
    activity: str,
    detail_note: str,
) -> None:
    state = infer_sleep_state(hour, activity, detail_note)
    assert state in ("awake", "drowsy"), f"Unexpected asleep for ({hour}, {activity!r}, {detail_note!r}): {state}"
    assert is_sleep_slot(hour, activity, detail_note) is False


def test_layer1_presleep_drowsy_and_bare_night_rest_exact_states() -> None:
    # Hour 21 pre-sleep explicitly stays drowsy (not asleep)
    assert infer_sleep_state(21, "赖着要用户抱回卧室被窝里一起准备睡觉") == "drowsy"
    assert is_sleep_slot(21, "赖着要用户抱回卧室被窝里一起准备睡觉") is False

    # Bare "休息" / "歇息" at night degrades to drowsy, daytime stays awake
    assert infer_sleep_state(22, "在卧室休息") == "drowsy"
    assert infer_sleep_state(23, "在卧室歇息") == "drowsy"
    assert infer_sleep_state(14, "在卧室休息") == "awake"

    # Bed-warming / tucked-in soft cues -> drowsy
    assert infer_sleep_state(22, "钻进被窝") == "drowsy"
    assert infer_sleep_state(22, "窝在被窝里") == "drowsy"
    assert infer_sleep_state(22, "盖好被子") == "drowsy"
    assert infer_sleep_state(22, "暖被窝") == "drowsy"

    # Cozy companion cues without explicit sleep or drowsy -> awake
    assert infer_sleep_state(22, "穿着白丝依偎在用户怀里取暖贴贴") == "awake"
    assert infer_sleep_state(22, "回房间暖被窝并陪对方聊会儿") == "awake"
    assert infer_sleep_state(22, "回房间暖被窝并陪对方聊天") == "awake"


@pytest.mark.parametrize(
    ("hour", "activity", "detail_note"),
    [
        (23, "关掉大灯留盏小夜灯，和用户钻进被窝一起入睡", ""),
        (23, "在卧室熟睡", ""),
        (2, "深度睡眠", ""),
        (10, "补觉", ""),
        (13, "午睡", ""),
        (23, "在卧室依偎在怀里熟睡", ""),
        (23, "熄灯安睡", ""),
        (23, "关灯躺下", ""),
        (0, "熄灯躺下", ""),
        (23, "关灯睡觉", ""),
        (22, "在卧室休息", "已经进入深度睡眠"),
    ],
)
def test_layer1_genuine_sleep_slots_still_classify_asleep(
    hour: int,
    activity: str,
    detail_note: str,
) -> None:
    assert infer_sleep_state(hour, activity, detail_note) == "asleep"
    assert is_sleep_slot(hour, activity, detail_note) is True


# ===========================================================================
# Layer 2: Single-source-of-truth `serialize_slot_row()` & schedule API
# ===========================================================================


def test_layer2_serialize_slot_row_exposes_single_source_sleep_fields() -> None:
    cozy_row = {
        "id": 101,
        "character_id": CHAR_SERENA,
        "local_date": BASE_DATE,
        "hour": 22,
        "start_minute": 0,
        "duration_minutes": 60,
        "room_id": "home_char_a_bedroom",
        "activity": "和用户一起赖在角色A的卧室被窝里依偎休息",
        "detail_note": "",
        "status": "planned",
        "source": "daily_gen",
    }
    drowsy_row = {
        **cozy_row,
        "id": 102,
        "hour": 21,
        "activity": "赖着要用户抱回卧室被窝里一起准备睡觉",
    }
    asleep_row = {
        **cozy_row,
        "id": 103,
        "hour": 23,
        "activity": "关掉大灯留盏小夜灯，和用户钻进被窝一起入睡",
    }

    s_cozy = serialize_slot_row(cozy_row)
    assert s_cozy["sleep_state"] in ("awake", "drowsy")
    assert s_cozy["is_sleep"] is False

    s_drowsy = serialize_slot_row(drowsy_row)
    assert s_drowsy["sleep_state"] == "drowsy"
    assert s_drowsy["is_sleep"] is False

    s_asleep = serialize_slot_row(asleep_row)
    assert s_asleep["sleep_state"] == "asleep"
    assert s_asleep["is_sleep"] is True


# ===========================================================================
# Layer 3: In-person wake detection, negation protection & one-click wake API
# ===========================================================================


@pytest.mark.parametrize(
    "text",
    [
        "喂喂喂！别直接睡着啊",
        "(捏你脸蛋)",
        "（轻轻捏了捏她的脸）",
        "喂喂喂",
        "别睡着",
        "别直接睡",
        "别睡啊",
        "别睡嘛",
        "别睡了",
        "不要睡",
        "别睡",
        "起来吧",
        "快起来",
        "起来！",
        "塞蕾娜起来啦",
        "醒了没",
        "睡了吗",
        "睡着了吗",
        "醒醒",
        "快醒醒",
        "戳戳",
        "戳你脸",
        "戳她腰",
        "拍拍你",
        "拍拍她",
        "推推她",
        "摇摇她",
        "晃晃她",
        "蹭醒她",
        "亲醒你",
        "吻醒她",
        "吻她",
        "抱起来",
    ],
)
def test_layer3_in_person_wake_patterns_positive(text: str) -> None:
    assert is_in_person_wake_message(text) is True, f"Expected wake=True for {text!r}"


@pytest.mark.parametrize(
    "text",
    [
        "轻手轻脚盖好被子，别吵醒她",
        "轻手轻脚不打扰，让她睡吧",
        "别叫醒塞蕾娜，让她再睡会儿",
        "不要摇醒她",
        "别吵醒她，我先轻手轻脚吻她一下额头就走",
        "免得吵醒她，轻轻帮她拉好被角",
        "让她好好睡吧，别打扰她",
        "她还没起床呢",
        "她还没起来",
        "她不起来",
        "她起不来",
        "看起来她睡得很香",
        "把被子拉起来帮她盖好",
        "她蜷起来睡着了",
        "别睡着凉了",
        "轻轻拍了拍被子",
        "推开门走进来",
    ],
)
def test_layer3_in_person_wake_patterns_strict_negation_protection(text: str) -> None:
    assert is_in_person_wake_message(text) is False, f"Expected wake=False for {text!r}"


@pytest.mark.asyncio
async def test_layer3_in_person_send_turn_wake_and_defer_message_id(tmp_path: Path) -> None:
    """Real reproduction scenario 3: natural wake/touch wakes solo sleeping char; quiet care stays asleep & emits message_id."""
    env = await _init_env(
        tmp_path,
        serena_sleep="asleep",
        serena_room="home_char_a_bedroom",
        user_room_id="home_char_a_bedroom",
        default_reply="唔…被你闹醒啦，怎么还不睡呀？",
    )
    try:
        db: Database = env["db"]
        orchestrator: TurnOrchestrator = env["orchestrator"]
        ws_hub: _RecordingWSHub = env["ws_hub"]
        llm: _StubLLM = env["llm"]

        # 1. Quiet care phrase with negation protection -> stays asleep, visible_char_ids=[], defer_asleep includes message_id
        ev_quiet = await _collect_events(
            orchestrator.send_turn(
                channel="in_person",
                room_key="room:home_char_a_bedroom",
                room_id="home_char_a_bedroom",
                visible_char_ids=[CHAR_SERENA],
                content="轻手轻脚盖好被子，别吵醒她",
            )
        )
        u_quiet = next(e for e in ev_quiet if e.get("type") == "user_saved")
        defer_evts = [e for e in ev_quiet if e.get("type") == "defer_asleep"]
        assert u_quiet["message"]["visible_char_ids"] == []
        assert len(defer_evts) == 1
        assert defer_evts[0]["character_id"] == CHAR_SERENA
        assert defer_evts[0]["message_id"] == u_quiet["message_id"]
        assert len(llm.stream_calls) == 0
        st = await db.fetchone("SELECT sleep_state FROM character_states WHERE character_id = ?", (CHAR_SERENA,))
        assert st is not None and st["sleep_state"] == "asleep"

        # 2. All 3 real reproduction wake messages wake solo sleeping character & broadcast character.woke_up
        for wake_text in ("喂喂喂！别直接睡着啊", "(捏你脸蛋)", "喂喂喂"):
            await db.execute_write(
                "UPDATE character_states SET sleep_state = 'asleep' WHERE character_id = ?",
                (CHAR_SERENA,),
            )
            ws_hub.clear()
            calls_before = len(llm.stream_calls)

            ev_wake = await _collect_events(
                orchestrator.send_turn(
                    channel="in_person",
                    room_key="room:home_char_a_bedroom",
                    room_id="home_char_a_bedroom",
                    visible_char_ids=[CHAR_SERENA],
                    content=wake_text,
                )
            )
            u_wake = next(e for e in ev_wake if e.get("type") == "user_saved")
            done_evts = [e for e in ev_wake if e.get("type") == "character_done"]
            assert u_wake["message"]["visible_char_ids"] == [CHAR_SERENA], f"Failed waking on {wake_text!r}"
            assert len(done_evts) == 1 and done_evts[0]["character_id"] == CHAR_SERENA
            assert len(llm.stream_calls) == calls_before + 1
            st_after = await db.fetchone(
                "SELECT sleep_state FROM character_states WHERE character_id = ?", (CHAR_SERENA,)
            )
            assert st_after is not None and st_after["sleep_state"] == "awake"
            woke_ws = ws_hub.by_type("character.woke_up")
            assert len(woke_ws) == 1 and woke_ws[0]["character_id"] == CHAR_SERENA
    finally:
        await _close_env(env)


@_SKIP_WITHOUT_FASTAPI
def test_layer3_http_wake_in_person_auth_reveal_reply_and_schedule_api(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FastAPI E2E: unauthenticated 401 -> defer_asleep(message_id) -> POST /api/chat/wake-in-person -> reveal & WS stream."""
    monkeypatch.setenv("RP_TOWN_DISABLE_SCHEDULER", "1")
    settings = Settings(data_dir=tmp_path / "e2e_wake", admin_password=TEST_PASSWORD)
    app = create_app(settings)
    stub_llm = _StubLLM(default_reply="HTTP_SERENA_WOKEN：唔…刚迷糊了一下，我醒啦！")
    ws_hub = _RecordingWSHub()

    with TestClient(app) as client:
        container = app.state.container
        _wire_stub_into_container(container, stub_llm, ws_hub)

        # 1. Unauthenticated POST /api/chat/wake-in-person MUST fail with 401
        unauth_resp = client.post(
            "/api/chat/wake-in-person",
            json={"room_id": "home_char_a_bedroom"},
        )
        assert unauth_resp.status_code == 401

        headers = _login_testclient(client)

        async def _seed() -> None:
            now_iso = utc_now_iso()
            await container.db.set_config("sleep_gate_enabled", True)
            await container.db.set_config("phone_debounce_enabled", False)
            await container.db.set_config("user_room_id", "home_char_a_bedroom")
            async with container.db.write_transaction() as conn:
                for cid, name, room_id, slp, sort_ord in (
                    (CHAR_SERENA, "塞蕾娜", "home_char_a_bedroom", "asleep", 0),
                    (CHAR_ARIA, "艾莉娅", "home_living", "awake", 1),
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
                        VALUES (?, ?, '在卧室熟睡', 'planned', ?, 1, ?, ?)
                        """,
                        (cid, room_id, slp, now_iso, now_iso),
                    )
            await _seed_24h_slots(
                container.db,
                CHAR_SERENA,
                BASE_DATE,
                overrides={
                    21: ("home_char_a_bedroom", "赖着要用户抱回卧室被窝里一起准备睡觉", ""),
                    22: ("home_char_a_bedroom", "和用户一起赖在角色A的卧室被窝里依偎休息", ""),
                    23: ("home_char_a_bedroom", "关掉大灯留盏小夜灯，和用户钻进被窝一起入睡", ""),
                },
            )

        _run_portal(client, _seed)

        # 2. Verify GET /api/schedules/{char_id} returns single-source sleep_state & is_sleep
        sched_resp = client.get(
            f"/api/schedules/{CHAR_SERENA}",
            params={"date": BASE_DATE},
            headers=headers,
        )
        assert sched_resp.status_code == 200
        slots_by_h = {int(s["hour"]): s for s in sched_resp.json()["slots"]}
        assert slots_by_h[21]["sleep_state"] == "drowsy" and slots_by_h[21]["is_sleep"] is False
        assert slots_by_h[22]["sleep_state"] in ("awake", "drowsy") and slots_by_h[22]["is_sleep"] is False
        assert slots_by_h[23]["sleep_state"] == "asleep" and slots_by_h[23]["is_sleep"] is True

        # 3. Send quiet message in solo-asleep bedroom -> defer_asleep carries message_id, 0 LLM calls
        send_resp = client.post(
            "/api/chat/send",
            headers=headers,
            json={
                "channel": "in_person",
                "room_key": "room:home_char_a_bedroom",
                "room_id": "home_char_a_bedroom",
                "content": "我回来啦，给你带了热牛奶",
                "visible_char_ids": [CHAR_SERENA],
            },
        )
        assert send_resp.status_code == 200
        sse_events = _parse_sse_events(send_resp.text)
        user_saved = next(e for e in sse_events if e.get("type") == "user_saved")
        defer_evts = [e for e in sse_events if e.get("type") == "defer_asleep"]
        assert user_saved["message"]["visible_char_ids"] == []
        assert len(defer_evts) == 1
        deferred_msg_id = int(defer_evts[0]["message_id"])
        assert deferred_msg_id == int(user_saved["message_id"])
        assert len(stub_llm.stream_calls) == 0

        async def _get_epoch() -> int:
            row = await container.db.fetchone(
                "SELECT input_epoch FROM character_states WHERE character_id = ?",
                (CHAR_SERENA,),
            )
            assert row is not None
            return int(row["input_epoch"])

        epoch_before = _run_portal(client, _get_epoch)
        ws_hub.clear()

        # 4. One-click wake via POST /api/chat/wake-in-person with explicit message_id
        wake_resp = client.post(
            "/api/chat/wake-in-person",
            headers=headers,
            json={
                "room_id": "home_char_a_bedroom",
                "room_key": "room:home_char_a_bedroom",
                "character_ids": [CHAR_SERENA],
                "message_id": deferred_msg_id,
            },
        )
        assert wake_resp.status_code == 200
        wake_data = wake_resp.json()
        assert wake_data["ok"] is True
        assert wake_data["woken_character_ids"] == [CHAR_SERENA]
        assert wake_data["replied"] is True
        assert wake_data["message_id"] == deferred_msg_id
        assert isinstance(wake_data["run_id"], str) and wake_data["run_id"].startswith("run_")

        # Wait for decoupled async reply task to finish
        _run_portal(client, lambda: container.turn_orchestrator.wait_active_runs("room:home_char_a_bedroom", timeout=5.0))

        # Verify state, visibility patch, epoch bump, WS streaming & persisted reply
        async def _inspect_after_wake() -> dict[str, Any]:
            st = await container.db.fetchone(
                "SELECT sleep_state, input_epoch FROM character_states WHERE character_id = ?",
                (CHAR_SERENA,),
            )
            msg = await container.db.fetchone(
                "SELECT visible_char_ids_json FROM timeline_messages WHERE id = ?",
                (deferred_msg_id,),
            )
            replies = await container.db.fetchall(
                """
                SELECT sender_id, content, visible_char_ids_json
                FROM timeline_messages
                WHERE room_key = 'room:home_char_a_bedroom' AND sender_type = 'character'
                ORDER BY seq ASC
                """
            )
            return {
                "sleep_state": st["sleep_state"],
                "input_epoch": int(st["input_epoch"]),
                "msg_visible": json.loads(msg["visible_char_ids_json"]),
                "replies": [dict(r) for r in replies],
            }

        after = _run_portal(client, _inspect_after_wake)
        assert after["sleep_state"] == "awake"
        assert after["input_epoch"] > epoch_before
        assert after["msg_visible"] == [CHAR_SERENA]
        assert len(after["replies"]) == 1
        assert after["replies"][0]["sender_id"] == CHAR_SERENA
        assert "HTTP_SERENA_WOKEN" in after["replies"][0]["content"]
        assert len(stub_llm.stream_calls) == 1
        # Prompt must have seen the previously blocked user message!
        prompt_blob = json.dumps(stub_llm.stream_calls[0]["messages"], ensure_ascii=False)
        assert "带了热牛奶" in prompt_blob

        woke_ws = ws_hub.by_type("character.woke_up")
        assert len(woke_ws) == 1 and woke_ws[0]["character_id"] == CHAR_SERENA
        assert len(ws_hub.by_type("chat.character_start")) == 1
        assert len(ws_hub.by_type("chat.character_done")) == 1
        assert len(ws_hub.by_type("message.new")) == 1
        assert len(ws_hub.by_type("chat.done")) >= 1

        # 5. Auto-lookup mode (message_id omitted) + cross-room message rejection safety
        async def _reset_asleep_and_seed_other_room_msg() -> int:
            await container.db.execute_write(
                "UPDATE character_states SET sleep_state = 'asleep' WHERE character_id = ?",
                (CHAR_SERENA,),
            )
            other_msg = await container.timeline_service.append_message(
                channel="in_person",
                room_key="room:home_living",
                room_id="home_living",
                sender_type="user",
                sender_id="user",
                visible_char_ids=[CHAR_ARIA],
                content="客厅的秘密消息绝不能被卧室唤醒接口泄露",
            )
            return int(other_msg["id"])

        other_room_msg_id = _run_portal(client, _reset_asleep_and_seed_other_room_msg)

        # Cross-room message_id: wakes character safely, does NOT reveal/replay other room's message
        cross_resp = client.post(
            "/api/chat/wake-in-person",
            headers=headers,
            json={
                "room_id": "home_char_a_bedroom",
                "message_id": other_room_msg_id,
            },
        )
        assert cross_resp.status_code == 200
        cross_data = cross_resp.json()
        assert cross_data["ok"] is True
        assert cross_data["woken_character_ids"] == [CHAR_SERENA]
        assert cross_data["replied"] is False
        assert cross_data["message_id"] is None

        # Now put Serena asleep again, send a quiet bedroom message, and call wake WITHOUT message_id
        _run_portal(
            client,
            lambda: container.db.execute_write(
                "UPDATE character_states SET sleep_state = 'asleep' WHERE character_id = ?",
                (CHAR_SERENA,),
            ),
        )
        send2 = client.post(
            "/api/chat/send",
            headers=headers,
            json={
                "channel": "in_person",
                "room_key": "room:home_char_a_bedroom",
                "room_id": "home_char_a_bedroom",
                "content": "第二条需要自动发现的消息",
                "visible_char_ids": [CHAR_SERENA],
            },
        )
        assert send2.status_code == 200
        msg2_id = next(e["message_id"] for e in _parse_sse_events(send2.text) if e.get("type") == "user_saved")

        auto_wake_resp = client.post(
            "/api/chat/wake-in-person",
            headers=headers,
            json={"room_id": "home_char_a_bedroom"},
        )
        assert auto_wake_resp.status_code == 200
        auto_data = auto_wake_resp.json()
        assert auto_data["ok"] is True
        assert auto_data["woken_character_ids"] == [CHAR_SERENA]
        assert auto_data["replied"] is True
        assert auto_data["message_id"] == msg2_id

        _run_portal(client, lambda: container.turn_orchestrator.wait_active_runs("room:home_char_a_bedroom", timeout=5.0))
        assert len(stub_llm.stream_calls) == 2


# ===========================================================================
# Layer 4: 20-min hot-chat anti-instant-sleep + manual-wake 60s anti-re-sleep
# ===========================================================================


@pytest.mark.asyncio
async def test_layer4_sync_character_state_from_slot_preserve_contract(tmp_path: Path) -> None:
    env = await _init_env(tmp_path, serena_sleep="awake", serena_room="home_char_a_bedroom")
    try:
        db: Database = env["db"]
        sleep_slot = {
            "hour": 23,
            "room_id": "home_char_a_bedroom",
            "activity": "关灯入睡",
            "detail_note": "",
            "execution_receipt": None,
        }

        # 1. preserve_awake_from_asleep=True (default target='drowsy'): awake -> drowsy
        async with db.write_transaction() as conn:
            diff_drowsy = await sync_character_state_from_slot(
                conn,
                CHAR_SERENA,
                sleep_slot,
                preserve_awake_from_asleep=True,
                preserve_reason="unit_hot_chat",
            )
        assert diff_drowsy["new_sleep_state"] == "drowsy"
        assert diff_drowsy["sleep_preserved"] is True

        # 2. Reset to awake, target_preserved_sleep='awake': awake -> awake
        await db.execute_write(
            "UPDATE character_states SET sleep_state = 'awake' WHERE character_id = ?",
            (CHAR_SERENA,),
        )
        async with db.write_transaction() as conn:
            diff_awake = await sync_character_state_from_slot(
                conn,
                CHAR_SERENA,
                sleep_slot,
                preserve_awake_from_asleep=True,
                target_preserved_sleep="awake",
                preserve_reason="unit_manual_wake",
            )
        assert diff_awake["new_sleep_state"] == "awake"
        assert diff_awake["sleep_preserved"] is True

        # 3. Already asleep -> remains asleep (never falsely woken by preserve flag)
        await db.execute_write(
            "UPDATE character_states SET sleep_state = 'asleep' WHERE character_id = ?",
            (CHAR_SERENA,),
        )
        async with db.write_transaction() as conn:
            diff_asleep = await sync_character_state_from_slot(
                conn,
                CHAR_SERENA,
                sleep_slot,
                preserve_awake_from_asleep=True,
            )
        assert diff_asleep["new_sleep_state"] == "asleep"
        assert diff_asleep["sleep_preserved"] is False
    finally:
        await _close_env(env)


@pytest.mark.asyncio
async def test_layer4_hot_chat_20min_protection_sleep_closing_and_idle_timeout(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Recent 20-min same-room in-person chat softens hour-boundary asleep -> drowsy; sleep closing or 25m idle allows asleep."""
    env = await _init_env(
        tmp_path,
        serena_sleep="awake",
        serena_room="home_char_a_bedroom",
        user_room_id="home_char_a_bedroom",
    )
    try:
        db: Database = env["db"]
        scheduler: BackgroundLifeScheduler = env["scheduler"]

        await _seed_24h_slots(
            db,
            CHAR_SERENA,
            BASE_DATE,
            overrides={
                22: ("home_char_a_bedroom", "关灯入睡", "准备睡觉了，已经入睡"),
                23: ("home_char_a_bedroom", "在卧室熟睡", ""),
            },
        )
        await _seed_24h_slots(db, CHAR_ARIA, BASE_DATE, default_room="home_living", default_activity="在客厅看书")

        t_21_55 = datetime(2026, 12, 12, 21, 55, tzinfo=SH_TZ)
        t_22_00 = datetime(2026, 12, 12, 22, 0, tzinfo=SH_TZ)
        t_22_25 = datetime(2026, 12, 12, 22, 25, tzinfo=SH_TZ)

        # Insert active in-person exchange 5 minutes before 22:00 boundary
        async with db.write_transaction() as conn:
            seq1 = await db.next_timeline_seq(conn)
            await conn.execute(
                """
                INSERT INTO timeline_messages (
                  seq, channel, room_key, room_id, sender_type, sender_id,
                  visible_char_ids_json, content, attachments_json, created_at
                )
                VALUES (?, 'in_person', 'room:home_char_a_bedroom', 'home_char_a_bedroom',
                        'user', 'user', ?, '今晚风好舒服，再多聊会儿嘛', '[]', ?)
                """,
                (seq1, json.dumps([CHAR_SERENA]), _utc_iso(t_21_55)),
            )
            seq2 = await db.next_timeline_seq(conn)
            await conn.execute(
                """
                INSERT INTO timeline_messages (
                  seq, channel, room_key, room_id, sender_type, sender_id,
                  visible_char_ids_json, content, attachments_json, created_at
                )
                VALUES (?, 'in_person', 'room:home_char_a_bedroom', 'home_char_a_bedroom',
                        'character', ?, ?, '好呀，我也不困，再陪你聊一会儿', '[]', ?)
                """,
                (seq2, CHAR_SERENA, json.dumps([CHAR_SERENA]), _utc_iso(t_21_55 + timedelta(seconds=15))),
            )

        # 1. At 22:00 (5 min after hot chat): MUST soften to 'drowsy', NEVER snap to 'asleep'!
        with caplog.at_level(logging.INFO):
            await scheduler.run_minute_sync_tick(now=t_22_00)
        st_2200 = await db.fetchone("SELECT sleep_state FROM character_states WHERE character_id = ?", (CHAR_SERENA,))
        assert st_2200 is not None and st_2200["sleep_state"] == "drowsy"
        assert any("recent_in_person_hot_chat" in rec.getMessage() for rec in caplog.records)

        # 2. At 22:25 (30 min after last message > 20 min): naturally transitions to 'asleep'
        await scheduler.run_minute_sync_tick(now=t_22_25)
        st_2225 = await db.fetchone("SELECT sleep_state FROM character_states WHERE character_id = ?", (CHAR_SERENA,))
        assert st_2225 is not None and st_2225["sleep_state"] == "asleep"

        # 3. Exception: recent message reached explicit sleep closing -> allows immediate natural asleep
        await db.execute_write(
            "UPDATE character_states SET sleep_state = 'awake' WHERE character_id = ?",
            (CHAR_SERENA,),
        )
        t_23_00 = datetime(2026, 12, 12, 23, 0, tzinfo=SH_TZ)
        t_23_02 = datetime(2026, 12, 12, 23, 2, tzinfo=SH_TZ)
        async with db.write_transaction() as conn:
            seq3 = await db.next_timeline_seq(conn)
            await conn.execute(
                """
                INSERT INTO timeline_messages (
                  seq, channel, room_key, room_id, sender_type, sender_id,
                  visible_char_ids_json, content, attachments_json, created_at
                )
                VALUES (?, 'in_person', 'room:home_char_a_bedroom', 'home_char_a_bedroom',
                        'user', 'user', ?, '困啦，晚安，一起睡吧', '[]', ?)
                """,
                (seq3, json.dumps([CHAR_SERENA]), _utc_iso(t_23_00)),
            )
            seq4 = await db.next_timeline_seq(conn)
            await conn.execute(
                """
                INSERT INTO timeline_messages (
                  seq, channel, room_key, room_id, sender_type, sender_id,
                  visible_char_ids_json, content, attachments_json, created_at
                )
                VALUES (?, 'in_person', 'room:home_char_a_bedroom', 'home_char_a_bedroom',
                        'character', ?, ?, '晚安，闭眼睡啦，做个好梦～', '[]', ?)
                """,
                (seq4, CHAR_SERENA, json.dumps([CHAR_SERENA]), _utc_iso(t_23_00 + timedelta(seconds=10))),
            )

        await scheduler.run_minute_sync_tick(now=t_23_02)
        st_2302 = await db.fetchone("SELECT sleep_state FROM character_states WHERE character_id = ?", (CHAR_SERENA,))
        assert st_2302 is not None and st_2302["sleep_state"] == "asleep"
    finally:
        await _close_env(env)


@pytest.mark.asyncio
async def test_layer4_manual_wake_prevents_60s_resleep_bounce_and_sleeps_after_25m(
    tmp_path: Path,
) -> None:
    """After waking via wake_in_person_room (or wake keyword), minute_sync at +60s MUST NOT push her back to asleep; +25m idle allows asleep."""
    env = await _init_env(
        tmp_path,
        serena_sleep="asleep",
        serena_room="home_char_a_bedroom",
        user_room_id="home_char_a_bedroom",
    )
    try:
        db: Database = env["db"]
        orchestrator: TurnOrchestrator = env["orchestrator"]
        scheduler: BackgroundLifeScheduler = env["scheduler"]

        # Seed real current local date + hour with an explicit asleep slot so wall-clock wake_in_person_room aligns cleanly
        now_local = datetime.now(SH_TZ).replace(second=0, microsecond=0)
        today_str = now_local.strftime("%Y-%m-%d")
        tomorrow_str = (now_local + timedelta(days=1)).strftime("%Y-%m-%d")
        for d_str in (today_str, tomorrow_str):
            await _seed_24h_slots(
                db,
                CHAR_SERENA,
                d_str,
                default_room="home_char_a_bedroom",
                default_activity="在卧室深度睡眠",
            )
            await _seed_24h_slots(
                db,
                CHAR_ARIA,
                d_str,
                default_room="home_living",
                default_activity="在客厅看书",
            )

        # 1. User clicks one-click "轻轻叫醒她" (no pending message needed to test hold)
        wake_res = await orchestrator.wake_in_person_room(
            room_id="home_char_a_bedroom",
            room_key="room:home_char_a_bedroom",
            character_ids=[CHAR_SERENA],
        )
        assert wake_res["ok"] is True
        assert wake_res["woken_character_ids"] == [CHAR_SERENA]

        st_now = await db.fetchone("SELECT sleep_state FROM character_states WHERE character_id = ?", (CHAR_SERENA,))
        assert st_now is not None and st_now["sleep_state"] == "awake"

        # 2. 60 seconds later: minute_sync runs against the asleep slot -> MUST remain 'awake' (no 60s re-sleep bounce!)
        await scheduler.run_minute_sync_tick(now=now_local + timedelta(seconds=60))
        st_60s = await db.fetchone("SELECT sleep_state FROM character_states WHERE character_id = ?", (CHAR_SERENA,))
        assert st_60s is not None and st_60s["sleep_state"] == "awake"

        # 3. 25 minutes later with zero interaction -> naturally transitions back to 'asleep'
        await scheduler.run_minute_sync_tick(now=now_local + timedelta(minutes=25))
        st_25m = await db.fetchone("SELECT sleep_state FROM character_states WHERE character_id = ?", (CHAR_SERENA,))
        assert st_25m is not None and st_25m["sleep_state"] == "asleep"

        # 4. Keyword wake ("喂喂喂！别直接睡着啊") also holds against +60s minute_sync bounce
        ev_kw = await _collect_events(
            orchestrator.send_turn(
                channel="in_person",
                room_key="room:home_char_a_bedroom",
                room_id="home_char_a_bedroom",
                visible_char_ids=[CHAR_SERENA],
                content="喂喂喂！别直接睡着啊",
            )
        )
        assert any(e.get("type") == "character_done" and e.get("character_id") == CHAR_SERENA for e in ev_kw)

        await scheduler.run_minute_sync_tick(now=now_local + timedelta(seconds=60))
        st_kw_60s = await db.fetchone(
            "SELECT sleep_state FROM character_states WHERE character_id = ?", (CHAR_SERENA,)
        )
        assert st_kw_60s is not None and st_kw_60s["sleep_state"] == "awake"
    finally:
        await _close_env(env)
