"""Comprehensive pytest suite for Track A proactive sleep gating & anti-spam root fixes.

Covers:
1. All-day (0..23) `infer_sleep_state` & `is_sleep_slot` (positive sleep, drowsy, awake counterexamples),
   plus `sync_character_state_from_slot` + `StateService.decay_all_states` energy recovery.
2. Double-layer hard sleep gating (`character_states.sleep_state` + active `schedule_slots`)
   across `BackgroundLifeScheduler` and `ProactiveEngine`, including `drowsy` exclusion from
   `judged_drop_cooldown`, cross-hour pre-Stage-9 race abort & pending quota release, and awake pass-through.
3. Root fix for `status='failed'` bypassing anti-spam gates and empty `ntfy_topic` handling:
   - `PushDispatcher` marks persisted messages (`message_id IS NOT NULL`) as
     `status='dispatched', delivery_channel='in_app_only'` when `ntfy_topic=""`.
   - Historical `status='failed' AND message_id IS NOT NULL` rows are enforced by all four gates:
     Gate 5 (`unanswered_circuit_breaker`), Gate 6 (`daily_quota`), Gate 6b (`backoff_pacing`),
     and Gate 7a (`dedupe`).
   - Reverse case: `status='failed' AND message_id IS NULL` never consumes quota or triggers gates.
4. Anti-repetition, `[SKIP]` opt-out, and upgraded `PersonaJudge` context:
   - `_load_recent_chat_snippet` labels unanswered proactive messages distinctly.
   - `[SKIP]` draft aborts cleanly without persisting to `timeline_messages` or `proactive_records`.
   - `PersonaJudge` wire prompt includes local time, `sleep_state`, current schedule, and recent proactive history.

NOTE: Only external LLM completion endpoints and outbound ntfy HTTP transport are replaced with
deterministic `[STUB]` doubles; SQLite (`Database` + `SCHEMA_SQL`), `StateService`, `ScheduleService`,
`BackgroundLifeScheduler`, `ProactiveEngine`, `PushDispatcher`, `PersonaJudge`, and `TimelineService`
all run against real production code.
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

import httpx
import pytest

from app.chat.timeline_service import TimelineService
from app.config import Settings
from app.db.crypto import SecretManager
from app.db.database import Database, utc_now_iso
from app.db.migrations import run_migrations
from app.llm.client import LLMResult
from app.proactive.dispatcher import PushDispatcher, save_proactive_config
from app.proactive.engine import (
    PROACTIVE_DRAFT_SKIP_TOKEN,
    ProactiveEngine,
    ProactiveOpportunity,
    build_dedupe_key,
    is_proactive_skip_draft,
)
from app.proactive.persona_judge import PersonaJudge
from app.world.background_life import BackgroundLifeScheduler
from app.world.schedule_service import (
    ScheduleService,
    infer_sleep_state,
    is_sleep_slot,
    sync_character_state_from_slot,
)
from app.world.state_service import StateService

SH_TZ = ZoneInfo("Asia/Shanghai")
TEST_PASSWORD = "TrackASleepTestPassword!2026"
BASE_DATE = "2026-12-07"


def _utc_iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


class _StubLLM:
    """[STUB] Deterministic external LLM double recording every call."""

    def __init__(self, handler: Callable[[dict[str, Any], int], Any], *, db: Database | None = None) -> None:
        self._handler = handler
        self.db = db
        self.calls: list[dict[str, Any]] = []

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
    ) -> LLMResult:
        call = {
            "purpose": purpose,
            "system_prompt": system_prompt,
            "messages": messages,
            "manifest": manifest,
            "character_id": character_id,
            "params": dict(params or {}),
        }
        self.calls.append(call)
        outcome = self._handler(call, len(self.calls))
        if asyncio.iscoroutine(outcome):
            outcome = await outcome
        if isinstance(outcome, Exception):
            raise outcome
        if isinstance(outcome, LLMResult):
            return outcome
        content = json.dumps(outcome, ensure_ascii=False) if isinstance(outcome, dict) else str(outcome)
        return LLMResult(
            content=content,
            thought_content="",
            raw_reasoning="",
            trace_id=f"tr_stub_{len(self.calls)}",
            provider_id="stub_provider",
            model_id=f"stub_{purpose}",
            latency_ms=8,
        )


class _RecordingWSHub:
    """In-memory WS broadcast recorder (no real sockets needed for push unit assertions)."""

    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    async def broadcast(
        self,
        event_type: str,
        payload: dict[str, Any],
        *,
        client_types: tuple[str, ...] | None = None,
    ) -> int:
        self.events.append((event_type, payload))
        return 0


def _approve_judge_handler(_call: dict[str, Any], _n: int) -> dict[str, Any]:
    return {"decision": "send", "score": 90, "reason": "自然贴合人设且符合当前作息"}


async def _init_env(
    tmp_path: Path,
    *,
    llm_handler: Callable[[dict[str, Any], int], Any] | None = None,
    proactive_cfg: dict[str, Any] | None = None,
    ntfy_handler: Callable[[httpx.Request], httpx.Response] | None = None,
    seed_second_char: bool = False,
) -> dict[str, Any]:
    """Initialize real SQLite schema, services, and [STUB] external LLM/ntfy boundaries."""
    settings = Settings(data_dir=tmp_path / "data", admin_password=TEST_PASSWORD)
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    await run_migrations(db)
    # Place user in bedroom so phone DM proactive checks for chars in home_living aren't suppressed by same-room guard.
    await db.set_config("user_room_id", "home_my_bedroom")
    secrets = SecretManager(settings.secret_path)

    now_iso = utc_now_iso()
    chars: list[tuple[str, str, str, str, str, int, str]] = [
        (
            "char_a",
            "林汐",
            "昼伏夜出的傲娇吸血鬼插画师",
            "<Role_Profile>\n林汐是嘴硬心软的傲娇吸血鬼插画师，白天习惯拉紧窗帘补眠，醒后爱画插画喝饮品。\n</Role_Profile>",
            '{"bedroom_room_id":"home_char_a_bedroom","wake_hour":12,"sleep_hour":3}',
            0,
            "home_char_a_bedroom",
        ),
    ]
    if seed_second_char:
        chars.append(
            (
                "char_b",
                "白桃",
                "软乎乎的水史莱姆室友",
                "<Role_Profile>\n白桃是元气温软的室友，习惯早睡早起，喜欢在客厅吃早餐。\n</Role_Profile>",
                '{"bedroom_room_id":"home_char_b_bedroom","wake_hour":8,"sleep_hour":23}',
                1,
                "home_living",
            )
        )

    for cid, name, bio, persona, routine, order_idx, room_id in chars:
        await db.execute_write(
            """
            INSERT INTO characters (
              id, name, aliases_json, avatar_url, short_bio, persona_text,
              default_routine_json, tts_provider, tts_voice_id, tts_config_json,
              sort_order, enabled, created_at, updated_at
            )
            VALUES (?, ?, '[]', NULL, ?, ?, ?, 'fish_audio', NULL, '{}', ?, 1, ?, ?)
            """,
            (cid, name, bio, persona, routine, order_idx, now_iso, now_iso),
        )
        await db.execute_write(
            """
            INSERT INTO character_states (
              character_id, room_id, activity_text, activity_basis,
              energy, mood_joy, mood_anger, mood_sorrow, mood_fear,
              mood_updated_at, sleep_state, busy_until, conditions_json,
              input_epoch, updated_at
            )
            VALUES (?, ?, '自由活动', 'planned', 80, 6.2, 6.0, 6.0, 6.0, ?, 'awake', NULL, '[]', 0, ?)
            """,
            (cid, room_id, now_iso, now_iso),
        )

    base_cfg: dict[str, Any] = {
        "enabled": True,
        "quiet_start": "23:30",
        "quiet_end": "08:00",
        "intensity": "balanced",
        "daily_limit_per_char": 4,
        "unanswered_pause_after": 2,
        "cooldown_minutes": 0,
        "persona_judge_min_score": 70,
        "ntfy_enabled": True,
        "ntfy_url": "http://127.0.0.1:8415",
        "ntfy_topic": "rp_town_track_a_topic",
        "public_base_url": "https://town.example.com",
        "ntfy_token": "tk_track_a_stub",
        "native_apk_push_enabled": False,
        "base_interval_minutes": 120,
    }
    if proactive_cfg:
        base_cfg.update(proactive_cfg)
    await save_proactive_config(db, secrets, base_cfg)

    # [STUB] Outbound ntfy HTTP transport
    ntfy_requests: list[httpx.Request] = []

    def _default_ntfy(req: httpx.Request) -> httpx.Response:
        ntfy_requests.append(req)
        return httpx.Response(200, json={"id": f"ntfy_{len(ntfy_requests)}"})

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(ntfy_handler or _default_ntfy))
    ws_hub = _RecordingWSHub()
    stub_llm = _StubLLM(llm_handler or _approve_judge_handler, db=db)

    timeline = TimelineService(db=db, settings=settings)
    state_service = StateService(db=db, settings=settings)
    schedule_service = ScheduleService(db=db, settings=settings, llm_client=stub_llm)
    judge = PersonaJudge(llm_client=stub_llm, settings=settings, timeout_seconds=2.0)
    dispatcher = PushDispatcher(db, settings, secrets, ws_hub=ws_hub, http_client=http_client)
    engine = ProactiveEngine(
        db=db,
        settings=settings,
        secrets=secrets,
        timeline_service=timeline,
        persona_judge=judge,
        dispatcher=dispatcher,
        llm_client=stub_llm,
        ws_hub=ws_hub,
    )
    scheduler = BackgroundLifeScheduler(
        db=db,
        settings=settings,
        schedule_service=schedule_service,
        state_service=state_service,
        ws_hub=ws_hub,
        proactive_engine=engine,
        llm_client=stub_llm,
    )
    return {
        "settings": settings,
        "db": db,
        "secrets": secrets,
        "http_client": http_client,
        "ntfy_requests": ntfy_requests,
        "ws_hub": ws_hub,
        "stub_llm": stub_llm,
        "timeline": timeline,
        "state_service": state_service,
        "schedule_service": schedule_service,
        "judge": judge,
        "dispatcher": dispatcher,
        "engine": engine,
        "scheduler": scheduler,
    }


async def _close_env(env: dict[str, Any]) -> None:
    await env["http_client"].aclose()
    await env["db"].close()


async def _insert_slot(
    db: Database,
    *,
    character_id: str,
    local_date: str,
    hour: int,
    activity: str,
    detail_note: str = "",
    room_id: str = "home_char_a_bedroom",
    start_minute: int = 0,
    duration_minutes: int = 60,
    status: str = "planned",
    source: str = "daily_gen",
) -> int:
    now_iso = utc_now_iso()
    return await db.execute_write(
        """
        INSERT INTO schedule_slots (
          character_id, local_date, hour, start_minute, duration_minutes,
          room_id, activity, detail_note, companion_with_json,
          status, execution_receipt, source, locked_by_user, updated_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, '[]', ?, NULL, ?, 0, ?)
        ON CONFLICT(character_id, local_date, hour, start_minute) DO UPDATE SET
          duration_minutes = excluded.duration_minutes,
          room_id = excluded.room_id,
          activity = excluded.activity,
          detail_note = excluded.detail_note,
          status = excluded.status,
          source = excluded.source,
          updated_at = excluded.updated_at
        """,
        (
            character_id,
            local_date,
            hour,
            start_minute,
            duration_minutes,
            room_id,
            activity,
            detail_note,
            status,
            source,
            now_iso,
        ),
    )


async def _seed_24h_schedule(
    db: Database,
    *,
    character_id: str,
    local_date: str,
    overrides: dict[int, tuple[str, str, str]] | None = None,
) -> None:
    """Seed all 24 distinct hours with source='daily_gen' so background ticks never trigger regen LLM."""
    ov = overrides or {}
    for hour in range(24):
        if hour in ov:
            room_id, activity, note = ov[hour]
        elif hour < 7 or hour >= 23:
            room_id, activity, note = "home_char_a_bedroom", "安稳睡眠", ""
        else:
            room_id, activity, note = "home_living", f"在客厅画画_{hour:02d}", ""
        await _insert_slot(
            db,
            character_id=character_id,
            local_date=local_date,
            hour=hour,
            room_id=room_id,
            activity=activity,
            detail_note=note,
        )


async def _insert_timeline_msg(
    db: Database,
    *,
    character_id: str,
    sender_type: str,
    sender_id: str,
    content: str,
    created_at: datetime,
    is_proactive: bool = False,
    channel: str = "phone",
    room_key: str | None = None,
    recalled_at: str | None = None,
) -> int:
    rk = room_key or f"phone:dm:{character_id}"
    async with db.write_transaction() as conn:
        seq = await db.next_timeline_seq(conn)
        cur = await conn.execute(
            """
            INSERT INTO timeline_messages (
              seq, channel, room_key, room_id, sender_type, sender_id,
              visible_char_ids_json, content, attachments_json,
              is_proactive, recalled_at, created_at
            )
            VALUES (?, ?, ?, NULL, ?, ?, ?, ?, '[]', ?, ?, ?)
            """,
            (
                seq,
                channel,
                rk,
                sender_type,
                sender_id,
                json.dumps([character_id], ensure_ascii=False),
                content,
                1 if is_proactive else 0,
                recalled_at,
                _utc_iso(created_at),
            ),
        )
        return int(cur.lastrowid or 0)


async def _insert_proactive_record(
    db: Database,
    *,
    character_id: str,
    intent: str,
    dedupe_key: str,
    status: str,
    created_at: datetime,
    message_id: int | None = None,
    delivery_channel: str | None = "ntfy",
    error_text: str | None = None,
    judge_result: dict[str, Any] | None = None,
) -> int:
    ts = _utc_iso(created_at)
    judge_json = json.dumps(judge_result, ensure_ascii=False) if judge_result is not None else None
    return await db.execute_write(
        """
        INSERT INTO proactive_records (
          character_id, intent, dedupe_key, status,
          judge_result_json, message_id, delivery_channel,
          fallback_used, error_text, created_at, updated_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?)
        """,
        (
            character_id,
            intent,
            dedupe_key,
            status,
            judge_json,
            message_id,
            delivery_channel,
            error_text,
            ts,
            ts,
        ),
    )


# ===========================================================================
# 1. All-Day (0..23) Sleep Classification & Energy Recovery
# ===========================================================================


@pytest.mark.parametrize(
    ("hour", "activity", "detail_note"),
    [
        (9, "深度睡眠", ""),
        (10, "补眠", ""),
        (13, "午休小憩", ""),
        (14, "午睡打盹", ""),
        (3, "酣睡", ""),
        (11, "回笼觉", ""),
        (15, "拉上窗帘安静待着", "有点困倦，先补眠一会儿"),
    ],
)
def test_infer_sleep_state_positive_all_day_cases(hour: int, activity: str, detail_note: str) -> None:
    """Explicit sleep/nap/catch-up activities must classify as asleep across all hours 0..23."""
    assert infer_sleep_state(hour, activity, detail_note) == "asleep"
    assert is_sleep_slot(hour, activity, detail_note) is True


def test_infer_sleep_state_covers_every_hour_0_to_23() -> None:
    """Verify full 0..23 hour sweep never restricts explicit sleep recognition to night hours."""
    for hour in range(24):
        assert infer_sleep_state(hour, "深度睡眠") == "asleep", f"hour={hour} failed"
        assert is_sleep_slot(hour, "深度睡眠") is True, f"hour={hour} failed"


@pytest.mark.parametrize(
    ("hour", "activity", "detail_note"),
    [
        (23, "睡前护肤", ""),
        (22, "犯困打哈欠", ""),
        (8, "赖床", ""),
        (23, "准备睡觉", ""),
        (12, "没睡醒迷迷糊糊", ""),
    ],
)
def test_infer_sleep_state_drowsy_cases(hour: int, activity: str, detail_note: str) -> None:
    """Pre-sleep, sleepy, and lingering-in-bed activities must classify as drowsy (not asleep)."""
    assert infer_sleep_state(hour, activity, detail_note) == "drowsy"
    assert is_sleep_slot(hour, activity, detail_note) is False


@pytest.mark.parametrize(
    ("hour", "activity", "detail_note"),
    [
        (7, "起床洗漱", ""),
        (9, "换下睡衣准备吃早饭", ""),
        (8, "赖床刷手机", ""),
        (23, "敷睡眠面膜看书", ""),
        (23, "敷睡眠面膜", ""),
        (1, "失眠看电影", ""),
        (1, "失眠睡不着", ""),
        (14, "午休室聊天", ""),
        (15, "午休", "在咖啡馆喝咖啡刷手机"),
    ],
)
def test_infer_sleep_state_awake_counterexamples_never_misclassified(
    hour: int, activity: str, detail_note: str
) -> None:
    """Awake activities, insomnia, and false-positive sleep compounds must stay awake."""
    assert infer_sleep_state(hour, activity, detail_note) == "awake"
    assert is_sleep_slot(hour, activity, detail_note) is False


@pytest.mark.parametrize(
    ("hour", "activity", "detail_note"),
    [
        (
            8,
            "深度睡眠，丝毫没被早间的动静吵醒",
            "拉严的窗帘挡住微弱晨光，继续安稳沉睡",
        ),
        (8, "熟睡，未被闹钟叫醒", ""),
        (8, "安稳沉睡，丝毫不会被窗外动静惊醒", ""),
        (8, "继续补觉，一觉睡到自然醒", ""),
        (8, "睡到自然醒", ""),
        (8, "一觉睡到自然醒", ""),
        (8, "睡至自然醒", ""),
        (8, "一觉到自然醒", ""),
        (8, "在卧室里睡觉，懒得起床也不看手机", ""),
        (8, "深度睡眠，还没醒", ""),
        (8, "睡觉，懒得看手机也没回消息", ""),
    ],
)
def test_infer_sleep_state_negated_wakeup_cues_remain_asleep(
    hour: int, activity: str, detail_note: str
) -> None:
    """Negated waking and phone actions must not override explicit sleep cues."""
    assert infer_sleep_state(hour, activity, detail_note) == "asleep"


@pytest.mark.parametrize(
    "activity",
    [
        "被闹钟吵醒后起床洗漱",
        "自然醒伸个懒腰下床",
        "刚睡醒查看手机消息",
        "被室友叫醒准备出门",
        "熟睡到半点后起床洗漱",
        "睡醒后赖床",
        "刚睡醒刷手机",
    ],
)
def test_infer_sleep_state_real_wakeup_cues_remain_awake(activity: str) -> None:
    """Positive wake-up cues must remain awake after negation masking."""
    assert infer_sleep_state(8, activity) == "awake"


@pytest.mark.asyncio
async def test_sync_negated_wakeup_slot_does_not_report_false_wakeup(tmp_path: Path) -> None:
    """Moving from 07:00 deep sleep into the negated-wakeup 08:00 slot is not a wake-up."""
    env = await _init_env(tmp_path)
    db: Database = env["db"]

    try:
        await _insert_slot(
            db,
            character_id="char_a",
            local_date=BASE_DATE,
            hour=7,
            activity="深度睡眠，抱着抱枕蜷缩成小小一团",
        )
        await _insert_slot(
            db,
            character_id="char_a",
            local_date=BASE_DATE,
            hour=8,
            activity="深度睡眠，丝毫没被早间的动静吵醒",
            detail_note="拉严的窗帘挡住微弱晨光，继续安稳沉睡",
        )
        slot_7 = await db.fetchone(
            "SELECT * FROM schedule_slots WHERE character_id = 'char_a' AND local_date = ? AND hour = 7",
            (BASE_DATE,),
        )
        slot_8 = await db.fetchone(
            "SELECT * FROM schedule_slots WHERE character_id = 'char_a' AND local_date = ? AND hour = 8",
            (BASE_DATE,),
        )
        assert slot_7 is not None and slot_8 is not None

        async with db.write_transaction() as conn:
            first_sync = await sync_character_state_from_slot(
                conn, "char_a", slot_7, now_iso="2026-12-06T23:00:00.000000Z"
            )
            transition = await sync_character_state_from_slot(
                conn, "char_a", slot_8, now_iso="2026-12-07T00:00:00.000000Z"
            )

        assert first_sync["new_sleep_state"] == "asleep"
        assert transition["old_sleep_state"] == "asleep"
        assert transition["new_sleep_state"] == "asleep"
        assert transition["woke_up"] is False
    finally:
        await _close_env(env)


@pytest.mark.asyncio
async def test_sync_character_state_and_decay_positive_energy_for_daytime_deep_sleep(
    tmp_path: Path,
) -> None:
    """09:00 深度睡眠 syncs sleep_state='asleep' and recovers energy positively instead of draining to 5."""
    env = await _init_env(tmp_path, seed_second_char=True)
    db: Database = env["db"]
    state_service: StateService = env["state_service"]
    scheduler: BackgroundLifeScheduler = env["scheduler"]

    try:
        t_09_00 = datetime(2026, 12, 7, 9, 0, tzinfo=SH_TZ)
        t_12_00 = datetime(2026, 12, 7, 12, 0, tzinfo=SH_TZ)
        t_15_00 = datetime(2026, 12, 7, 15, 0, tzinfo=SH_TZ)

        # Initialize both characters at low energy=20 and awake at 09:00
        for cid in ("char_a", "char_b"):
            await db.execute_write(
                """
                UPDATE character_states
                SET energy = 20, sleep_state = 'awake', mood_updated_at = ?, updated_at = ?
                WHERE character_id = ?
                """,
                (_utc_iso(t_09_00), _utc_iso(t_09_00), cid),
            )

        await _insert_slot(
            db,
            character_id="char_a",
            local_date=BASE_DATE,
            hour=9,
            room_id="home_char_a_bedroom",
            activity="深度睡眠",
            detail_note="白天拉紧遮光窗帘沉睡",
        )
        await _insert_slot(
            db,
            character_id="char_b",
            local_date=BASE_DATE,
            hour=9,
            room_id="home_living",
            activity="换下睡衣准备吃早饭",
        )

        slot_a = await db.fetchone(
            "SELECT * FROM schedule_slots WHERE character_id = 'char_a' AND local_date = ? AND hour = 9",
            (BASE_DATE,),
        )
        slot_b = await db.fetchone(
            "SELECT * FROM schedule_slots WHERE character_id = 'char_b' AND local_date = ? AND hour = 9",
            (BASE_DATE,),
        )
        assert slot_a is not None and slot_b is not None

        async with db.write_transaction() as conn:
            diff_a = await sync_character_state_from_slot(conn, "char_a", slot_a, now_iso=_utc_iso(t_09_00))
            diff_b = await sync_character_state_from_slot(conn, "char_b", slot_b, now_iso=_utc_iso(t_09_00))

        assert diff_a["sleep_changed"] is True
        assert diff_a["old_sleep_state"] == "awake"
        assert diff_a["new_sleep_state"] == "asleep"
        assert diff_a["woke_up"] is False
        assert diff_b["new_sleep_state"] == "awake"

        # 3h later: asleep recovers +12/h (20 -> 56), awake drains -3/h (20 -> 11)
        updated = await state_service.decay_all_states(now=t_12_00)
        assert updated == 2
        st_a_12 = await state_service.get_state("char_a")
        st_b_12 = await state_service.get_state("char_b")
        assert st_a_12["sleep_state"] == "asleep"
        assert st_a_12["energy"] == 56
        assert st_a_12["energy"] > 20
        assert st_b_12["sleep_state"] == "awake"
        assert st_b_12["energy"] == 11

        # Another 3h of daytime sleep keeps climbing (56 -> 92), never drops to 5
        await state_service.decay_all_states(now=t_15_00)
        st_a_15 = await state_service.get_state("char_a")
        assert st_a_15["energy"] == 92

        # End-to-end verification via BackgroundLifeScheduler.run_tick at 09:02:
        # Step 2 syncs 09:00 深度睡眠 -> asleep BEFORE Step 3 runs decay_all_states.
        t_08_02 = datetime(2026, 12, 7, 8, 2, tzinfo=SH_TZ)
        t_09_02 = datetime(2026, 12, 7, 9, 2, tzinfo=SH_TZ)
        await _seed_24h_schedule(
            db,
            character_id="char_a",
            local_date=BASE_DATE,
            overrides={9: ("home_char_a_bedroom", "深度睡眠", "")},
        )
        await _seed_24h_schedule(
            db,
            character_id="char_b",
            local_date=BASE_DATE,
            overrides={9: ("home_living", "换下睡衣准备吃早饭", "")},
        )
        await db.execute_write(
            """
            UPDATE character_states
            SET energy = 15, sleep_state = 'awake', mood_updated_at = ?, updated_at = ?
            WHERE character_id = 'char_a'
            """,
            (_utc_iso(t_08_02), _utc_iso(t_08_02)),
        )
        tick_res = await scheduler.run_tick(now=t_09_02)
        assert tick_res["state_decayed"] is True
        st_a_tick = await state_service.get_state("char_a")
        assert st_a_tick["sleep_state"] == "asleep"
        assert st_a_tick["energy"] == 27  # 15 + 12 * 1h (positive growth, never drained toward 5)
    finally:
        await _close_env(env)


# ===========================================================================
# 2. Double-Layer Hard Sleep Gate (Including Drowsy, Cross-Hour Race & Awake)
# ===========================================================================


@pytest.mark.asyncio
async def test_sleep_double_gate_blocks_linxi_deep_sleep_at_0902_zero_llm(tmp_path: Path) -> None:
    """[STUB] At 09:02 during 深度睡眠, both ProactiveEngine and BackgroundLifeScheduler block with 0 LLM calls."""
    env = await _init_env(tmp_path)
    db: Database = env["db"]
    engine: ProactiveEngine = env["engine"]
    scheduler: BackgroundLifeScheduler = env["scheduler"]
    stub_llm: _StubLLM = env["stub_llm"]
    ntfy_reqs: list[httpx.Request] = env["ntfy_requests"]

    try:
        t_09_02 = datetime(2026, 12, 7, 9, 2, tzinfo=SH_TZ)
        await _seed_24h_schedule(
            db,
            character_id="char_a",
            local_date=BASE_DATE,
            overrides={9: ("home_char_a_bedroom", "深度睡眠", "拉紧窗帘补眠")},
        )
        # Deliberately keep character_states.sleep_state='awake' (stale state!) to prove Layer 2 slot check works
        await db.execute_write(
            "UPDATE character_states SET sleep_state = 'awake', room_id = 'home_living' WHERE character_id = 'char_a'"
        )
        # Also make Linxi eligible for idle_care (last user chat 5 hours ago)
        await _insert_timeline_msg(
            db,
            character_id="char_a",
            sender_type="user",
            sender_id="user",
            content="早点休息哦",
            created_at=t_09_02 - timedelta(hours=5),
        )

        # (a) ProactiveEngine precheck & evaluate_opportunity block via active_schedule_slot & self-heal sleep_state
        dedupe = build_dedupe_key("daily_slot", "char_a", local_date=BASE_DATE, hour=9)
        pre = await engine.precheck_opportunity(
            character_id="char_a",
            intent="schedule",
            dedupe_key=dedupe,
            now=t_09_02,
        )
        assert pre is not None
        assert pre.allowed is False
        assert pre.gate == "character_asleep"
        assert pre.detail is not None and pre.detail["source"] == "active_schedule_slot"

        res = await engine.evaluate_opportunity(
            character_id="char_a",
            intent="schedule",
            draft="醒了吗？要不要聊两句呀。",
            dedupe_key=dedupe,
            now=t_09_02,
        )
        assert res.allowed is False
        assert res.action == "defer"
        assert res.gate == "character_asleep"
        assert res.reason == "character_asleep"
        assert res.message_id is None
        assert len(stub_llm.calls) == 0
        assert len(ntfy_reqs) == 0

        # Stale character_states.sleep_state should have been self-healed to 'asleep'
        st = await db.fetchone("SELECT sleep_state FROM character_states WHERE character_id = 'char_a'")
        assert st is not None and st["sleep_state"] == "asleep"

        # (b) BackgroundLifeScheduler.run_tick at 09:02 (with room move home_living -> home_char_a_bedroom + idle>4h)
        await db.execute_write(
            "UPDATE character_states SET sleep_state = 'awake', room_id = 'home_living' WHERE character_id = 'char_a'"
        )
        tick_res = await scheduler.run_tick(now=t_09_02)
        assert tick_res["proactive_sent"] == 0
        assert tick_res["proactive"] == []
        assert len(stub_llm.calls) == 0
        assert len(ntfy_reqs) == 0

        pro_msg_cnt = int(
            (await db.fetchone("SELECT COUNT(*) AS cnt FROM timeline_messages WHERE is_proactive = 1"))["cnt"]
        )
        assert pro_msg_cnt == 0
    finally:
        await _close_env(env)


@pytest.mark.asyncio
async def test_drowsy_state_blocked_and_does_not_trigger_judged_drop_cooldown(tmp_path: Path) -> None:
    """[STUB] drowsy blocks proactive triggers with 0 LLM calls and NEVER poisons judged_drop_cooldown."""
    env = await _init_env(tmp_path)
    db: Database = env["db"]
    engine: ProactiveEngine = env["engine"]
    stub_llm: _StubLLM = env["stub_llm"]

    try:
        t_08_30 = datetime(2026, 12, 7, 8, 30, tzinfo=SH_TZ)
        t_08_35 = datetime(2026, 12, 7, 8, 35, tzinfo=SH_TZ)

        await _insert_slot(
            db,
            character_id="char_a",
            local_date=BASE_DATE,
            hour=8,
            start_minute=30,
            duration_minutes=30,
            room_id="home_char_a_bedroom",
            activity="赖床",
        )
        await db.execute_write(
            "UPDATE character_states SET sleep_state = 'drowsy' WHERE character_id = 'char_a'"
        )

        dedupe = build_dedupe_key("daily_slot", "char_a", local_date=BASE_DATE, hour=8)

        # Hit character_drowsy 7 times (> DEFAULT_JUDGED_DROP_DAILY_LIMIT=6) on the SAME dedupe_key
        for idx in range(7):
            blocked = await engine.evaluate_opportunity(
                character_id="char_a",
                intent="schedule",
                draft="唔……还没完全清醒。",
                dedupe_key=dedupe,
                now=t_08_30 + timedelta(seconds=idx * 5),
            )
            assert blocked.allowed is False
            assert blocked.action == "defer"
            assert blocked.gate == "character_drowsy"
            assert blocked.reason == "character_drowsy"
            assert blocked.message_id is None

        assert len(stub_llm.calls) == 0

        # Also check 23:00 睡前护肤 (outside quiet_start=23:30) blocks as character_drowsy
        await _insert_slot(
            db,
            character_id="char_a",
            local_date=BASE_DATE,
            hour=23,
            room_id="home_char_a_bedroom",
            activity="睡前护肤",
        )
        await db.execute_write(
            "UPDATE character_states SET sleep_state = 'awake' WHERE character_id = 'char_a'"
        )
        t_23_05 = datetime(2026, 12, 7, 23, 5, tzinfo=SH_TZ)
        pre_23 = await engine.precheck_opportunity(
            character_id="char_a",
            intent="schedule",
            dedupe_key=build_dedupe_key("daily_slot", "char_a", local_date=BASE_DATE, hour=23),
            now=t_23_05,
        )
        assert pre_23 is not None
        assert pre_23.gate == "character_drowsy"

        # Now character wakes up at 08:35 -> SAME dedupe_key MUST pass (no judged_drop_cooldown / daily cap!)
        await _insert_slot(
            db,
            character_id="char_a",
            local_date=BASE_DATE,
            hour=8,
            start_minute=30,
            duration_minutes=30,
            room_id="home_living",
            activity="起床洗漱",
        )
        await db.execute_write(
            "UPDATE character_states SET sleep_state = 'awake', room_id = 'home_living' WHERE character_id = 'char_a'"
        )

        res_awake = await engine.evaluate_opportunity(
            character_id="char_a",
            intent="schedule",
            draft="刚洗漱完，今天阳光意外地不算刺眼呢。",
            dedupe_key=dedupe,
            now=t_08_35,
        )
        assert res_awake.allowed is True
        assert res_awake.action == "sent"
        assert res_awake.gate == "passed"
        assert res_awake.message_id is not None
        assert len(stub_llm.calls) == 1
    finally:
        await _close_env(env)


@pytest.mark.asyncio
async def test_cross_hour_race_before_stage9_blocks_persist_and_releases_pending_quota(
    tmp_path: Path,
) -> None:
    """[STUB] Crossing into an asleep slot during PersonaJudge aborts before Stage 9 and releases pending quota."""
    observed_pending_in_flight: list[int] = []
    db_holder: dict[str, Database] = {}

    async def _slow_approving_judge(call: dict[str, Any], call_idx: int) -> dict[str, Any]:
        # On the first call (14:59:59.75), verify pending reservation exists in DB and sleep across 15:00:00
        if call_idx == 1:
            row = await db_holder["db"].fetchone(
                "SELECT COUNT(*) AS cnt FROM proactive_records WHERE status = 'pending'"
            )
            observed_pending_in_flight.append(int(row["cnt"]))
            await asyncio.sleep(0.35)
        return {"decision": "send", "score": 92, "reason": "自然贴合人设"}

    env = await _init_env(
        tmp_path,
        llm_handler=_slow_approving_judge,
        proactive_cfg={"daily_limit_per_char": 1, "unanswered_pause_after": 3, "cooldown_minutes": 0},
    )
    db: Database = env["db"]
    db_holder["db"] = db
    engine: ProactiveEngine = env["engine"]
    ntfy_reqs: list[httpx.Request] = env["ntfy_requests"]

    try:
        await _insert_slot(
            db,
            character_id="char_a",
            local_date=BASE_DATE,
            hour=14,
            room_id="home_living",
            activity="在客厅翻看画册",
        )
        await _insert_slot(
            db,
            character_id="char_a",
            local_date=BASE_DATE,
            hour=15,
            room_id="home_char_a_bedroom",
            activity="午睡补眠",
        )
        await _insert_slot(
            db,
            character_id="char_a",
            local_date=BASE_DATE,
            hour=16,
            room_id="home_living",
            activity="醒来泡热茶",
        )
        await db.execute_write(
            "UPDATE character_states SET sleep_state = 'awake', room_id = 'home_living' WHERE character_id = 'char_a'"
        )

        # Start 250ms before 15:00:00; judge sleeps 350ms -> Stage 9 re-check sees 15:00 午睡补眠 (asleep)
        t_14_59_59 = datetime(2026, 12, 7, 14, 59, 59, 750_000, tzinfo=SH_TZ)
        dedupe = build_dedupe_key("daily_slot", "char_a", local_date=BASE_DATE, hour=14)
        res_race = await engine.evaluate_opportunity(
            character_id="char_a",
            intent="schedule",
            draft="画册里翻到一张很有意思的构图，晚点拿给你看。",
            dedupe_key=dedupe,
            now=t_14_59_59,
        )

        assert observed_pending_in_flight == [1]
        assert res_race.allowed is False
        assert res_race.action == "defer"
        assert res_race.gate == "character_asleep"
        assert res_race.reason == "character_asleep"
        assert res_race.detail is not None and res_race.detail["stage"] == "pre_stage9"
        assert res_race.message_id is None
        assert res_race.record_id is not None

        # Must NOT write to timeline_messages or push via ntfy
        tl_cnt = int((await db.fetchone("SELECT COUNT(*) AS cnt FROM timeline_messages"))["cnt"])
        assert tl_cnt == 0
        assert len(ntfy_reqs) == 0

        # Pending slot must be released (0 pending rows remaining)
        pending_cnt = int(
            (await db.fetchone("SELECT COUNT(*) AS cnt FROM proactive_records WHERE status = 'pending'"))["cnt"]
        )
        assert pending_cnt == 0
        rec = await db.fetchone(
            "SELECT status, message_id, error_text FROM proactive_records WHERE id = ?",
            (res_race.record_id,),
        )
        assert rec is not None
        assert rec["status"] == "judged_drop"
        assert rec["message_id"] is None
        assert rec["error_text"] == "character_asleep"

        # Stale character_states.sleep_state should have been synced to 'asleep'
        st_asleep = await db.fetchone("SELECT sleep_state FROM character_states WHERE character_id = 'char_a'")
        assert st_asleep is not None and st_asleep["sleep_state"] == "asleep"

        # Quota & dedupe release proof: daily_limit_per_char=1, switch to awake at 16:05 and retry SAME dedupe_key
        await db.execute_write(
            "UPDATE character_states SET sleep_state = 'awake', room_id = 'home_living' WHERE character_id = 'char_a'"
        )
        t_16_05 = datetime(2026, 12, 7, 16, 5, tzinfo=SH_TZ)
        res_after = await engine.evaluate_opportunity(
            character_id="char_a",
            intent="schedule",
            draft="准备泡壶热茶，下午的光线真舒服。",
            dedupe_key=dedupe,
            now=t_16_05,
        )
        assert res_after.allowed is True
        assert res_after.action == "sent"
        assert res_after.gate == "passed"
        assert res_after.message_id is not None
        tl_cnt_after = int((await db.fetchone("SELECT COUNT(*) AS cnt FROM timeline_messages"))["cnt"])
        assert tl_cnt_after == 1
    finally:
        await _close_env(env)


@pytest.mark.asyncio
async def test_awake_activity_passes_sleep_gate_normally(tmp_path: Path) -> None:
    """[STUB] Reverse case: awake schedule activities pass sleep gates in both engine and scheduler."""

    def _draft_and_judge(call: dict[str, Any], _n: int) -> Any:
        if call["purpose"] == "persona_judge":
            return {"decision": "send", "score": 88, "reason": "清醒状态下自然问候"}
        return "刚在窗边摊开速写本，今天光线不错，你忙完了吗？"

    env = await _init_env(tmp_path, llm_handler=_draft_and_judge)
    db: Database = env["db"]
    engine: ProactiveEngine = env["engine"]
    scheduler: BackgroundLifeScheduler = env["scheduler"]
    ntfy_reqs: list[httpx.Request] = env["ntfy_requests"]

    try:
        t_09_02 = datetime(2026, 12, 7, 9, 2, tzinfo=SH_TZ)
        await _seed_24h_schedule(
            db,
            character_id="char_a",
            local_date=BASE_DATE,
            overrides={
                9: ("home_living", "换下睡衣准备吃早饭", ""),
                10: ("cafe_window", "喝手冲咖啡画草图", ""),
            },
        )
        await db.execute_write(
            "UPDATE character_states SET sleep_state = 'awake', room_id = 'home_living' WHERE character_id = 'char_a'"
        )

        # Direct ProactiveEngine pass-through at 09:02
        dedupe_9 = build_dedupe_key("daily_slot", "char_a", local_date=BASE_DATE, hour=9)
        assert (
            await engine.precheck_opportunity(
                character_id="char_a", intent="schedule", dedupe_key=dedupe_9, now=t_09_02
            )
            is None
        )
        res_9 = await engine.evaluate_opportunity(
            character_id="char_a",
            intent="schedule",
            draft="刚换好衣服准备吃早饭，你今天起得早吗？",
            dedupe_key=dedupe_9,
            now=t_09_02,
        )
        assert res_9.allowed is True
        assert res_9.action == "sent"
        assert res_9.gate == "passed"
        assert res_9.message_id is not None

        # User replies so backoff/unanswered resets, then scheduler.run_tick triggers awake schedule move at 10:05
        await engine.on_user_message_arrived("char_a", "刚起不久呢", now=t_09_02 + timedelta(minutes=10))
        t_10_05 = datetime(2026, 12, 7, 10, 5, tzinfo=SH_TZ)
        await save_proactive_config(db, env["secrets"], {"base_interval_minutes": 30})
        tick_res = await scheduler.run_tick(now=t_10_05)
        assert tick_res["proactive_sent"] == 1
        assert len(ntfy_reqs) == 2
    finally:
        await _close_env(env)


# ===========================================================================
# 3. `status='failed'` Anti-Spam Gate Enforcement & Empty `ntfy_topic` Fix
# ===========================================================================


@pytest.mark.asyncio
async def test_dispatcher_empty_ntfy_topic_with_persisted_message_marks_dispatched_in_app_only(
    tmp_path: Path,
) -> None:
    """[STUB] Empty ntfy_topic with persisted message_id yields status='dispatched', channel='in_app_only'."""
    env = await _init_env(
        tmp_path,
        proactive_cfg={
            "ntfy_enabled": True,
            "ntfy_url": "http://127.0.0.1:8415",
            "ntfy_topic": "",
        },
    )
    db: Database = env["db"]
    dispatcher: PushDispatcher = env["dispatcher"]
    engine: ProactiveEngine = env["engine"]
    ntfy_reqs: list[httpx.Request] = env["ntfy_requests"]

    try:
        t_14_00 = datetime(2026, 12, 7, 14, 0, tzinfo=SH_TZ)

        # (a) Direct PushDispatcher.dispatch with already-persisted timeline message_id
        msg_id = await _insert_timeline_msg(
            db,
            character_id="char_a",
            sender_type="character",
            sender_id="char_a",
            content="桌上的冰红茶刚冰好，顺手发消息叫你一声。",
            created_at=t_14_00,
            is_proactive=True,
        )
        rec_id = await _insert_proactive_record(
            db,
            character_id="char_a",
            intent="life",
            dedupe_key="in_app_only:direct:1",
            status="pending",
            created_at=t_14_00,
            message_id=msg_id,
            delivery_channel=None,
        )
        push_res = await dispatcher.dispatch(
            record_id=rec_id,
            character_id="char_a",
            character_name="林汐",
            message_id=msg_id,
            content="桌上的冰红茶刚冰好，顺手发消息叫你一声。",
            intent="life",
        )
        assert push_res.ok is True
        assert push_res.status == "dispatched"
        assert push_res.delivery_channel == "in_app_only"
        assert push_res.error is None
        assert push_res.note is not None and "ntfy_topic_empty" in push_res.note
        assert len(ntfy_reqs) == 0

        row = await db.fetchone(
            "SELECT status, delivery_channel, message_id FROM proactive_records WHERE id = ?",
            (rec_id,),
        )
        assert row is not None
        assert row["status"] == "dispatched"
        assert row["delivery_channel"] == "in_app_only"
        assert int(row["message_id"]) == msg_id

        # (b) End-to-end ProactiveEngine.evaluate_opportunity with ntfy_enabled=True, ntfy_topic=""
        await engine.on_user_message_arrived("char_a", "收到啦", now=t_14_00 + timedelta(minutes=5))
        t_17_00 = datetime(2026, 12, 7, 17, 0, tzinfo=SH_TZ)
        eval_res = await engine.evaluate_opportunity(
            character_id="char_a",
            intent="life",
            draft="傍晚天色变成橘粉色了，挺好看的。",
            dedupe_key="in_app_only:e2e:2",
            now=t_17_00,
        )
        assert eval_res.allowed is True
        assert eval_res.action == "sent"
        assert eval_res.message_id is not None
        assert eval_res.push_result is not None
        assert eval_res.push_result.status == "dispatched"
        assert eval_res.push_result.delivery_channel == "in_app_only"
        assert len(ntfy_reqs) == 0

        # (c) Contrast: send_test_push has message_id=None -> empty ntfy_topic still fails explicitly
        test_push_res = await dispatcher.send_test_push(character_id="char_a", text="测试空 topic")
        assert test_push_res.ok is False
        assert test_push_res.status == "failed"
        assert test_push_res.record_id is not None
        tp_row = await db.fetchone(
            "SELECT status, message_id FROM proactive_records WHERE id = ?",
            (test_push_res.record_id,),
        )
        assert tp_row is not None
        assert tp_row["status"] == "failed"
        assert tp_row["message_id"] is None
    finally:
        await _close_env(env)


@pytest.mark.asyncio
async def test_legacy_failed_records_with_message_id_enforced_by_all_four_antispam_gates(
    tmp_path: Path,
) -> None:
    """[STUB] Pre-seeded status='failed' AND message_id IS NOT NULL (14:29/15:00/15:30 spam) blocks all 4 gates."""

    async def _seed_failed_persisted_spam(
        db: Database,
        times_and_keys: list[tuple[datetime, str, str]],
    ) -> None:
        for dt, dedupe_key, text in times_and_keys:
            mid = await _insert_timeline_msg(
                db,
                character_id="char_a",
                sender_type="character",
                sender_id="char_a",
                content=text,
                created_at=dt,
                is_proactive=True,
            )
            await _insert_proactive_record(
                db,
                character_id="char_a",
                intent="schedule",
                dedupe_key=dedupe_key,
                status="failed",
                created_at=dt,
                message_id=mid,
                delivery_channel="ntfy",
                error_text="ntfy_topic 未配置或格式非法",
            )

    t_12_00 = datetime(2026, 12, 7, 12, 0, tzinfo=SH_TZ)
    t_14_29 = datetime(2026, 12, 7, 14, 29, tzinfo=SH_TZ)
    t_15_00 = datetime(2026, 12, 7, 15, 0, tzinfo=SH_TZ)
    t_15_30 = datetime(2026, 12, 7, 15, 30, tzinfo=SH_TZ)
    t_16_00 = datetime(2026, 12, 7, 16, 0, tzinfo=SH_TZ)

    # --- Gate 7a: dedupe ---
    env_7a = await _init_env(
        tmp_path / "gate_7a",
        proactive_cfg={"daily_limit_per_char": 10, "unanswered_pause_after": 10, "cooldown_minutes": 0},
    )
    try:
        db = env_7a["db"]
        engine: ProactiveEngine = env_7a["engine"]
        dedupe_14 = build_dedupe_key("daily_slot", "char_a", local_date=BASE_DATE, hour=14)
        await _seed_failed_persisted_spam(db, [(t_14_29, dedupe_14, "我倒了杯番茄汁，你要不要喝？")])

        pre_7a = await engine.precheck_opportunity(
            character_id="char_a", intent="schedule", dedupe_key=dedupe_14, now=t_15_00
        )
        assert pre_7a is not None and pre_7a.gate == "dedupe"
        res_7a = await engine.evaluate_opportunity(
            character_id="char_a",
            intent="schedule",
            draft="番茄汁还冰着呢。",
            dedupe_key=dedupe_14,
            now=t_15_00,
        )
        assert res_7a.allowed is False
        assert res_7a.action == "blocked"
        assert res_7a.gate == "dedupe"
        assert res_7a.reason == "duplicate_dedupe_key"
        assert res_7a.detail is not None and res_7a.detail["existing_status"] == "failed"
        assert len(env_7a["stub_llm"].calls) == 0
        assert int((await db.fetchone("SELECT COUNT(*) AS cnt FROM timeline_messages"))["cnt"]) == 1
    finally:
        await _close_env(env_7a)

    # --- Gate 6: daily_quota ---
    env_6 = await _init_env(
        tmp_path / "gate_6",
        proactive_cfg={"daily_limit_per_char": 3, "unanswered_pause_after": 10, "cooldown_minutes": 0},
    )
    try:
        db = env_6["db"]
        engine = env_6["engine"]
        await _seed_failed_persisted_spam(
            db,
            [
                (t_14_29, "daily_slot:char_a:2026-12-07:14", "14:29 番茄汁第一条"),
                (t_15_00, "daily_slot:char_a:2026-12-07:15", "15:00 番茄汁第二条"),
                (t_15_30, "daily_slot:char_a:2026-12-07:15b", "15:30 番茄汁第三条"),
            ],
        )
        new_key = "daily_slot:char_a:2026-12-07:16"
        pre_6 = await engine.precheck_opportunity(
            character_id="char_a", intent="schedule", dedupe_key=new_key, now=t_16_00
        )
        assert pre_6 is not None and pre_6.gate == "daily_quota"
        res_6 = await engine.evaluate_opportunity(
            character_id="char_a",
            intent="schedule",
            draft="又想起冰箱里的番茄汁了。",
            dedupe_key=new_key,
            now=t_16_00,
        )
        assert res_6.allowed is False
        assert res_6.action == "blocked"
        assert res_6.gate == "daily_quota"
        assert res_6.reason == "daily_quota_exceeded"
        assert res_6.detail is not None and res_6.detail["used_24h"] == 3
        assert len(env_6["stub_llm"].calls) == 0
        assert int((await db.fetchone("SELECT COUNT(*) AS cnt FROM timeline_messages"))["cnt"]) == 3
    finally:
        await _close_env(env_6)

    # --- Gate 5: unanswered_circuit_breaker ---
    env_5 = await _init_env(
        tmp_path / "gate_5",
        proactive_cfg={"daily_limit_per_char": 10, "unanswered_pause_after": 2, "cooldown_minutes": 0},
    )
    try:
        db = env_5["db"]
        engine = env_5["engine"]
        await _insert_timeline_msg(
            db,
            character_id="char_a",
            sender_type="user",
            sender_id="user",
            content="中午我先忙一会儿",
            created_at=t_12_00,
        )
        await _seed_failed_persisted_spam(
            db,
            [
                (t_14_29, "daily_slot:char_a:2026-12-07:14", "14:29 番茄汁第一条"),
                (t_15_00, "daily_slot:char_a:2026-12-07:15", "15:00 番茄汁第二条"),
            ],
        )
        new_key = "daily_slot:char_a:2026-12-07:15b"
        pre_5 = await engine.precheck_opportunity(
            character_id="char_a", intent="schedule", dedupe_key=new_key, now=t_15_30
        )
        assert pre_5 is not None and pre_5.gate == "unanswered_circuit_breaker"
        res_5 = await engine.evaluate_opportunity(
            character_id="char_a",
            intent="schedule",
            draft="15:30 再发一次番茄汁？",
            dedupe_key=new_key,
            now=t_15_30,
        )
        assert res_5.allowed is False
        assert res_5.action == "blocked"
        assert res_5.gate == "unanswered_circuit_breaker"
        assert res_5.reason == "unanswered_circuit_breaker"
        assert res_5.detail is not None and res_5.detail["unanswered_count"] == 2
        assert len(env_5["stub_llm"].calls) == 0
        assert int((await db.fetchone("SELECT COUNT(*) AS cnt FROM timeline_messages"))["cnt"]) == 3
    finally:
        await _close_env(env_5)

    # --- Gate 6b: backoff_pacing (cooldown) ---
    env_6b = await _init_env(
        tmp_path / "gate_6b",
        proactive_cfg={
            "daily_limit_per_char": 10,
            "unanswered_pause_after": 5,
            "cooldown_minutes": 0,
            "base_interval_minutes": 120,
            "intensity": "balanced",
        },
    )
    try:
        db = env_6b["db"]
        engine = env_6b["engine"]
        await _insert_timeline_msg(
            db,
            character_id="char_a",
            sender_type="user",
            sender_id="user",
            content="中午我先忙一会儿",
            created_at=t_12_00,
        )
        await _seed_failed_persisted_spam(
            db,
            [(t_14_29, "daily_slot:char_a:2026-12-07:14", "14:29 番茄汁第一条")],
        )
        new_key = "daily_slot:char_a:2026-12-07:15"
        pre_6b = await engine.precheck_opportunity(
            character_id="char_a", intent="schedule", dedupe_key=new_key, now=t_15_00
        )
        assert pre_6b is not None and pre_6b.gate == "backoff_pacing"
        res_6b = await engine.evaluate_opportunity(
            character_id="char_a",
            intent="schedule",
            draft="才过半小时又想发消息。",
            dedupe_key=new_key,
            now=t_15_00,
        )
        assert res_6b.allowed is False
        assert res_6b.action == "defer"
        assert res_6b.gate == "backoff_pacing"
        assert res_6b.reason == "backoff_interval_not_elapsed"
        assert res_6b.defer_until is not None
        assert res_6b.detail is not None and res_6b.detail["unanswered_count"] == 1
        assert len(env_6b["stub_llm"].calls) == 0
        assert int((await db.fetchone("SELECT COUNT(*) AS cnt FROM timeline_messages"))["cnt"]) == 2
    finally:
        await _close_env(env_6b)


@pytest.mark.asyncio
async def test_failed_records_without_message_id_do_not_consume_quota_or_gates(tmp_path: Path) -> None:
    """[STUB] Reverse case: status='failed' AND message_id IS NULL never occupies quota, dedupe, or backoff."""
    env = await _init_env(
        tmp_path,
        proactive_cfg={
            "daily_limit_per_char": 1,
            "unanswered_pause_after": 1,
            "cooldown_minutes": 0,
            "base_interval_minutes": 120,
            "ntfy_enabled": True,
            "ntfy_topic": "",
        },
    )
    db: Database = env["db"]
    dispatcher: PushDispatcher = env["dispatcher"]
    engine: ProactiveEngine = env["engine"]

    try:
        t_15_00 = datetime(2026, 12, 7, 15, 0, tzinfo=SH_TZ)
        target_dedupe = "daily_slot:char_a:2026-12-07:15"

        # 1. Two real failed test pushes (status='failed', message_id IS NULL)
        tp1 = await dispatcher.send_test_push(character_id="char_a", text="测试推送 1")
        tp2 = await dispatcher.send_test_push(character_id="char_a", text="测试推送 2")
        assert tp1.status == "failed" and tp2.status == "failed"

        # 2. Also a non-test_push failed record with message_id=NULL & the exact same dedupe_key 10m ago
        await _insert_proactive_record(
            db,
            character_id="char_a",
            intent="schedule",
            dedupe_key=target_dedupe,
            status="failed",
            created_at=t_15_00 - timedelta(minutes=10),
            message_id=None,
            delivery_channel="ntfy",
            error_text="simulated_pre_persist_push_failure",
        )

        # Configure valid ntfy_topic and evaluate with strictest limits (daily_limit=1, unanswered_pause=1)
        await save_proactive_config(db, env["secrets"], {"ntfy_topic": "rp_town_track_a_topic"})

        pre = await engine.precheck_opportunity(
            character_id="char_a",
            intent="schedule",
            dedupe_key=target_dedupe,
            respect_interval_pacing=True,
            now=t_15_00,
        )
        assert pre is None

        res = await engine.evaluate_opportunity(
            character_id="char_a",
            intent="schedule",
            draft="下午整理完颜料了，窗外风挺舒服的。",
            dedupe_key=target_dedupe,
            respect_interval_pacing=True,
            now=t_15_00,
        )
        assert res.allowed is True
        assert res.action == "sent"
        assert res.gate == "passed"
        assert res.message_id is not None
    finally:
        await _close_env(env)


# ===========================================================================
# 4. Anti-Repetition, `[SKIP]` Directive, and PersonaJudge Upgraded Context
# ===========================================================================


@pytest.mark.asyncio
async def test_load_recent_chat_snippet_labels_unanswered_proactive_and_injects_antirepeat_prompt(
    tmp_path: Path,
) -> None:
    """[STUB] _load_recent_chat_snippet distinctly labels unanswered proactive messages and feeds draft prompt."""

    def _draft_handler(_call: dict[str, Any], _n: int) -> str:
        return "换个话题，晚点一起看场老电影吗？"

    env = await _init_env(tmp_path, llm_handler=_draft_handler)
    db: Database = env["db"]
    scheduler: BackgroundLifeScheduler = env["scheduler"]
    stub_llm: _StubLLM = env["stub_llm"]

    try:
        t0 = datetime(2026, 12, 7, 10, 0, tzinfo=SH_TZ)

        # 1. Earlier proactive msg BEFORE user reply -> answered
        await _insert_timeline_msg(
            db,
            character_id="char_a",
            sender_type="character",
            sender_id="char_a",
            content="早上窗外起雾了，空气凉凉的。",
            created_at=t0,
            is_proactive=True,
        )
        # 2. User reply
        await _insert_timeline_msg(
            db,
            character_id="char_a",
            sender_type="user",
            sender_id="user",
            content="早呀，刚泡好咖啡。",
            created_at=t0 + timedelta(minutes=20),
            is_proactive=False,
        )
        # 3. Normal character reply
        await _insert_timeline_msg(
            db,
            character_id="char_a",
            sender_type="character",
            sender_id="char_a",
            content="那记得加点牛奶。",
            created_at=t0 + timedelta(minutes=22),
            is_proactive=False,
        )
        # 4. Unanswered proactive msg AFTER last user reply
        await _insert_timeline_msg(
            db,
            character_id="char_a",
            sender_type="character",
            sender_id="char_a",
            content="刚调了一杯冰镇番茄汁，要不要来尝一口？",
            created_at=t0 + timedelta(hours=3),
            is_proactive=True,
        )
        # 5. Recalled proactive msg (must be excluded)
        await _insert_timeline_msg(
            db,
            character_id="char_a",
            sender_type="character",
            sender_id="char_a",
            content="已撤回的消息绝不能出现",
            created_at=t0 + timedelta(hours=3, minutes=5),
            is_proactive=True,
            recalled_at=_utc_iso(t0 + timedelta(hours=3, minutes=6)),
        )
        # 6. Backstage msg (must be excluded)
        await _insert_timeline_msg(
            db,
            character_id="char_a",
            sender_type="character",
            sender_id="char_a",
            content="后台小剧场内容绝不能混入私信语境",
            created_at=t0 + timedelta(hours=3, minutes=10),
            is_proactive=False,
            channel="backstage",
            room_key="backstage:home_living",
        )

        snippet = await scheduler._load_recent_chat_snippet("char_a", "林汐", limit=5)
        lines = snippet.splitlines()
        assert lines == [
            "[你之前主动发过] 林汐：早上窗外起雾了，空气凉凉的。",
            "用户：早呀，刚泡好咖啡。",
            "林汐：那记得加点牛奶。",
            "[你之前主动发过·对方尚未回复] 林汐：刚调了一杯冰镇番茄汁，要不要来尝一口？",
        ]
        assert "已撤回的消息" not in snippet
        assert "后台小剧场内容" not in snippet

        # Verify _draft_proactive_message passes the unanswered label & anti-repeat warning to the LLM
        draft = await scheduler._draft_proactive_message(
            char_info={"id": "char_a", "name": "林汐", "short_bio": "插画师", "persona_text": ""},
            intent="schedule",
            natural_room="客厅",
            activity_text="整理画册",
            weather_text="晴朗微风",
            context_summary="刚来到客厅，计划整理画册",
            has_execution_receipt=False,
            local_dt=datetime(2026, 12, 7, 15, 0, tzinfo=SH_TZ),
            sleep_state="awake",
        )
        assert draft == "换个话题，晚点一起看场老电影吗？"
        assert len(stub_llm.calls) == 1
        draft_user_prompt = stub_llm.calls[0]["messages"][0]["content"]
        draft_sys_prompt = stub_llm.calls[0]["system_prompt"]
        assert "[你之前主动发过·对方尚未回复] 林汐：刚调了一杯冰镇番茄汁" in draft_user_prompt
        assert "严禁复读其中提过的物品、话题或梗" in draft_user_prompt
        assert "[SKIP]" in draft_sys_prompt
    finally:
        await _close_env(env)


@pytest.mark.parametrize(
    ("raw_text", "expected"),
    [
        ("[SKIP]", True),
        ("  [skip]  ", True),
        ('"[SKIP]"', True),
        ("「[SKIP]」", True),
        ("```text\n[SKIP]\n```", True),
        ("[SKIP]：刚才已经发过类似话题", True),
        ("SKIP", True),
        ("要不要出来吹吹风呀？", False),
        ("", False),
    ],
)
def test_is_proactive_skip_draft_variants(raw_text: str, expected: bool) -> None:
    """Verify [SKIP] directive parsing across quotes, fences, casing, and trailing reasons."""
    assert is_proactive_skip_draft(raw_text) is expected


@pytest.mark.asyncio
async def test_proactive_draft_skip_aborts_without_persisting_or_judging(tmp_path: Path) -> None:
    """[STUB] When draft outputs [SKIP], both scheduler and engine abort cleanly with zero DB writes."""

    def _skip_draft_handler(call: dict[str, Any], _n: int) -> Any:
        if call["purpose"] in ("utility_default", "backstage"):
            return "[SKIP]"
        raise AssertionError(f"Unexpected LLM purpose after [SKIP]: {call['purpose']}")

    env = await _init_env(tmp_path, llm_handler=_skip_draft_handler)
    db: Database = env["db"]
    engine: ProactiveEngine = env["engine"]
    scheduler: BackgroundLifeScheduler = env["scheduler"]
    stub_llm: _StubLLM = env["stub_llm"]
    ntfy_reqs: list[httpx.Request] = env["ntfy_requests"]

    try:
        t_15_00 = datetime(2026, 12, 7, 15, 0, tzinfo=SH_TZ)
        await _seed_24h_schedule(
            db,
            character_id="char_a",
            local_date=BASE_DATE,
            overrides={15: ("home_living", "在客厅画插画", "")},
        )
        # Start in bedroom so run_tick detects a room switch to home_living and triggers dynamic draft
        await db.execute_write(
            "UPDATE character_states SET sleep_state = 'awake', room_id = 'home_char_a_bedroom' WHERE character_id = 'char_a'"
        )

        # (a) Scheduler flow: LLM returns [SKIP] on utility_default -> stops immediately without backstage fallback or judge
        tick_res = await scheduler.run_tick(now=t_15_00)
        assert tick_res["proactive_sent"] == 0
        assert len(tick_res["proactive"]) == 1
        assert tick_res["proactive"][0]["allowed"] is False
        assert tick_res["proactive"][0]["action"] == "blocked"
        assert tick_res["proactive"][0]["reason"] == "draft_skipped_by_llm"
        assert tick_res["proactive"][0]["gate"] == "dynamic_draft"

        assert len(stub_llm.calls) == 1
        assert stub_llm.calls[0]["purpose"] == "utility_default"
        assert len(ntfy_reqs) == 0

        # Zero timeline_messages and zero proactive_records persisted
        assert int((await db.fetchone("SELECT COUNT(*) AS cnt FROM timeline_messages"))["cnt"]) == 0
        assert int((await db.fetchone("SELECT COUNT(*) AS cnt FROM proactive_records"))["cnt"]) == 0

        # (b) Direct ProactiveEngine.evaluate_opportunity with draft="[SKIP]" & "[SKIP]：刚发过"
        for skip_text in (PROACTIVE_DRAFT_SKIP_TOKEN, "[SKIP]：刚发过番茄汁不再重复"):
            res = await engine.evaluate_opportunity(
                ProactiveOpportunity(
                    character_id="char_a",
                    intent="schedule",
                    draft=skip_text,
                    dedupe_key=build_dedupe_key("daily_slot", "char_a", local_date=BASE_DATE, hour=15),
                ),
                now=t_15_00,
            )
            assert res.allowed is False
            assert res.action == "blocked"
            assert res.reason == "draft_skipped_by_llm"
            assert res.gate == "dynamic_draft"
            assert res.record_id is None
            assert res.message_id is None

        # Still zero extra LLM calls, zero timeline messages, zero proactive_records
        assert len(stub_llm.calls) == 1
        assert int((await db.fetchone("SELECT COUNT(*) AS cnt FROM timeline_messages"))["cnt"]) == 0
        assert int((await db.fetchone("SELECT COUNT(*) AS cnt FROM proactive_records"))["cnt"]) == 0
    finally:
        await _close_env(env)


@pytest.mark.asyncio
async def test_persona_judge_prompt_contains_local_time_sleep_state_schedule_and_recent_proactive(
    tmp_path: Path,
) -> None:
    """[STUB] Verify PersonaJudge wire prompt carries local time, sleep_state, schedule, and recent proactive msgs."""
    env = await _init_env(
        tmp_path,
        proactive_cfg={
            "daily_limit_per_char": 5,
            "unanswered_pause_after": 3,
            "cooldown_minutes": 0,
            "base_interval_minutes": 60,
        },
    )
    db: Database = env["db"]
    judge: PersonaJudge = env["judge"]
    engine: ProactiveEngine = env["engine"]
    stub_llm: _StubLLM = env["stub_llm"]

    try:
        # (a) Direct PersonaJudge.evaluate prompt inspection
        verdict = await judge.evaluate(
            character_id="char_a",
            character_name="林汐",
            draft="窗外起风了，画完这页想出去透透气。",
            intent="schedule",
            short_bio="傲娇吸血鬼插画师",
            persona_excerpt="嘴硬心软，爱画插画。",
            context_summary="所在房间：客厅",
            has_execution_receipt=False,
            local_time_text="2026-12-07 14:35",
            sleep_state="awake",
            current_schedule_activity="14:00 整理速写本（窗边喝冰红茶）",
            recent_proactive_messages=[
                "[12-07 14:10] [对方尚未回复] 刚冰好一杯番茄汁，你要喝吗？",
            ],
        )
        assert verdict.allow is True
        assert len(stub_llm.calls) == 1
        direct_call = stub_llm.calls[0]
        direct_sys = direct_call["system_prompt"]
        direct_user = direct_call["messages"][0]["content"]

        assert "睡眠硬规则" in direct_sys
        assert "asleep" in direct_sys and "drowsy" in direct_sys
        assert "反复读硬规则" in direct_sys

        assert "当前本地时间：2026-12-07 14:35" in direct_user
        assert "角色作息状态（sleep_state）：awake" in direct_user
        assert "当前日程活动：14:00 整理速写本（窗边喝冰红茶）" in direct_user
        assert "最近已发主动消息摘要：" in direct_user
        assert "[12-07 14:10] [对方尚未回复] 刚冰好一杯番茄汁，你要喝吗？" in direct_user
        assert direct_call["manifest"]["local_time"] == "2026-12-07 14:35"
        assert direct_call["manifest"]["sleep_state"] == "awake"
        assert direct_call["manifest"]["recent_proactive_count"] == 1

        # (b) Real end-to-end ProactiveEngine -> PersonaJudge loading DB schedule_slots + state + timeline history
        t_11_00 = datetime(2026, 12, 7, 11, 0, tzinfo=SH_TZ)
        t_12_00 = datetime(2026, 12, 7, 12, 0, tzinfo=SH_TZ)
        t_13_30 = datetime(2026, 12, 7, 13, 30, tzinfo=SH_TZ)
        t_16_15 = datetime(2026, 12, 7, 16, 15, tzinfo=SH_TZ)

        await _insert_slot(
            db,
            character_id="char_a",
            local_date=BASE_DATE,
            hour=16,
            room_id="home_living",
            activity="整理水彩画稿",
            detail_note="顺便挑今晚要用的颜料",
        )
        await db.execute_write(
            "UPDATE character_states SET sleep_state = 'awake', room_id = 'home_living', energy = 68 WHERE character_id = 'char_a'"
        )

        m1 = await _insert_timeline_msg(
            db,
            character_id="char_a",
            sender_type="character",
            sender_id="char_a",
            content="早上泡了伯爵茶，香喷喷的。",
            created_at=t_11_00,
            is_proactive=True,
        )
        await _insert_proactive_record(
            db,
            character_id="char_a",
            intent="greeting",
            dedupe_key="greeting:char_a:2026-12-07:morning",
            status="dispatched",
            created_at=t_11_00,
            message_id=m1,
        )
        await _insert_timeline_msg(
            db,
            character_id="char_a",
            sender_type="user",
            sender_id="user",
            content="闻着就不错呀",
            created_at=t_12_00,
            is_proactive=False,
        )
        m2 = await _insert_timeline_msg(
            db,
            character_id="char_a",
            sender_type="character",
            sender_id="char_a",
            content="冰箱里还剩半杯番茄汁。",
            created_at=t_13_30,
            is_proactive=True,
        )
        await _insert_proactive_record(
            db,
            character_id="char_a",
            intent="schedule",
            dedupe_key="daily_slot:char_a:2026-12-07:13",
            status="dispatched",
            created_at=t_13_30,
            message_id=m2,
        )

        # Elapsed from 13:30 to 16:15 is 165 min > ~85.26 min required (base=60, unanswered=1, hour=16)
        res = await engine.evaluate_opportunity(
            character_id="char_a",
            intent="schedule",
            draft="画稿线稿差不多理顺了，晚点想让你帮我挑个配色。",
            dedupe_key="daily_slot:char_a:2026-12-07:16",
            now=t_16_15,
        )
        assert res.allowed is True
        assert res.action == "sent"
        assert len(stub_llm.calls) == 2

        e2e_call = stub_llm.calls[1]
        assert e2e_call["purpose"] == "persona_judge"
        e2e_user = e2e_call["messages"][0]["content"]
        assert "当前本地时间：2026-12-07 16:15" in e2e_user
        assert "角色作息状态（sleep_state）：awake" in e2e_user
        assert "当前日程活动：16:00 整理水彩画稿（顺便挑今晚要用的颜料）" in e2e_user
        assert "[12-07 11:00] [对方已回复] 早上泡了伯爵茶，香喷喷的。" in e2e_user
        assert "[12-07 13:30] [对方尚未回复] 冰箱里还剩半杯番茄汁。" in e2e_user
        assert "68" not in e2e_user
    finally:
        await _close_env(env)


@pytest.mark.asyncio
async def test_p1_3_pre_blocked_audit_sleep_self_heal_and_empty_draft_race_no_cooldown_lock(
    tmp_path: Path,
) -> None:
    """[P1-3 + Wave 1 race guard]
    1. BackgroundLifeScheduler._run_proactive_hooks Phase 1 pre_blocked invokes evaluate_opportunity(draft='')
       so pre-gate audit rows (proactive_records) and stale character_states.sleep_state self-healing are preserved,
       while keeping batch decision & draft LLM at 0 calls.
    2. judged_drop_cooldown pre_blocked writes 0 extra proactive_records rows (no DB bloat).
    3. If a transient gate (e.g. recent_chat_cooldown) expires in the 1ms window between precheck and
       evaluate_opportunity(draft=''), engine returns gate='empty_precheck_draft' with record_id=None,
       0 PersonaJudge calls, and NEVER locks the 6h judged_drop_cooldown.
    """
    env = await _init_env(
        tmp_path,
        proactive_cfg={
            "enabled": True,
            "quiet_start": "23:30",
            "quiet_end": "08:00",
            "cooldown_minutes": 10,
            "daily_limit_per_char": 6,
            "unanswered_pause_after": 4,
            "base_interval_minutes": 30,
        },
    )
    db: Database = env["db"]
    engine: ProactiveEngine = env["engine"]
    scheduler: BackgroundLifeScheduler = env["scheduler"]
    stub_llm: _StubLLM = env["stub_llm"]

    class _FailIfCalledDecisionClient:
        def __init__(self) -> None:
            self.calls = 0

        async def has_active_decision_route(self, _purpose: str = "decision_default") -> bool:
            return True

        async def decide(self, **_kwargs: Any) -> Any:
            self.calls += 1
            raise AssertionError("Phase 2 batch decision must NOT run for pre_blocked candidates")

    dec_spy = _FailIfCalledDecisionClient()
    scheduler.decision_client = dec_spy

    try:
        t_09_02 = datetime(2026, 12, 7, 9, 2, tzinfo=SH_TZ)
        await _seed_24h_schedule(
            db,
            character_id="char_a",
            local_date=BASE_DATE,
            overrides={
                9: ("home_char_a_bedroom", "深度睡眠", "拉紧窗帘补眠"),
                14: ("home_living", "整理水彩画册", ""),
            },
        )
        # Keep character_states.sleep_state='awake' (stale!) while 09:00 slot is 深度睡眠
        await db.execute_write(
            "UPDATE character_states SET sleep_state = 'awake', room_id = 'home_living' WHERE character_id = 'char_a'"
        )
        chars = await db.fetchall("SELECT * FROM characters WHERE id = 'char_a'")
        valid_rooms = {
            "home_living": {"place_id": "home", "place_name": "主角的家", "room_name": "客厅", "room_role": "living"},
            "home_char_a_bedroom": {
                "place_id": "home",
                "place_name": "主角的家",
                "room_name": "林汐的卧室",
                "room_role": "char_bedroom",
            },
            "home_my_bedroom": {
                "place_id": "home",
                "place_name": "主角的家",
                "room_name": "我的卧室",
                "room_role": "user_bedroom",
            },
        }
        moved_events = [
            {
                "character_id": "char_a",
                "to_room_id": "home_living",
                "to_place_id": "home",
                "to_place_name": "主角的家",
                "to_room_name": "客厅",
                "activity_text": "整理画册",
            }
        ]

        # Simulate crossing into the 09:00 sleep slot right before Phase 1 precheck runs:
        # candidate enters Phase 1 -> precheck_opportunity returns character_asleep (read-only) ->
        # Phase 1 invokes evaluate_opportunity(draft='') -> audit row written AND sleep_state self-healed!
        orig_check_sleep = scheduler._check_proactive_sleep_block

        async def _pass_initial_sleep_snapshot(*_args: Any, **_kwargs: Any) -> tuple[None, dict[str, Any]]:
            return None, {}

        scheduler._check_proactive_sleep_block = _pass_initial_sleep_snapshot  # type: ignore[method-assign]
        try:
            hook_res = await scheduler._run_proactive_hooks(
                characters=chars,
                advanced_slots=[],
                moved_events=moved_events,
                backstage_result=None,
                valid_rooms=valid_rooms,
                local_dt=t_09_02,
                today_str=BASE_DATE,
                current_hour=9,
            )
        finally:
            scheduler._check_proactive_sleep_block = orig_check_sleep  # type: ignore[method-assign]

        assert len(hook_res) == 1
        assert hook_res[0]["allowed"] is False
        assert hook_res[0]["gate"] == "character_asleep"
        assert hook_res[0]["record_id"] is not None
        assert dec_spy.calls == 0
        assert len(stub_llm.calls) == 0

        # Verify audit row persisted in proactive_records
        rec = await db.fetchone(
            "SELECT status, error_text, judge_result_json FROM proactive_records WHERE id = ?",
            (hook_res[0]["record_id"],),
        )
        assert rec is not None
        assert rec["status"] == "judged_drop"
        assert rec["error_text"] == "character_asleep"
        assert json.loads(rec["judge_result_json"])["gate"] == "character_asleep"

        # Verify stale character_states.sleep_state was self-healed awake -> asleep!
        st_row = await db.fetchone("SELECT sleep_state FROM character_states WHERE character_id = 'char_a'")
        assert st_row is not None and st_row["sleep_state"] == "asleep"

        # Case 2: judged_drop_cooldown pre_blocked writes ZERO additional proactive_records rows
        t_14_00 = datetime(2026, 12, 7, 14, 0, tzinfo=SH_TZ)
        await db.execute_write(
            "UPDATE character_states SET sleep_state = 'awake', room_id = 'home_living' WHERE character_id = 'char_a'"
        )
        cd_dedupe = build_dedupe_key("daily_slot", "char_a", local_date=BASE_DATE, hour=14)
        await _insert_proactive_record(
            db,
            character_id="char_a",
            intent="schedule",
            dedupe_key=cd_dedupe,
            status="judged_drop",
            created_at=t_14_00 - timedelta(minutes=20),
            error_text="low_score",
            judge_result={"allow": False, "decision": "drop", "score": 30, "source": "persona_judge_drop"},
        )
        cnt_before_cd = int((await db.fetchone("SELECT COUNT(*) AS cnt FROM proactive_records"))["cnt"])
        cd_res = await scheduler._run_proactive_hooks(
            characters=chars,
            advanced_slots=[],
            moved_events=moved_events,
            backstage_result=None,
            valid_rooms=valid_rooms,
            local_dt=t_14_00,
            today_str=BASE_DATE,
            current_hour=14,
        )
        assert len(cd_res) == 1
        assert cd_res[0]["gate"] == "judged_drop_cooldown"
        assert cd_res[0]["record_id"] is None
        cnt_after_cd = int((await db.fetchone("SELECT COUNT(*) AS cnt FROM proactive_records"))["cnt"])
        assert cnt_after_cd == cnt_before_cd
        assert dec_spy.calls == 0
        assert len(stub_llm.calls) == 0

        # Case 3: 1ms race where precheck saw recent_chat_cooldown, but cooldown expires before
        # evaluate_opportunity(draft='') runs -> gate='empty_precheck_draft', 0 DB writes, 0 LLM calls,
        # and ZERO 6h judged_drop_cooldown lock on the same dedupe_key!
        t_14_10 = datetime(2026, 12, 7, 14, 10, tzinfo=SH_TZ)
        race_dedupe = "race_empty_draft_key_1"
        await engine.on_user_message_arrived("char_a", "我先去泡杯茶", now=t_14_10 - timedelta(minutes=10))

        # Simulate precheck returning blocked right at 9m59.999s, then evaluate_opportunity(draft='') running at 10m00.001s
        pre_race = await engine.precheck_opportunity(
            character_id="char_a",
            intent="life",
            dedupe_key=race_dedupe,
            now=t_14_10 - timedelta(milliseconds=1),
        )
        assert pre_race is not None and pre_race.gate == "recent_chat_cooldown"

        cnt_before_race = int((await db.fetchone("SELECT COUNT(*) AS cnt FROM proactive_records"))["cnt"])
        eval_race = await engine.evaluate_opportunity(
            ProactiveOpportunity(
                character_id="char_a",
                intent="life",
                draft="",
                dedupe_key=race_dedupe,
                event_source="schedule",
            ),
            now=t_14_10 + timedelta(milliseconds=1),
        )
        assert eval_race.allowed is False
        assert eval_race.action == "blocked"
        assert eval_race.gate == "empty_precheck_draft"
        assert eval_race.reason == "empty_precheck_draft"
        assert eval_race.record_id is None
        assert len(stub_llm.calls) == 0
        cnt_after_race = int((await db.fetchone("SELECT COUNT(*) AS cnt FROM proactive_records"))["cnt"])
        assert cnt_after_race == cnt_before_race

        # Immediately evaluate a real draft on the EXACT SAME dedupe_key -> must succeed (NOT locked by 6h cooldown!)
        eval_real = await engine.evaluate_opportunity(
            ProactiveOpportunity(
                character_id="char_a",
                intent="life",
                draft="窗外光线正好，刚把画册整理完啦。",
                dedupe_key=race_dedupe,
                event_source="schedule",
            ),
            now=t_14_10 + timedelta(seconds=1),
        )
        assert eval_real.allowed is True
        assert eval_real.action == "sent"
        assert eval_real.gate == "passed"
        assert eval_real.message_id is not None
        assert len(stub_llm.calls) == 1
    finally:
        await _close_env(env)
