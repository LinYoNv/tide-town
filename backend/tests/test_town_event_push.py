from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.db.crypto import SecretManager
from app.db.database import Database, utc_now_iso
from app.db.migrations import run_migrations
from app.main import create_app
from app.proactive import dispatcher as dispatcher_module
from app.proactive.dispatcher import (
    NtfySendResult,
    PushDispatcher,
    USER_REST_SILENCE_KEY,
    save_proactive_config,
)
from app.realtime.ws_hub import WSHub
from app.world.backstage_service import BackstageService
from app.world.background_life import BackgroundLifeScheduler


class _FakeSocket:
    def __init__(self, on_send: Any = None) -> None:
        self.sent: list[dict[str, Any]] = []
        self.on_send = on_send

    async def send_json(self, frame: dict[str, Any]) -> None:
        self.sent.append(frame)
        if self.on_send is not None:
            result = self.on_send(frame)
            if hasattr(result, "__await__"):
                await result


class _CaptureNtfy:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def send(self, **kwargs: Any) -> NtfySendResult:
        self.calls.append(kwargs)
        return NtfySendResult(ok=True, status_code=200)


class _RecordingPushDispatcher:
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []

    def schedule_town_event(self, **kwargs: Any) -> object:
        self.events.append(kwargs)
        return object()


class _RecordingHub:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    async def broadcast(self, event_type: str, payload: dict[str, Any]) -> int:
        self.events.append((event_type, payload))
        return 0


class _WakeupRestGate:
    async def collect_wakeup_unread_by_room(
        self,
        character_id: str,
        *,
        max_age_hours: int = 36,
    ) -> dict[str, list[dict[str, Any]]]:
        del max_age_hours
        if character_id == "char_dm":
            return {"phone:dm:other/id": [{"seq": 1, "content": "嗨"}]}
        if character_id == "char_group":
            return {"phone:group": [{"seq": 2, "content": "大家早"}]}
        return {}


class _BackstageDiaryLLM:
    async def complete(self, *, purpose: str, **kwargs: Any) -> Any:
        del kwargs
        if purpose == "backstage":
            content = json.dumps(
                {
                    "turns": [
                        {"speaker_id": "char_a", "content": "窗边的茶香真好闻。"},
                        {"speaker_id": "char_b", "content": "我也想再添一杯。"},
                    ]
                },
                ensure_ascii=False,
            )
            trace_id = "trace_backstage_town"
        else:
            content = "今天在小镇慢慢度过，窗边的光很温柔，我也记下了这份安静。"
            trace_id = "trace_diary_town"
        return SimpleNamespace(content=content, trace_id=trace_id)


async def _make_env(tmp_path: Path) -> tuple[Settings, Database, SecretManager]:
    settings = Settings(
        data_dir=tmp_path / "data",
        admin_password="town-event-test-password",
        system_timezone="UTC",
    )
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    await run_migrations(db)
    secrets = SecretManager(settings.secret_path)
    await db.set_config("system_timezone", "UTC")
    await save_proactive_config(
        db,
        secrets,
        {
            "town_event_push_enabled": True,
            "quiet_start": "00:00",
            "quiet_end": "00:00",
            "ntfy_enabled": True,
            "ntfy_url": "https://ntfy.example.test",
            "ntfy_topic": "town-events",
            "public_base_url": "https://town.example.test",
            "native_apk_push_enabled": True,
            "ack_timeout_seconds": 0.05,
        },
    )
    return settings, db, secrets


@pytest.mark.asyncio
async def test_dispatch_town_event_targets_apk_acks_and_does_not_persist(tmp_path: Path) -> None:
    settings, db, secrets = await _make_env(tmp_path)
    try:
        hub = WSHub()
        web_socket = _FakeSocket()
        apk_socket = _FakeSocket()
        hub.register(web_socket, client_type="web")
        hub.register(
            apk_socket,
            client_type="android_apk",
        )

        async def _ack(frame: dict[str, Any]) -> None:
            if frame.get("type") == "town.event_push":
                await hub.record_ack(frame["msg_id"])

        apk_socket.on_send = _ack
        ntfy = _CaptureNtfy()
        dispatcher = PushDispatcher(db, settings, secrets, ws_hub=hub, ntfy_channel=ntfy)
        before_records = await db.fetchone("SELECT COUNT(*) AS n FROM proactive_records")
        before_messages = await db.fetchone("SELECT COUNT(*) AS n FROM timeline_messages")

        result = await dispatcher.dispatch_town_event(
            event_type="character.woke_up",
            title="小雪醒来了",
            body="小雪刚刚醒来了",
            deep_link_path="phone/char_a",
            character_id="char_a",
            event_id="wake-1",
        )

        assert result == {
            "ok": True,
            "delivery_channel": "native_ws",
            "msg_id": "town_evt:character.woke_up:wake-1",
            "fallback_used": False,
        }
        assert web_socket.sent == []
        assert len(apk_socket.sent) == 1
        frame = apk_socket.sent[0]
        assert frame["type"] == "town.event_push"
        assert frame["payload"] == {
            "msg_id": "town_evt:character.woke_up:wake-1",
            "event_type": "character.woke_up",
            "title": "小雪醒来了",
            "body": "小雪刚刚醒来了",
            "character_id": "char_a",
            "deep_link_path": "/phone/char_a",
            "click_url": "https://town.example.test/phone/char_a",
            "icon_url": "https://town.example.test/api/characters/char_a/avatar",
        }
        assert ntfy.calls == []
        after_records = await db.fetchone("SELECT COUNT(*) AS n FROM proactive_records")
        after_messages = await db.fetchone("SELECT COUNT(*) AS n FROM timeline_messages")
        assert int(after_records["n"]) == int(before_records["n"]) == 0
        assert int(after_messages["n"]) == int(before_messages["n"]) == 0
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_schedule_town_event_is_nonblocking_and_tracks_task() -> None:
    dispatcher = PushDispatcher(
        db=None,  # type: ignore[arg-type]
        settings=Settings(data_dir=Path(".")),
        secrets=None,  # type: ignore[arg-type]
    )
    started = asyncio.Event()
    release = asyncio.Event()

    async def _dispatch(**kwargs: Any) -> dict[str, Any]:
        del kwargs
        started.set()
        await release.wait()
        return {"ok": True}

    dispatcher.dispatch_town_event = _dispatch  # type: ignore[method-assign]
    task = dispatcher.schedule_town_event(
        event_type="backstage.created",
        title="幕后小剧场",
        body="新剧情",
        deep_link_path="/schedule?tab=backstage",
    )
    assert task is not None
    assert task in dispatcher._town_event_tasks
    await asyncio.wait_for(started.wait(), timeout=0.2)
    assert not task.done()

    release.set()
    await task
    await asyncio.sleep(0)
    assert dispatcher._town_event_tasks == set()


@pytest.mark.asyncio
@pytest.mark.parametrize("apk_online", [False, True], ids=["apk-offline", "ack-timeout"])
async def test_dispatch_town_event_falls_back_to_ntfy(
    tmp_path: Path,
    apk_online: bool,
) -> None:
    settings, db, secrets = await _make_env(tmp_path)
    try:
        hub = WSHub()
        apk_socket = _FakeSocket()
        if apk_online:
            hub.register(apk_socket, client_type="android_apk")
        ntfy = _CaptureNtfy()
        dispatcher = PushDispatcher(db, settings, secrets, ws_hub=hub, ntfy_channel=ntfy)

        result = await dispatcher.dispatch_town_event(
            event_type="diary.created",
            title="林夏写了新的今日日记",
            body="林夏写下了一篇新的今日日记，点击查看",
            deep_link_path="/schedule?tab=diary&char=char_a",
            character_id="char_a",
            event_id="char_a:2026-12-12:41",
            ack_timeout_seconds=0.01,
        )

        assert result["ok"] is True
        assert result["delivery_channel"] == "ntfy"
        assert result["fallback_used"] is True
        assert result["msg_id"] == "town_evt:diary.created:char_a:2026-12-12:41"
        assert len(ntfy.calls) == 1
        call = ntfy.calls[0]
        assert call["title"] == "林夏写了新的今日日记"
        assert call["body"] == "林夏写下了一篇新的今日日记，点击查看"
        assert call["click_url"] == (
            "https://town.example.test/schedule?tab=diary&char=char_a"
        )
        assert call["icon_url"] == "https://town.example.test/api/characters/char_a/avatar"
        if apk_online:
            assert len(apk_socket.sent) == 1
        else:
            assert apk_socket.sent == []
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_dispatch_town_event_respects_disable_quiet_and_rest_silence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings, db, secrets = await _make_env(tmp_path)
    try:
        fixed_now = datetime(2026, 12, 12, 12, 0, tzinfo=timezone.utc)

        class _FrozenDateTime(datetime):
            @classmethod
            def now(cls, tz: Any = None) -> datetime:
                if tz is None:
                    return fixed_now.replace(tzinfo=None)
                return fixed_now.astimezone(tz)

        monkeypatch.setattr(dispatcher_module, "datetime", _FrozenDateTime)
        ntfy = _CaptureNtfy()
        hub = WSHub()
        dispatcher = PushDispatcher(db, settings, secrets, ws_hub=hub, ntfy_channel=ntfy)

        await save_proactive_config(db, secrets, {"town_event_push_enabled": False})
        disabled = await dispatcher.dispatch_town_event(
            event_type="diary.created",
            title="日记",
            body="内容",
            deep_link_path="/schedule?tab=diary",
        )
        assert disabled["skipped"] == "town_event_push_disabled"

        await save_proactive_config(
            db,
            secrets,
            {
                "town_event_push_enabled": True,
                "quiet_start": "11:00",
                "quiet_end": "13:00",
            },
        )
        quiet = await dispatcher.dispatch_town_event(
            event_type="diary.created",
            title="日记",
            body="内容",
            deep_link_path="/schedule?tab=diary",
        )
        assert quiet["skipped"] == "quiet_hours"

        await save_proactive_config(
            db,
            secrets,
            {"quiet_start": "00:00", "quiet_end": "00:00"},
        )
        await db.set_config(
            USER_REST_SILENCE_KEY,
            {"until": (fixed_now + timedelta(hours=1)).isoformat().replace("+00:00", "Z")},
        )
        resting = await dispatcher.dispatch_town_event(
            event_type="diary.created",
            title="日记",
            body="内容",
            deep_link_path="/schedule?tab=diary",
        )
        assert resting["skipped"] == "user_rest_silence"
        assert ntfy.calls == []
        assert hub.active_count() == 0
    finally:
        await db.close()


def test_proactive_config_api_and_create_app_injects_backstage_dispatcher(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RP_TOWN_DISABLE_SCHEDULER", "1")
    settings = Settings(
        data_dir=tmp_path / "app_data",
        admin_password="town-event-test-password",
        system_timezone="UTC",
    )
    app = create_app(settings)

    with TestClient(app) as client:
        container = app.state.container
        assert container.backstage_service.push_dispatcher is container.push_dispatcher

        login = client.post(
            "/api/auth/login",
            json={
                "password": "town-event-test-password",
                "device_name": "town-event-tests",
                "device_type": "web",
                "issue_token": True,
            },
        )
        assert login.status_code == 200
        headers = {"Authorization": f"Bearer {login.json()['token']}"}

        get_initial = client.get("/api/proactive/config", headers=headers)
        assert get_initial.status_code == 200
        assert get_initial.json()["town_event_push_enabled"] is True

        put_disabled = client.put(
            "/api/proactive/config",
            headers=headers,
            json={"town_event_push_enabled": False},
        )
        assert put_disabled.status_code == 200
        assert put_disabled.json()["town_event_push_enabled"] is False
        get_disabled = client.get("/api/proactive/config", headers=headers)
        assert get_disabled.json()["town_event_push_enabled"] is False

        put_enabled = client.put(
            "/api/proactive/config",
            headers=headers,
            json={"town_event_push_enabled": True},
        )
        assert put_enabled.status_code == 200
        assert put_enabled.json()["town_event_push_enabled"] is True


@pytest.mark.asyncio
async def test_background_wakeup_schedules_single_and_group_deep_links() -> None:
    settings = Settings(data_dir=Path("."), system_timezone="UTC")
    push = _RecordingPushDispatcher()
    hub = _RecordingHub()
    scheduler = BackgroundLifeScheduler(
        db=None,  # type: ignore[arg-type]
        settings=settings,
        schedule_service=None,  # type: ignore[arg-type]
        rest_gate=_WakeupRestGate(),
        ws_hub=hub,  # type: ignore[arg-type]
        push_dispatcher=push,
    )

    summaries = await scheduler._handle_woke_up_targets(
        [("char_dm", "小雪"), ("char_group", "林夏")],
        sleep_states_by_char={"char_dm": "awake", "char_group": "awake"},
    )

    assert len(summaries) == 2
    assert [event["event_type"] for event in push.events] == [
        "character.woke_up",
        "character.woke_up",
    ]
    assert push.events[0]["deep_link_path"] == "/phone/char_dm"
    assert push.events[0]["body"] == "小雪刚刚醒来，看到了你留下的 1 条手机消息"
    assert push.events[1]["deep_link_path"] == "/phone/group"
    assert push.events[1]["body"] == "林夏刚刚醒来，看到了你留下的 1 条手机消息"
    assert [event_type for event_type, _ in hub.events] == [
        "character.woke_up",
        "character.woke_up",
    ]


@pytest.mark.asyncio
async def test_backstage_and_diary_schedule_town_events(tmp_path: Path) -> None:
    settings, db, _secrets = await _make_env(tmp_path)
    try:
        now_iso = utc_now_iso()
        room = await db.fetchone(
            """
            SELECT r.id
            FROM rooms r
            JOIN town_places p ON p.id = r.place_id
            WHERE r.enabled = 1 AND p.enabled = 1
            LIMIT 1
            """
        )
        assert room is not None
        room_id = str(room["id"])
        for character_id, name, sort_order in (("char_a", "林晚", 0), ("char_b", "苏晴", 1)):
            await db.execute_write(
                """
                INSERT INTO characters (
                    id, name, short_bio, persona_text, default_routine_json,
                    sort_order, enabled, created_at, updated_at
                ) VALUES (?, ?, '小镇居民', '自然温柔', '{}', ?, 1, ?, ?)
                """,
                (character_id, name, sort_order, now_iso, now_iso),
            )
            await db.execute_write(
                """
                INSERT INTO character_states (
                    character_id, room_id, activity_text, sleep_state, energy,
                    mood_joy, mood_updated_at, updated_at
                ) VALUES (?, ?, '在房间休息', 'awake', 70, 6, ?, ?)
                """,
                (character_id, room_id, now_iso, now_iso),
            )

        push = _RecordingPushDispatcher()
        hub = _RecordingHub()
        service = BackstageService(
            db=db,
            settings=settings,
            llm_client=_BackstageDiaryLLM(),
            ws_hub=hub,
            push_dispatcher=push,
        )
        now = datetime(2026, 12, 12, 12, 0, tzinfo=timezone.utc)
        backstage = await service.maybe_run_backstage_theater(now=now)
        assert backstage["triggered"] is True
        backstage_push = push.events[-1]
        assert backstage_push["event_type"] == "backstage.created"
        assert backstage_push["title"] == "小镇发生了新的幕后小剧场"
        assert backstage_push["deep_link_path"] == "/schedule?tab=backstage"
        assert backstage_push["event_id"] == "trace_backstage_town"
        assert "共 2 句" in backstage_push["body"]

        diary = await service.generate_daily_diary(
            "char_a",
            local_date="2026-12-12",
            now=now,
        )
        assert diary["created"] is True
        diary_push = push.events[-1]
        assert diary_push["event_type"] == "diary.created"
        assert diary_push["title"] == "林晚写了新的今日日记"
        assert diary_push["deep_link_path"] == "/schedule?tab=diary&char=char_a"
        assert diary_push["character_id"] == "char_a"
        assert diary_push["event_id"] == f"char_a:2026-12-12:{diary['memory_id']}"
        diary_ws = [payload for event_type, payload in hub.events if event_type == "diary.created"]
        assert diary_ws and diary_ws[0]["character_name"] == "林晚"
    finally:
        await db.close()
