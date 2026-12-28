"""Comprehensive backend tests for character pause/archive & one-click enable/disable (Plan A).

Covers:
1. Dedicated ``PATCH /api/characters/{char_id}/enabled`` and shared lifecycle hook via
   ``PUT /api/characters/{char_id}`` (with WS ``character.enabled_changed`` broadcast and
   duck-typed ``qq_bridge_service.on_character_disabled`` invocation).
2. Zero data loss / zero mutation invariant across ``memories``, ``memory_embeddings``,
   ``timeline_messages``, ``character_core_cards``, ``wardrobe_items``, ``character_states``,
   ``schedule_slots``, ``character_world_profiles``, verbatim ``persona_text``, and disk assets.
3. Instant teardown on ``1 -> 0``: active walking/dressing cancellation & pending walk
   invalidation, directed scenes cancellation, ``UserPromise`` pending cancellation
   (``cancel_pending_user_promises_for_character``), and ``background_life`` + ``encounter_service``
   + ``turn_orchestrator`` in-memory buffer/task cleanup without affecting other enabled characters.
4. Leak 1 (``turn_orchestrator.py``): ``phone:dm`` 409 ``ERR_CHARACTER_DISABLED`` (even when
   co-located in ``user_room_id``), ``phone:group`` disabled filtering & all-disabled 409
   ``ERR_NO_ENABLED_CHARACTER``, ``start_regenerate`` protection (preserving archived messages
   without recalling them), and seamless recovery upon re-enabling.
5. Leak 2 (``transit_service.py``): ``start_walk`` blocked at initial check AND Phase 3 final
   synchronous gate on concurrent disable during Phase 2.
6. Leak 3 (``api/schedule.py`` + ``schedule_service.py``): ``POST /api/schedules/generate``,
   ``POST /api/schedules/invite``, ``generate_daily_schedule``, ``revise_from_interaction``,
   and ``_load_character_identity_index(enabled_only=True)`` companion isolation while
   preserving ``enabled_only=False`` historical compatibility.
7. Leak 5 (``background_life.py``): ``run_minute_sync_tick`` and ``_process_due_user_promises``
   never advance or trigger ``enabled == 0`` characters.
"""

from __future__ import annotations

import asyncio
import io
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, AsyncIterator

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.config import AppError, Settings
from app.db.database import utc_now_iso
from app.llm.client import LLMResult, LLMStreamChunk
from app.main import create_app
from app.world.background_life import BackgroundLifeScheduler
from app.world.character_assets import resolve_character_asset
from app.world.encounter_service import RoomEncounterService
from app.world.promise_service import (
    cancel_pending_user_promises_for_character,
    get_user_promise,
    list_pending_user_promises,
    update_user_promise_status,
    upsert_user_promises,
)
from app.world.schedule_service import ScheduleService, _load_character_identity_index
from app.world.transit_service import CharacterTransitService, RoomArrivalEvent

STRONG_PASSWORD = "ArchiveTest!Pass2026"


@pytest.fixture(autouse=True)
def _disable_bg_scheduler(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RP_TOWN_DISABLE_SCHEDULER", "1")


def _make_png(color: tuple[int, int, int] = (120, 170, 210), size: tuple[int, int] = (12, 12)) -> bytes:
    img = Image.new("RGB", size, color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _login(client: TestClient) -> dict[str, str]:
    resp = client.post(
        "/api/auth/login",
        json={
            "password": STRONG_PASSWORD,
            "device_name": "pytest-archive",
            "device_type": "web",
            "issue_token": True,
        },
    )
    assert resp.status_code == 200, resp.text
    return {"Authorization": f"Bearer {resp.json()['token']}"}


def _run_on_client_loop(client: TestClient, coro_factory):
    portal = getattr(client, "portal", None)
    assert portal is not None
    return portal.call(coro_factory)


def _create_char(
    client: TestClient,
    headers: dict[str, str],
    *,
    char_id: str,
    name: str,
    aliases: list[str] | None = None,
    room_id: str = "home_char_a_bedroom",
    persona_text: str = "  测试人设原文\n保留首尾空格  ",
) -> dict[str, Any]:
    resp = client.post(
        "/api/characters",
        json={
            "id": char_id,
            "name": name,
            "aliases": aliases or [],
            "short_bio": f"{name}的简介",
            "persona_text": persona_text,
            "room_id": room_id,
            "activity_text": "看书",
        },
        headers=headers,
    )
    assert resp.status_code == 201, resp.text
    return resp.json()


class _FakeReplyLLMClient:
    """[STUB: LLM] Minimal deterministic LLM double implementing stream_chat() and complete()."""

    def __init__(self, reply_text: str = "好的，我收到啦！") -> None:
        self.reply_text = reply_text
        self.stream_calls: list[dict[str, Any]] = []
        self.complete_calls: list[dict[str, Any]] = []

    async def stream_chat(
        self,
        *,
        purpose: str = "chat_main",
        system_prompt: str = "",
        messages: list[dict[str, Any]] | None = None,
        manifest: Any = None,
        character_id: str | None = None,
        cancel_event: asyncio.Event | None = None,
        **_kwargs: Any,
    ) -> AsyncIterator[LLMStreamChunk]:
        idx = len(self.stream_calls) + 1
        self.stream_calls.append(
            {
                "idx": idx,
                "purpose": purpose,
                "character_id": character_id,
                "messages": list(messages or []),
            }
        )
        yield LLMStreamChunk(kind="content", delta=self.reply_text)
        yield LLMStreamChunk(
            kind="done",
            result=LLMResult(
                content=self.reply_text,
                thought_content="",
                raw_reasoning="",
                trace_id=f"tr_fake_stream_{idx}",
                provider_id="stub_provider",
                model_id="stub_chat_main",
            ),
        )

    async def complete(
        self,
        *,
        purpose: str = "chat_main",
        system_prompt: str = "",
        messages: list[dict[str, Any]] | None = None,
        manifest: Any = None,
        character_id: str | None = None,
        **_kwargs: Any,
    ) -> LLMResult:
        idx = len(self.complete_calls) + 1
        self.complete_calls.append(
            {
                "idx": idx,
                "purpose": purpose,
                "character_id": character_id,
            }
        )
        return LLMResult(
            content=self.reply_text,
            thought_content="",
            raw_reasoning="",
            trace_id=f"tr_fake_complete_{idx}",
            provider_id="stub_provider",
            model_id="stub_chat_main",
        )


class _WsRecorder:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    async def broadcast(self, event_type: str, payload: dict[str, Any]) -> None:
        self.events.append((event_type, dict(payload)))


class _DirectedSceneSpy:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    async def cancel_scenes_for_character(self, char_id: str, *, reason: str = "") -> int:
        self.calls.append((char_id, reason))
        return 1


class _QqBridgeSpy:
    def __init__(self) -> None:
        self.disabled_chars: list[str] = []

    async def on_character_disabled(self, char_id: str) -> None:
        self.disabled_chars.append(char_id)


def _parse_sse_events(raw_text: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for line in raw_text.splitlines():
        if line.startswith("data: "):
            out.append(json.loads(line[len("data: ") :]))
    return out


# ---------------------------------------------------------------------------
# 1. PATCH /api/characters/{char_id}/enabled — Zero data loss & WS / hooks
# ---------------------------------------------------------------------------


def test_patch_enabled_preserves_all_data_and_broadcasts_ws(tmp_path: Path) -> None:
    app = create_app(Settings(data_dir=tmp_path / "archive_zero_loss", admin_password=STRONG_PASSWORD))
    with TestClient(app) as client:
        headers = _login(client)
        container = app.state.container
        ws_rec = _WsRecorder()
        qq_spy = _QqBridgeSpy()
        directed_spy = _DirectedSceneSpy()
        container.ws_hub = ws_rec
        container.qq_bridge_service = qq_spy
        container.directed_scene_service = directed_spy

        verbatim_persona = "  第一行设定\n\t第二行保留缩进与尾部空格  \n"
        created = _create_char(
            client,
            headers,
            char_id="char_alpha",
            name="测试居民甲",
            aliases=["小甲"],
            room_id="home_char_a_bedroom",
            persona_text=verbatim_persona,
        )
        assert created["enabled"] is True

        # Upload a reference image asset on disk
        ref_resp = client.post(
            "/api/characters/char_alpha/reference-image",
            files={"file": ("ref.png", _make_png(), "image/png")},
            headers=headers,
        )
        assert ref_resp.status_code == 200, ref_resp.text
        ref_asset_id = ref_resp.json()["ref_image_asset_id"]
        assert ref_asset_id
        resolved_ref = resolve_character_asset(container.settings, ref_asset_id)
        assert resolved_ref is not None
        ref_file_bytes_before = resolved_ref[0].read_bytes()

        # Seed rich persistent data across all protected tables
        now = utc_now_iso()

        async def _seed_all() -> dict[str, Any]:
            async with container.db.write_transaction() as conn:
                cur = await conn.execute(
                    """
                    INSERT INTO memories (
                      character_id, tier, atom_type, durability, imprint_level,
                      subject, content, tokenized_content, topics_json,
                      importance, salience, status, created_at, updated_at
                    )
                    VALUES ('char_alpha', 'pinned', 'relational', 'pinned', 'imprint',
                            '测试主题', '一起看过海边日落', '一起 看过 海边 日落', '["日落"]',
                            0.9, 0.9, 'active', ?, ?)
                    """,
                    (now, now),
                )
                mem_id = int(cur.lastrowid)
                await conn.execute(
                    """
                    INSERT INTO memory_embeddings (memory_id, character_id, model_id, dim, vector_blob, updated_at)
                    VALUES (?, 'char_alpha', 'embed-test', 2, ?, ?)
                    """,
                    (mem_id, b"\x00\x00\x80\x3f\x00\x00\x00\x40", now),
                )
                await conn.execute(
                    """
                    INSERT INTO timeline_messages (
                      seq, channel, room_key, room_id, sender_type, sender_id,
                      visible_char_ids_json, content, created_at
                    )
                    VALUES (101, 'phone', 'phone:dm:char_alpha', NULL, 'user', 'user',
                            '["char_alpha"]', '历史消息一', ?),
                           (102, 'phone', 'phone:dm:char_alpha', NULL, 'character', 'char_alpha',
                            '["char_alpha"]', '历史回复二', ?)
                    """,
                    (now, now),
                )
                await conn.execute(
                    """
                    INSERT INTO character_core_cards (
                      character_id, label, kind, content, priority, enabled, updated_by, updated_at
                    )
                    VALUES ('char_alpha', '重要约定', 'promise', '每周五一起散步', 80, 1, 'user', ?)
                    """,
                    (now,),
                )
                await conn.execute(
                    """
                    INSERT INTO wardrobe_items (
                      id, character_id, name, category, description, visual_tags,
                      seasons_json, weather_tags_json, source, is_favorite, archived, created_at, updated_at
                    )
                    VALUES ('wi_alpha_1', 'char_alpha', '浅蓝针织开衫', 'outdoor', '柔软针织开衫',
                            'blue cardigan', '["spring"]', '["sunny"]', 'user', 1, 0, ?, ?)
                    """,
                    (now, now),
                )
                await conn.execute(
                    """
                    INSERT INTO schedule_slots (
                      character_id, local_date, hour, start_minute, duration_minutes,
                      room_id, activity, detail_note, companion_with_json,
                      status, source, locked_by_user, updated_at
                    )
                    VALUES ('char_alpha', '2026-06-01', 10, 0, 60,
                            'home_char_a_bedroom', '整理书架', '按颜色分类', '[]',
                            'planned', 'daily_gen', 0, ?)
                    """,
                    (now,),
                )
            return {"mem_id": mem_id}

        _run_on_client_loop(client, _seed_all)

        async def _snapshot_tables() -> dict[str, Any]:
            db = container.db
            return {
                "memories": [dict(r) for r in await db.fetchall("SELECT * FROM memories WHERE character_id = 'char_alpha'")],
                "embeddings": [dict(r) for r in await db.fetchall("SELECT * FROM memory_embeddings WHERE character_id = 'char_alpha'")],
                "messages": [dict(r) for r in await db.fetchall("SELECT * FROM timeline_messages WHERE room_key = 'phone:dm:char_alpha' ORDER BY seq")],
                "core_cards": [dict(r) for r in await db.fetchall("SELECT * FROM character_core_cards WHERE character_id = 'char_alpha'")],
                "wardrobe": [dict(r) for r in await db.fetchall("SELECT * FROM wardrobe_items WHERE character_id = 'char_alpha'")],
                "states": [dict(r) for r in await db.fetchall("SELECT * FROM character_states WHERE character_id = 'char_alpha'")],
                "schedules": [dict(r) for r in await db.fetchall("SELECT * FROM schedule_slots WHERE character_id = 'char_alpha'")],
                "world_profiles": [dict(r) for r in await db.fetchall("SELECT * FROM character_world_profiles WHERE character_id = 'char_alpha'")],
            }

        snap_before = _run_on_client_loop(client, _snapshot_tables)

        # Reject stray unknown fields (extra='forbid') and missing character (404)
        bad_extra = client.patch(
            "/api/characters/char_alpha/enabled",
            json={"enabled": False, "name": "不应被修改"},
            headers=headers,
        )
        assert bad_extra.status_code == 422

        missing_resp = client.patch(
            "/api/characters/char_missing/enabled",
            json={"enabled": False},
            headers=headers,
        )
        assert missing_resp.status_code == 404
        assert missing_resp.json()["error"]["code"] == "ERR_CHARACTER_NOT_FOUND"

        # 1 -> 0 Disable via PATCH /api/characters/{char_id}/enabled
        off_resp = client.patch(
            "/api/characters/char_alpha/enabled",
            json={"enabled": False},
            headers=headers,
        )
        assert off_resp.status_code == 200, off_resp.text
        off_body = off_resp.json()
        assert off_body["id"] == "char_alpha"
        assert off_body["enabled"] is False
        assert off_body["persona_text"] == verbatim_persona
        assert off_body["room_id"] == "home_char_a_bedroom"
        assert off_body["ref_image_asset_id"] == ref_asset_id

        assert ("character.enabled_changed", {"character_id": "char_alpha", "enabled": False}) in ws_rec.events
        assert qq_spy.disabled_chars == ["char_alpha"]
        assert directed_spy.calls == [("char_alpha", "角色已停用")]

        # Idempotent repeat disable must NOT re-fire side effects or duplicate WS broadcasts
        ws_count_before = len(ws_rec.events)
        repeat_off = client.patch(
            "/api/characters/char_alpha/enabled",
            json={"enabled": False},
            headers=headers,
        )
        assert repeat_off.status_code == 200
        assert len(ws_rec.events) == ws_count_before
        assert qq_spy.disabled_chars == ["char_alpha"]

        # Verify ZERO data loss / mutation while disabled
        snap_disabled = _run_on_client_loop(client, _snapshot_tables)
        assert snap_disabled == snap_before
        assert resolved_ref[0].read_bytes() == ref_file_bytes_before

        # 0 -> 1 Re-enable via PATCH /api/characters/{char_id}/enabled
        on_resp = client.patch(
            "/api/characters/char_alpha/enabled",
            json={"enabled": True},
            headers=headers,
        )
        assert on_resp.status_code == 200, on_resp.text
        on_body = on_resp.json()
        assert on_body["enabled"] is True
        assert on_body["persona_text"] == verbatim_persona
        assert ("character.enabled_changed", {"character_id": "char_alpha", "enabled": True}) in ws_rec.events

        # Verify ZERO data loss / mutation after re-enabling
        snap_after = _run_on_client_loop(client, _snapshot_tables)
        assert snap_after == snap_before
        assert resolved_ref[0].read_bytes() == ref_file_bytes_before


# ---------------------------------------------------------------------------
# 2. Instant teardown on 1 -> 0: walk, promises, background_life, encounter
# ---------------------------------------------------------------------------


def test_disable_teardown_cancels_walk_promises_background_and_encounters_for_both_patch_and_put(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RP_TOWN_WALK_SECONDS_PER_HOP", "30")
    app = create_app(
        Settings(
            data_dir=tmp_path / "archive_teardown",
            admin_password=STRONG_PASSWORD,
            walk_seconds_per_hop=30.0,
        )
    )
    with TestClient(app) as client:
        headers = _login(client)
        container = app.state.container
        ws_rec = _WsRecorder()
        qq_spy = _QqBridgeSpy()
        directed_spy = _DirectedSceneSpy()
        container.ws_hub = ws_rec
        container.qq_bridge_service = qq_spy
        container.directed_scene_service = directed_spy
        container.transit_service.ws_hub = ws_rec

        _create_char(client, headers, char_id="char_alpha", name="测试居民甲", room_id="home_char_a_bedroom")
        _create_char(client, headers, char_id="char_beta", name="测试居民乙", room_id="home_char_b_bedroom")

        sched_svc = container.schedule_service or ScheduleService(
            db=container.db,
            settings=container.settings,
            llm_client=container.llm_client,
            transit_service=container.transit_service,
            ws_hub=ws_rec,
        )
        bg = BackgroundLifeScheduler(
            db=container.db,
            settings=container.settings,
            schedule_service=sched_svc,
            transit_service=container.transit_service,
            turn_orchestrator=container.turn_orchestrator,
            ws_hub=ws_rec,
        )
        container.background_life = bg
        encounter_svc = container.encounter_service
        assert isinstance(encounter_svc, RoomEncounterService)
        encounter_svc.debounce_seconds = 30.0

        now_utc = datetime.now(timezone.utc)
        future_iso = (now_utc + timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")

        async def _setup_active_activities() -> None:
            # Start real walks for both alpha and beta
            tr_a = await container.transit_service.start_walk(
                "char_alpha", "home_char_a_bedroom", "home_living", source="schedule"
            )
            tr_b = await container.transit_service.start_walk(
                "char_beta", "home_char_b_bedroom", "home_living", source="schedule"
            )
            assert tr_a is not None and tr_b is not None

            # Seed pending + delivered promises for alpha and pending promise for beta
            saved_a = await upsert_user_promises(
                container.db,
                character_id="char_alpha",
                new_promises=[
                    {
                        "id": "prm_alpha_1",
                        "trigger_at_utc": future_iso,
                        "purpose": "提醒吃晚饭",
                        "local_date": "2026-06-01",
                    },
                    {
                        "id": "prm_alpha_2",
                        "trigger_at_utc": (now_utc + timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
                        "purpose": "提醒喝水",
                        "local_date": "2026-06-01",
                    },
                    {
                        "id": "prm_alpha_done",
                        "trigger_at_utc": (now_utc + timedelta(hours=3)).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
                        "purpose": "已经完成的约定",
                        "local_date": "2026-06-01",
                    },
                ],
                now_utc=now_utc,
            )
            assert len(saved_a) == 3
            await update_user_promise_status(
                container.db,
                "prm_alpha_done",
                status="delivered",
                delivered_message_id=999,
                now_utc=now_utc,
            )
            saved_b = await upsert_user_promises(
                container.db,
                character_id="char_beta",
                new_promises=[
                    {
                        "id": "prm_beta_1",
                        "trigger_at_utc": future_iso,
                        "purpose": "测试居民乙的约定",
                        "local_date": "2026-06-01",
                    }
                ],
                now_utc=now_utc,
            )
            assert len(saved_b) == 1

            # Seed background_life in-memory buffers/retries/tasks for alpha & beta
            bg._pending_schedule_arrivals["char_alpha"] = {"moved_event": {"character_id": "char_alpha"}}
            bg._pending_schedule_arrivals["char_beta"] = {"moved_event": {"character_id": "char_beta"}}
            bg._wakeup_retry_counts[("char_alpha", "phone:dm:char_alpha", 1)] = 1
            bg._wakeup_retry_counts[("char_beta", "phone:dm:char_beta", 2)] = 1
            bg._wakeup_inflight.add(("char_alpha", "phone:dm:char_alpha"))
            bg._wakeup_inflight.add(("char_beta", "phone:dm:char_beta"))
            bg._transit_deferred_promise_chars.add("char_alpha")
            bg._transit_deferred_promise_meta["char_alpha"] = {"local_dt": now_utc}
            bg._pending_promise_recheck_chars.add("char_alpha")
            bg._pending_promise_recheck_meta["char_alpha"] = {"local_dt": now_utc}

            # Seed debounced encounter arrivals for alpha and beta in user's room
            await container.db.set_config("user_room_id", "home_living")
            await encounter_svc.on_room_arrival(
                RoomArrivalEvent(
                    character_id="char_alpha",
                    from_room_id="home_char_a_bedroom",
                    to_room_id="home_living",
                    source="schedule",
                    walk_id="wk_enc_a",
                    early_arrival=False,
                    arrived_at=now_utc.timestamp(),
                )
            )
            await encounter_svc.on_room_arrival(
                RoomArrivalEvent(
                    character_id="char_beta",
                    from_room_id="home_char_b_bedroom",
                    to_room_id="home_living",
                    source="schedule",
                    walk_id="wk_enc_b",
                    early_arrival=False,
                    arrived_at=now_utc.timestamp(),
                )
            )
            assert len(encounter_svc._pending_by_room.get("home_living", [])) == 2

        _run_on_client_loop(client, _setup_active_activities)

        # Disable char_alpha via PATCH /api/characters/char_alpha/enabled
        resp = client.patch(
            "/api/characters/char_alpha/enabled",
            json={"enabled": False},
            headers=headers,
        )
        assert resp.status_code == 200, resp.text
        assert resp.json()["enabled"] is False
        assert resp.json()["transit"] is None

        async def _verify_alpha_teardown() -> None:
            # 1. Alpha's walk cancelled; beta's walk untouched
            assert container.transit_service.get_transit("char_alpha") is None
            assert container.transit_service.get_transit("char_beta") is not None
            st_a = await container.db.fetchone(
                "SELECT room_id FROM character_states WHERE character_id = 'char_alpha'"
            )
            assert st_a["room_id"] == "home_char_a_bedroom"

            # 2. Alpha's pending promises cancelled_by_user + last_error='character_disabled';
            #    delivered promise and beta's pending promise untouched!
            p1 = await get_user_promise(container.db, "prm_alpha_1")
            p2 = await get_user_promise(container.db, "prm_alpha_2")
            p_done = await get_user_promise(container.db, "prm_alpha_done")
            p_beta = await get_user_promise(container.db, "prm_beta_1")
            assert p1 is not None and p1["status"] == "cancelled_by_user" and p1["last_error"] == "character_disabled"
            assert p2 is not None and p2["status"] == "cancelled_by_user" and p2["last_error"] == "character_disabled"
            assert p_done is not None and p_done["status"] == "delivered"
            assert p_beta is not None and p_beta["status"] == "pending"

            # 3. background_life buffers cleared for alpha only
            assert "char_alpha" not in bg._pending_schedule_arrivals
            assert "char_beta" in bg._pending_schedule_arrivals
            assert not any(k[0] == "char_alpha" for k in bg._wakeup_retry_counts)
            assert ("char_beta", "phone:dm:char_beta", 2) in bg._wakeup_retry_counts
            assert not any(k[0] == "char_alpha" for k in bg._wakeup_inflight)
            assert ("char_beta", "phone:dm:char_beta") in bg._wakeup_inflight
            assert "char_alpha" not in bg._transit_deferred_promise_chars
            assert "char_alpha" not in bg._pending_promise_recheck_chars

            # 4. Encounter pending arrival removed for alpha; beta preserved
            rem_enc = encounter_svc._pending_by_room.get("home_living", [])
            assert [e.character_id for e in rem_enc] == ["char_beta"]

        _run_on_client_loop(client, _verify_alpha_teardown)

        # Now disable char_beta via PUT /api/characters/char_beta WITHOUT room_id in body!
        put_resp = client.put(
            "/api/characters/char_beta",
            json={"enabled": False},
            headers=headers,
        )
        assert put_resp.status_code == 200, put_resp.text
        assert put_resp.json()["enabled"] is False
        assert put_resp.json()["transit"] is None

        async def _verify_beta_put_teardown() -> None:
            assert container.transit_service.get_transit("char_beta") is None
            p_beta = await get_user_promise(container.db, "prm_beta_1")
            assert p_beta is not None and p_beta["status"] == "cancelled_by_user"
            assert p_beta["last_error"] == "character_disabled"
            assert "char_beta" not in bg._pending_schedule_arrivals
            assert encounter_svc._pending_by_room.get("home_living") is None

        _run_on_client_loop(client, _verify_beta_put_teardown)
        assert ("char_beta", "角色已停用") in directed_spy.calls
        assert "char_beta" in qq_spy.disabled_chars
        assert ("character.enabled_changed", {"character_id": "char_beta", "enabled": False}) in ws_rec.events

        # Clean up timers before exit
        _run_on_client_loop(client, lambda: encounter_svc.shutdown())


def test_cancel_pending_user_promises_for_character_direct_sanitization(tmp_path: Path) -> None:
    app = create_app(Settings(data_dir=tmp_path / "promise_unit", admin_password=STRONG_PASSWORD))
    with TestClient(app) as client:
        db = app.state.container.db
        now_utc = datetime.now(timezone.utc)
        future_iso = (now_utc + timedelta(minutes=40)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")

        async def _run() -> None:
            await upsert_user_promises(
                db,
                character_id="char_p",
                new_promises=[
                    {
                        "id": "prm_direct_1",
                        "trigger_at_utc": future_iso,
                        "purpose": "喝温水",
                        "local_date": "2026-06-01",
                    }
                ],
                now_utc=now_utc,
            )
            assert await cancel_pending_user_promises_for_character(db, "") == []
            # Arbitrary untrusted prose must sanitize strictly to fallback 'character_disabled'
            cancelled = await cancel_pending_user_promises_for_character(
                db,
                "char_p",
                reason="arbitrary private note 12345",
                now_utc=now_utc,
            )
            assert len(cancelled) == 1
            assert cancelled[0]["id"] == "prm_direct_1"
            assert cancelled[0]["status"] == "cancelled_by_user"
            assert cancelled[0]["last_error"] == "character_disabled"
            assert await list_pending_user_promises(db, character_id="char_p") == []

        _run_on_client_loop(client, _run)


# ---------------------------------------------------------------------------
# 3. Leak 1: turn_orchestrator.py — phone:dm 409, phone:group filter, regenerate, recovery
# ---------------------------------------------------------------------------


def test_leak1_phone_dm_group_regenerate_and_reenable_recovery(tmp_path: Path) -> None:
    app = create_app(Settings(data_dir=tmp_path / "leak1_chat", admin_password=STRONG_PASSWORD))
    with TestClient(app) as client:
        headers = _login(client)
        container = app.state.container
        fake_llm = _FakeReplyLLMClient("收到消息啦！")
        container.llm_client = fake_llm
        container.turn_orchestrator.llm_client = fake_llm
        # Disable AirCoordinator in this test so initial 2-char group turn deterministically gets both replies
        container.turn_orchestrator.air_coordinator = None

        _create_char(client, headers, char_id="char_alpha", name="测试居民甲", room_id="home_char_a_bedroom")
        _create_char(client, headers, char_id="char_beta", name="测试居民乙", room_id="home_char_b_bedroom")

        # Put user in home_living (different room from both characters)
        _run_on_client_loop(client, lambda: container.db.set_config("user_room_id", "home_living"))

        # Send one normal DM + one group turn while both are enabled to create historical messages
        dm_ok = client.post(
            "/api/chat/send",
            json={
                "channel": "phone",
                "room_key": "phone:dm:char_alpha",
                "visible_char_ids": ["char_alpha"],
                "content": "停用前打个招呼",
            },
            headers=headers,
        )
        assert dm_ok.status_code == 200, dm_ok.text
        dm_events = _parse_sse_events(dm_ok.text)
        dm_user_msg_id = next(e["message_id"] for e in dm_events if e["type"] == "user_saved")
        dm_char_msg_id = next(e["message_id"] for e in dm_events if e["type"] == "character_done")

        grp_ok = client.post(
            "/api/chat/send",
            json={
                "channel": "phone",
                "room_key": "phone:group",
                "visible_char_ids": ["char_alpha", "char_beta"],
                "content": "群里聊聊",
            },
            headers=headers,
        )
        assert grp_ok.status_code == 200, grp_ok.text
        grp_events = _parse_sse_events(grp_ok.text)
        grp_user_msg_id = next(e["message_id"] for e in grp_events if e["type"] == "user_saved")
        grp_alpha_msg_id = next(
            e["message_id"]
            for e in grp_events
            if e["type"] == "character_done" and e.get("character_id") == "char_alpha"
        )

        # Disable char_alpha
        off = client.patch("/api/characters/char_alpha/enabled", json={"enabled": False}, headers=headers)
        assert off.status_code == 200

        # (a) phone:dm:<disabled> -> 409 ERR_CHARACTER_DISABLED (zero message saved)
        dm_blocked = client.post(
            "/api/chat/send",
            json={
                "channel": "phone",
                "room_key": "phone:dm:char_alpha",
                "visible_char_ids": ["char_alpha"],
                "content": "停用后尝试私聊",
            },
            headers=headers,
        )
        assert dm_blocked.status_code == 409, dm_blocked.text
        assert dm_blocked.json()["error"]["code"] == "ERR_CHARACTER_DISABLED"
        assert dm_blocked.json()["error"]["detail"]["character_id"] == "char_alpha"

        # (b) Even if user moves into char_alpha's room, phone:dm still returns ERR_CHARACTER_DISABLED
        #     (never misreports ERR_CHARACTER_IN_SAME_ROOM for an archived character!)
        _run_on_client_loop(client, lambda: container.db.set_config("user_room_id", "home_char_a_bedroom"))
        dm_same_room_blocked = client.post(
            "/api/chat/send",
            json={
                "channel": "phone",
                "room_key": "phone:dm:char_alpha",
                "visible_char_ids": ["char_alpha"],
                "content": "同房间停用私聊",
            },
            headers=headers,
        )
        assert dm_same_room_blocked.status_code == 409, dm_same_room_blocked.text
        assert dm_same_room_blocked.json()["error"]["code"] == "ERR_CHARACTER_DISABLED"
        _run_on_client_loop(client, lambda: container.db.set_config("user_room_id", "home_living"))

        # (c) Regenerating disabled char_alpha's DM reply or DM user message -> 409 ERR_CHARACTER_DISABLED
        #     AND historical messages remain untouched (recalled_at IS NULL)!
        regen_char_blocked = client.post(
            f"/api/chat/messages/{dm_char_msg_id}/regenerate",
            headers=headers,
        )
        assert regen_char_blocked.status_code == 409, regen_char_blocked.text
        assert regen_char_blocked.json()["error"]["code"] == "ERR_CHARACTER_DISABLED"

        regen_user_dm_blocked = client.post(
            f"/api/chat/messages/{dm_user_msg_id}/regenerate",
            headers=headers,
        )
        assert regen_user_dm_blocked.status_code == 409, regen_user_dm_blocked.text
        assert regen_user_dm_blocked.json()["error"]["code"] == "ERR_CHARACTER_DISABLED"

        async def _assert_not_recalled(mid: int) -> None:
            row = await container.db.fetchone(
                "SELECT recalled_at FROM timeline_messages WHERE id = ?",
                (mid,),
            )
            assert row is not None and row["recalled_at"] is None

        _run_on_client_loop(client, lambda: _assert_not_recalled(dm_char_msg_id))

        # (d) phone:group with [char_alpha (disabled), char_beta (enabled)] filters out char_alpha
        calls_before = len(fake_llm.stream_calls)
        grp_filtered = client.post(
            "/api/chat/send",
            json={
                "channel": "phone",
                "room_key": "phone:group",
                "visible_char_ids": ["char_alpha", "char_beta"],
                "content": "现在群里还有谁在呀？",
            },
            headers=headers,
        )
        assert grp_filtered.status_code == 200, grp_filtered.text
        grp_filtered_events = _parse_sse_events(grp_filtered.text)
        speakers = [e["character_id"] for e in grp_filtered_events if e["type"] == "character_done"]
        assert speakers == ["char_beta"]
        user_saved_evt = next(e for e in grp_filtered_events if e["type"] == "user_saved")
        assert user_saved_evt["message"]["visible_char_ids"] == ["char_beta"]
        assert len(fake_llm.stream_calls) == calls_before + 1

        # (e) Regenerating group user message preserves archived char_alpha's historical reply intact
        #     and only regenerates enabled char_beta!
        regen_grp_ok = client.post(
            f"/api/chat/messages/{grp_user_msg_id}/regenerate",
            headers=headers,
        )
        assert regen_grp_ok.status_code == 200, regen_grp_ok.text
        regen_grp_events = _parse_sse_events(regen_grp_ok.text)
        assert [e["character_id"] for e in regen_grp_events if e["type"] == "character_done"] == ["char_beta"]
        _run_on_client_loop(client, lambda: _assert_not_recalled(grp_alpha_msg_id))

        # (f) Disable char_beta too -> phone:group all disabled returns 409 ERR_NO_ENABLED_CHARACTER
        assert client.patch("/api/characters/char_beta/enabled", json={"enabled": False}, headers=headers).status_code == 200
        grp_all_off = client.post(
            "/api/chat/send",
            json={
                "channel": "phone",
                "room_key": "phone:group",
                "visible_char_ids": ["char_alpha", "char_beta"],
                "content": "全员停用测试",
            },
            headers=headers,
        )
        assert grp_all_off.status_code == 409, grp_all_off.text
        assert grp_all_off.json()["error"]["code"] == "ERR_NO_ENABLED_CHARACTER"

        regen_all_off = client.post(
            f"/api/chat/messages/{grp_user_msg_id}/regenerate",
            headers=headers,
        )
        assert regen_all_off.status_code == 409, regen_all_off.text
        assert regen_all_off.json()["error"]["code"] == "ERR_NO_ENABLED_CHARACTER"

        # (g) Re-enable char_alpha -> seamless recovery; old messages intact + new DM works!
        assert client.patch("/api/characters/char_alpha/enabled", json={"enabled": True}, headers=headers).status_code == 200
        dm_recovered = client.post(
            "/api/chat/send",
            json={
                "channel": "phone",
                "room_key": "phone:dm:char_alpha",
                "visible_char_ids": ["char_alpha"],
                "content": "重新启用后再聊",
            },
            headers=headers,
        )
        assert dm_recovered.status_code == 200, dm_recovered.text
        rec_events = _parse_sse_events(dm_recovered.text)
        assert [e["character_id"] for e in rec_events if e["type"] == "character_done"] == ["char_alpha"]

        tl = client.get("/api/chat/timeline", params={"room_key": "phone:dm:char_alpha"}, headers=headers)
        assert tl.status_code == 200
        contents = [m["content"] for m in tl.json()["messages"]]
        assert "停用前打个招呼" in contents
        assert "重新启用后再聊" in contents
        assert "停用后尝试私聊" not in contents

        _run_on_client_loop(client, lambda: container.turn_orchestrator.flush_post_turn_tasks(timeout=2.0))


# ---------------------------------------------------------------------------
# 4. Leak 2: transit_service.py — initial check & Phase 3 final sync gate
# ---------------------------------------------------------------------------


def test_leak2_transit_start_walk_blocks_disabled_initial_and_phase3_race(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RP_TOWN_WALK_SECONDS_PER_HOP", "10")
    app = create_app(
        Settings(
            data_dir=tmp_path / "leak2_transit",
            admin_password=STRONG_PASSWORD,
            walk_seconds_per_hop=10.0,
        )
    )
    with TestClient(app) as client:
        headers = _login(client)
        container = app.state.container
        transit: CharacterTransitService = container.transit_service

        _create_char(client, headers, char_id="char_walker", name="步行测试员", room_id="home_char_a_bedroom")

        # 1. Disable first -> initial check in start_walk returns None immediately
        assert client.patch("/api/characters/char_walker/enabled", json={"enabled": False}, headers=headers).status_code == 200

        async def _check_initial_blocked() -> None:
            res = await transit.start_walk("char_walker", "home_char_a_bedroom", "home_living", source="schedule")
            assert res is None
            assert transit.get_transit("char_walker") is None

        _run_on_client_loop(client, _check_initial_blocked)

        # 2. Re-enable -> simulate concurrent DB disable during Phase 2 (_evaluate_neatness_safe)
        #    WITHOUT calling invalidate_pending_walks, proving Phase 3 final gate catches c.enabled == 0!
        assert client.patch("/api/characters/char_walker/enabled", json={"enabled": True}, headers=headers).status_code == 200

        orig_eval = transit._evaluate_neatness_safe

        async def _disable_mid_phase2(char_id: str, from_geo: Any, to_geo: Any, *, source: str = "schedule") -> Any:
            await container.db.execute_write(
                "UPDATE characters SET enabled = 0 WHERE id = ?",
                (char_id,),
            )
            return None

        transit._evaluate_neatness_safe = _disable_mid_phase2  # type: ignore[method-assign]
        try:
            async def _check_phase3_blocked() -> None:
                res = await transit.start_walk("char_walker", "home_char_a_bedroom", "home_living", source="schedule")
                assert res is None
                assert transit.get_transit("char_walker") is None

            _run_on_client_loop(client, _check_phase3_blocked)
        finally:
            transit._evaluate_neatness_safe = orig_eval  # type: ignore[method-assign]

        # 3. Re-enable again -> start_walk succeeds cleanly
        assert client.patch("/api/characters/char_walker/enabled", json={"enabled": True}, headers=headers).status_code == 200

        async def _check_reenabled_walk() -> None:
            res = await transit.start_walk("char_walker", "home_char_a_bedroom", "home_living", source="schedule")
            assert isinstance(res, dict) and res.get("walk_id")
            assert transit.get_transit("char_walker") is not None
            await transit.cancel_walk("char_walker", broadcast=False)

        _run_on_client_loop(client, _check_reenabled_walk)


# ---------------------------------------------------------------------------
# 5. Leak 3: schedule API & ScheduleService guards + companion identity isolation
# ---------------------------------------------------------------------------


def test_leak3_schedule_generate_invite_revisor_and_companion_index(tmp_path: Path) -> None:
    app = create_app(Settings(data_dir=tmp_path / "leak3_sched", admin_password=STRONG_PASSWORD))
    with TestClient(app) as client:
        headers = _login(client)
        container = app.state.container

        _create_char(
            client,
            headers,
            char_id="char_alpha",
            name="测试居民甲",
            aliases=["甲同学"],
            room_id="home_char_a_bedroom",
        )
        _create_char(
            client,
            headers,
            char_id="char_beta",
            name="测试居民乙",
            aliases=["乙同学"],
            room_id="home_char_b_bedroom",
        )

        # Disable char_alpha
        assert client.patch("/api/characters/char_alpha/enabled", json={"enabled": False}, headers=headers).status_code == 200

        # 1. POST /api/schedules/generate for disabled char -> 409 ERR_CHARACTER_DISABLED
        gen_resp = client.post(
            "/api/schedules/generate",
            json={"character_id": "char_alpha", "date": "2099-06-02"},
            headers=headers,
        )
        assert gen_resp.status_code == 409, gen_resp.text
        assert gen_resp.json()["error"]["code"] == "ERR_CHARACTER_DISABLED"

        # 2. POST /api/schedules/invite & /api/schedule/invite for disabled char -> 409 ERR_CHARACTER_DISABLED
        for path in ("/api/schedules/invite", "/api/schedule/invite"):
            inv_resp = client.post(
                path,
                json={"character_id": "char_alpha", "date": "2099-06-02", "hour": 15, "activity": "一起喝茶"},
                headers=headers,
            )
            assert inv_resp.status_code == 409, inv_resp.text
            assert inv_resp.json()["error"]["code"] == "ERR_CHARACTER_DISABLED"

        # 3. ScheduleService direct guards + _load_character_identity_index(enabled_only=True vs False)
        async def _check_service_and_index() -> None:
            svc = ScheduleService(
                db=container.db,
                settings=container.settings,
                llm_client=container.llm_client,
            )

            with pytest.raises(AppError) as exc_gen:
                await svc.generate_daily_schedule("char_alpha", local_date="2099-06-02")
            assert exc_gen.value.status_code == 409
            assert exc_gen.value.code == "ERR_CHARACTER_DISABLED"

            rev_res = await svc.revise_from_interaction(
                "char_alpha",
                "待会儿下午三点一起去客厅喝茶吧，顺便到时候提醒我",
                reply_content="好的，我三点去客厅等你！",
                channel="phone",
            )
            assert rev_res["revised"] is False
            assert rev_res["skipped_reason"] == "character_disabled"

            idx_enabled = await _load_character_identity_index(container.db, enabled_only=True)
            assert "char_alpha" not in idx_enabled["by_id"]
            assert "测试居民甲".lower() not in idx_enabled["token_to_id"]
            assert "甲同学".lower() not in idx_enabled["token_to_id"]
            assert "char_beta" in idx_enabled["by_id"]
            assert idx_enabled["token_to_id"]["测试居民乙".lower()] == "char_beta"
            assert idx_enabled["token_to_id"]["乙同学".lower()] == "char_beta"

            # Default enabled_only=False keeps historical display compatibility
            idx_all = await _load_character_identity_index(container.db)
            assert "char_alpha" in idx_all["by_id"]
            assert idx_all["token_to_id"]["测试居民甲".lower()] == "char_alpha"
            assert "char_beta" in idx_all["by_id"]

        _run_on_client_loop(client, _check_service_and_index)


# ---------------------------------------------------------------------------
# 6. Leak 5: background_life minute_sync & _process_due_user_promises skip disabled
# ---------------------------------------------------------------------------


def test_leak5_background_life_minute_sync_and_promises_ignore_disabled_character(tmp_path: Path) -> None:
    app = create_app(Settings(data_dir=tmp_path / "leak5_bg", admin_password=STRONG_PASSWORD))
    with TestClient(app) as client:
        headers = _login(client)
        container = app.state.container

        _create_char(client, headers, char_id="char_alpha", name="测试居民甲", room_id="home_char_a_bedroom")
        _create_char(client, headers, char_id="char_beta", name="测试居民乙", room_id="home_char_b_bedroom")

        # Disable char_alpha
        assert client.patch("/api/characters/char_alpha/enabled", json={"enabled": False}, headers=headers).status_code == 200

        fixed_local = datetime(2026, 6, 1, 14, 15, 0, tzinfo=timezone(timedelta(hours=8)))
        fixed_utc = fixed_local.astimezone(timezone.utc)
        now_iso = utc_now_iso()

        class _SpyProactiveEngine:
            def __init__(self) -> None:
                self.seen_chars: list[str] = []

            async def precheck_opportunity(self, *, character_id: str, **kwargs: Any) -> dict[str, Any]:
                self.seen_chars.append(character_id)
                return {"allowed": False, "gate": "test_spy", "reason": "spy"}

            async def evaluate_opportunity(self, opp: Any, **kwargs: Any) -> dict[str, Any]:
                self.seen_chars.append(str(getattr(opp, "character_id", "")))
                return {"allowed": False, "action": "skipped", "reason": "spy"}

        spy_engine = _SpyProactiveEngine()

        async def _seed_and_run_minute_sync() -> None:
            await container.db.set_config("user_room_id", "home_kitchen")
            # Insert a planned slot for BOTH disabled char_alpha and enabled char_beta at 14:00 -> home_living
            async with container.db.write_transaction() as conn:
                for cid in ("char_alpha", "char_beta"):
                    await conn.execute(
                        """
                        INSERT INTO schedule_slots (
                          character_id, local_date, hour, start_minute, duration_minutes,
                          room_id, activity, detail_note, companion_with_json,
                          status, source, locked_by_user, updated_at
                        )
                        VALUES (?, '2026-06-01', 14, 0, 60,
                                'home_living', '午后看杂志', '', '[]',
                                'planned', 'daily_gen', 0, ?)
                        """,
                        (cid, now_iso),
                    )
            # Bypass API to seed a due pending promise directly for disabled char_alpha
            due_iso = (fixed_utc - timedelta(minutes=2)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
            await upsert_user_promises(
                container.db,
                character_id="char_alpha",
                new_promises=[
                    {
                        "id": "prm_disabled_due",
                        "trigger_at_utc": due_iso,
                        "purpose": "停用角色不应触发的提醒",
                        "local_date": "2026-06-01",
                    }
                ],
                now_utc=fixed_utc - timedelta(minutes=5),
            )

            sched_svc = ScheduleService(
                db=container.db,
                settings=container.settings,
                llm_client=container.llm_client,
            )
            bg = BackgroundLifeScheduler(
                db=container.db,
                settings=container.settings,
                schedule_service=sched_svc,
                proactive_engine=spy_engine,
            )
            res = await bg.run_minute_sync_tick(now=fixed_local)

            # Enabled char_beta moved & advanced; disabled char_alpha stayed untouched!
            st_a = await container.db.fetchone(
                "SELECT room_id FROM character_states WHERE character_id = 'char_alpha'"
            )
            st_b = await container.db.fetchone(
                "SELECT room_id FROM character_states WHERE character_id = 'char_beta'"
            )
            assert st_a["room_id"] == "home_char_a_bedroom"
            assert st_b["room_id"] == "home_living"

            slot_a = await container.db.fetchone(
                "SELECT status FROM schedule_slots WHERE character_id = 'char_alpha' AND hour = 14"
            )
            slot_b = await container.db.fetchone(
                "SELECT status FROM schedule_slots WHERE character_id = 'char_beta' AND hour = 14"
            )
            assert slot_a["status"] == "planned"
            assert slot_b["status"] == "in_progress"

            # Disabled char_alpha's due promise was skipped and NEVER reached proactive_engine!
            assert "char_alpha" not in spy_engine.seen_chars
            assert any(
                item.get("promise_id") == "prm_disabled_due" and item.get("reason") == "character_disabled"
                for item in res["user_promises"]
            )

        _run_on_client_loop(client, _seed_and_run_minute_sync)


# ---------------------------------------------------------------------------
# 7. P1-2a: Archived message recall & generate-image protection (DM + group)
# ---------------------------------------------------------------------------


def test_p1_2a_recall_and_generate_image_protect_archived_messages(tmp_path: Path) -> None:
    app = create_app(Settings(data_dir=tmp_path / "p1_2a_recall_img", admin_password=STRONG_PASSWORD))
    with TestClient(app) as client:
        headers = _login(client)
        container = app.state.container
        fake_llm = _FakeReplyLLMClient("历史消息回复！")
        container.llm_client = fake_llm
        container.turn_orchestrator.llm_client = fake_llm
        container.turn_orchestrator.air_coordinator = None
        assert container.image_gen_service is not None

        _create_char(client, headers, char_id="char_alpha", name="测试居民甲", room_id="home_char_a_bedroom")
        _create_char(client, headers, char_id="char_beta", name="测试居民乙", room_id="home_char_b_bedroom")
        _run_on_client_loop(client, lambda: container.db.set_config("user_room_id", "home_living"))

        dm_resp = client.post(
            "/api/chat/send",
            json={
                "channel": "phone",
                "room_key": "phone:dm:char_alpha",
                "visible_char_ids": ["char_alpha"],
                "content": "封存前私聊消息",
            },
            headers=headers,
        )
        assert dm_resp.status_code == 200, dm_resp.text
        dm_events = _parse_sse_events(dm_resp.text)
        dm_user_id = next(e["message_id"] for e in dm_events if e["type"] == "user_saved")
        dm_char_id = next(e["message_id"] for e in dm_events if e["type"] == "character_done")

        grp_resp = client.post(
            "/api/chat/send",
            json={
                "channel": "phone",
                "room_key": "phone:group",
                "visible_char_ids": ["char_alpha", "char_beta"],
                "content": "封存前群聊消息",
            },
            headers=headers,
        )
        assert grp_resp.status_code == 200, grp_resp.text
        grp_events = _parse_sse_events(grp_resp.text)
        grp_user_id = next(e["message_id"] for e in grp_events if e["type"] == "user_saved")
        grp_alpha_id = next(
            e["message_id"]
            for e in grp_events
            if e["type"] == "character_done" and e.get("character_id") == "char_alpha"
        )
        grp_beta_id = next(
            e["message_id"]
            for e in grp_events
            if e["type"] == "character_done" and e.get("character_id") == "char_beta"
        )

        # Disable char_alpha
        assert client.patch("/api/characters/char_alpha/enabled", json={"enabled": False}, headers=headers).status_code == 200

        # Recall on phone:dm:{disabled} (user or char msg) or disabled char's group reply -> 409 ERR_CHARACTER_DISABLED
        for mid in (dm_user_id, dm_char_id, grp_alpha_id):
            rec_resp = client.post(f"/api/chat/messages/{mid}/recall", json={"recall_pair": True}, headers=headers)
            assert rec_resp.status_code == 409, rec_resp.text
            assert rec_resp.json()["error"]["code"] == "ERR_CHARACTER_DISABLED"

        # Generate-image on phone:dm:{disabled} or disabled char's group reply -> 409 ERR_CHARACTER_DISABLED
        for mid in (dm_char_id, grp_alpha_id):
            img_resp = client.post(f"/api/chat/messages/{mid}/generate-image", json={"mode": "auto"}, headers=headers)
            assert img_resp.status_code == 409, img_resp.text
            assert img_resp.json()["error"]["code"] == "ERR_CHARACTER_DISABLED"

        # Recall group user message with recall_pair=True -> recalls user + enabled char_beta ONLY;
        # preserves disabled char_alpha's reply intact and does NOT bump char_alpha's input_epoch!
        async def _get_epoch(cid: str) -> int:
            row = await container.db.fetchone(
                "SELECT input_epoch FROM character_states WHERE character_id = ?",
                (cid,),
            )
            return int(row["input_epoch"]) if row is not None else -1

        alpha_epoch_before = _run_on_client_loop(client, lambda: _get_epoch("char_alpha"))

        grp_recall = client.post(
            f"/api/chat/messages/{grp_user_id}/recall",
            json={"recall_pair": True},
            headers=headers,
        )
        assert grp_recall.status_code == 200, grp_recall.text
        recalled_ids = set(grp_recall.json()["recalled_ids"])
        assert grp_user_id in recalled_ids
        assert grp_beta_id in recalled_ids
        assert grp_alpha_id not in recalled_ids

        async def _verify_preserved() -> None:
            for mid in (dm_user_id, dm_char_id, grp_alpha_id):
                row = await container.db.fetchone(
                    "SELECT recalled_at FROM timeline_messages WHERE id = ?",
                    (mid,),
                )
                assert row is not None and row["recalled_at"] is None
            assert await _get_epoch("char_alpha") == alpha_epoch_before

        _run_on_client_loop(client, _verify_preserved)
        _run_on_client_loop(client, lambda: container.turn_orchestrator.flush_post_turn_tasks(timeout=2.0))


# ---------------------------------------------------------------------------
# 8. P1-2b: Manual schedule edits on disabled character never mutate state
# ---------------------------------------------------------------------------


def test_p1_2b_manual_schedule_edits_on_disabled_character_do_not_mutate_state(tmp_path: Path) -> None:
    app = create_app(Settings(data_dir=tmp_path / "p1_2b_sched_manual", admin_password=STRONG_PASSWORD))
    with TestClient(app) as client:
        headers = _login(client)
        container = app.state.container
        ws_rec = _WsRecorder()
        container.ws_hub = ws_rec

        _create_char(client, headers, char_id="char_alpha", name="测试居民甲", room_id="home_char_a_bedroom")
        assert client.patch("/api/characters/char_alpha/enabled", json={"enabled": False}, headers=headers).status_code == 200
        ws_rec.events.clear()

        fixed_local = datetime(2026, 6, 1, 14, 15, 0, tzinfo=timezone(timedelta(hours=8)))
        now_iso = utc_now_iso()

        async def _run_manual_edits() -> None:
            async with container.db.write_transaction() as conn:
                await conn.execute(
                    "UPDATE character_states SET sleep_state = 'asleep', activity_text = '封存前午睡' "
                    "WHERE character_id = 'char_alpha'"
                )
                cur = await conn.execute(
                    """
                    INSERT INTO schedule_slots (
                      character_id, local_date, hour, start_minute, duration_minutes,
                      room_id, activity, detail_note, companion_with_json,
                      status, source, locked_by_user, updated_at
                    )
                    VALUES ('char_alpha', '2026-06-01', 14, 0, 60,
                            'home_char_a_bedroom', '午睡', '', '[]',
                            'planned', 'daily_gen', 0, ?)
                    """,
                    (now_iso,),
                )
                slot_id = int(cur.lastrowid)

            svc = ScheduleService(
                db=container.db,
                settings=container.settings,
                llm_client=container.llm_client,
                ws_hub=ws_rec,
            )

            # 1. patch_slot on today's active hour -> updates slot, leaves archived character_states frozen!
            patched = await svc.patch_slot(
                slot_id,
                {"room_id": "home_living", "activity": "整理花盆"},
                now=fixed_local,
            )
            assert patched["room_id"] == "home_living"
            assert patched["activity"] == "整理花盆"

            # 2. split_hour on today's active hour -> splits slot, leaves archived character_states frozen!
            split_slots = await svc.split_hour(
                "char_alpha",
                "2026-06-01",
                14,
                mode="split_at",
                split_at_minute=30,
                second_room_id="home_kitchen",
                second_activity="泡茶",
                now=fixed_local,
            )
            assert len(split_slots) == 2

            # 3. merge_hour on today's active hour -> merges slot, leaves archived character_states frozen!
            merged = await svc.merge_hour("char_alpha", "2026-06-01", 14, now=fixed_local)
            assert merged["duration_minutes"] == 60

            st = await container.db.fetchone(
                "SELECT room_id, activity_text, sleep_state FROM character_states WHERE character_id = 'char_alpha'"
            )
            assert st is not None
            assert st["room_id"] == "home_char_a_bedroom"
            assert st["activity_text"] == "封存前午睡"
            assert st["sleep_state"] == "asleep"

            emitted_types = [evt_type for evt_type, _payload in ws_rec.events]
            assert "character.moved" not in emitted_types
            assert "character.woke_up" not in emitted_types

        _run_on_client_loop(client, _run_manual_edits)


# ---------------------------------------------------------------------------
# 9. P1-3: Concurrent PATCH /enabled disable -> re-enable serialized cleanly
# ---------------------------------------------------------------------------


def test_p1_3_concurrent_disable_and_reenable_serialized_without_ws_inversion(tmp_path: Path) -> None:
    app = create_app(Settings(data_dir=tmp_path / "p1_3_concurrent", admin_password=STRONG_PASSWORD))
    with TestClient(app) as client:
        headers = _login(client)
        container = app.state.container
        ws_rec = _WsRecorder()
        container.ws_hub = ws_rec

        _create_char(client, headers, char_id="char_alpha", name="测试居民甲", room_id="home_char_a_bedroom")

        async def _run_concurrent() -> None:
            entered_teardown = asyncio.Event()
            release_teardown = asyncio.Event()

            class _SlowQqBridgeSpy:
                async def on_character_disabled(self, _cid: str) -> None:
                    entered_teardown.set()
                    await release_teardown.wait()

            container.qq_bridge_service = _SlowQqBridgeSpy()

            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
                task_off = asyncio.create_task(
                    ac.patch("/api/characters/char_alpha/enabled", json={"enabled": False}, headers=headers)
                )
                await asyncio.wait_for(entered_teardown.wait(), timeout=2.0)

                task_on = asyncio.create_task(
                    ac.patch("/api/characters/char_alpha/enabled", json={"enabled": True}, headers=headers)
                )
                # Request 2 MUST wait for Request 1's per-character lock before mutating/broadcasting
                await asyncio.sleep(0.05)
                assert not task_on.done()

                release_teardown.set()
                resp_off, resp_on = await asyncio.gather(task_off, task_on)
                assert resp_off.status_code == 200 and resp_off.json()["enabled"] is False
                assert resp_on.status_code == 200 and resp_on.json()["enabled"] is True

            row = await container.db.fetchone("SELECT enabled FROM characters WHERE id = 'char_alpha'")
            assert row is not None and bool(row["enabled"]) is True

            enabled_events = [
                payload for evt_type, payload in ws_rec.events if evt_type == "character.enabled_changed"
            ]
            assert enabled_events == [
                {"character_id": "char_alpha", "enabled": False},
                {"character_id": "char_alpha", "enabled": True},
            ]

        _run_on_client_loop(client, _run_concurrent)


# ---------------------------------------------------------------------------
# 10. P2-2: in_person regenerate filtering, single-turn guard & DM run cancel
# ---------------------------------------------------------------------------


def test_p2_2_in_person_regenerate_filters_disabled_and_disable_stops_inflight_dm_run(
    tmp_path: Path,
) -> None:
    app = create_app(Settings(data_dir=tmp_path / "p2_2_orch_guard", admin_password=STRONG_PASSWORD))
    with TestClient(app) as client:
        headers = _login(client)
        container = app.state.container
        fake_llm = _FakeReplyLLMClient("在客厅聊得真开心！")
        container.llm_client = fake_llm
        container.turn_orchestrator.llm_client = fake_llm
        container.turn_orchestrator.air_coordinator = None

        _create_char(client, headers, char_id="char_alpha", name="测试居民甲", room_id="home_living")
        _create_char(client, headers, char_id="char_beta", name="测试居民乙", room_id="home_living")
        _run_on_client_loop(client, lambda: container.db.set_config("user_room_id", "home_living"))

        # 1. in_person chat with both chars present -> disable alpha -> regenerate beta's reply
        ip_resp = client.post(
            "/api/chat/send",
            json={
                "channel": "in_person",
                "room_key": "room:home_living",
                "room_id": "home_living",
                "visible_char_ids": ["char_alpha", "char_beta"],
                "content": "客厅里一起聊会儿天",
            },
            headers=headers,
        )
        assert ip_resp.status_code == 200, ip_resp.text
        ip_events = _parse_sse_events(ip_resp.text)
        beta_msg_id = next(
            e["message_id"]
            for e in ip_events
            if e["type"] == "character_done" and e.get("character_id") == "char_beta"
        )

        assert client.patch("/api/characters/char_alpha/enabled", json={"enabled": False}, headers=headers).status_code == 200

        regen_resp = client.post(f"/api/chat/messages/{beta_msg_id}/regenerate", headers=headers)
        assert regen_resp.status_code == 200, regen_resp.text
        regen_events = _parse_sse_events(regen_resp.text)
        regen_done = next(e for e in regen_events if e["type"] == "character_done")
        assert regen_done["character_id"] == "char_beta"
        assert "char_beta" in regen_done["message"]["visible_char_ids"]
        assert "char_alpha" not in regen_done["message"]["visible_char_ids"]

        # 2. Direct _execute_single_character_turn fallback guard for disabled char_alpha
        async def _check_single_turn_guard() -> None:
            calls_before = len(fake_llm.stream_calls)
            outcome: dict[str, Any] = {}
            evts: list[dict[str, Any]] = []
            async for evt in container.turn_orchestrator._execute_single_character_turn(
                char_id="char_alpha",
                channel="phone",
                room_key="phone:dm:char_alpha",
                room_id=None,
                visible_char_ids=["char_alpha"],
                extra_dynamic=None,
                cancel_event=asyncio.Event(),
                is_followup=False,
                outcome=outcome,
            ):
                evts.append(evt)
            assert outcome.get("aborted") is True
            assert evts == []
            assert len(fake_llm.stream_calls) == calls_before

        _run_on_client_loop(client, _check_single_turn_guard)

        # 3. Re-enable alpha in another room -> start in-flight phone DM stream -> disable cancels it immediately
        assert client.patch("/api/characters/char_alpha/enabled", json={"enabled": True}, headers=headers).status_code == 200
        _run_on_client_loop(
            client,
            lambda: container.db.execute_write(
                "UPDATE character_states SET room_id = 'home_char_a_bedroom' WHERE character_id = 'char_alpha'"
            ),
        )

        async def _check_disable_cancels_inflight_dm_run() -> None:
            stream_started = asyncio.Event()

            class _GatedStreamLLM(_FakeReplyLLMClient):
                async def stream_chat(
                    self,
                    *,
                    cancel_event: asyncio.Event | None = None,
                    **kwargs: Any,
                ) -> AsyncIterator[LLMStreamChunk]:
                    stream_started.set()
                    yield LLMStreamChunk(kind="content", delta="正在说一半…")
                    while cancel_event is None or not cancel_event.is_set():
                        await asyncio.sleep(0.01)
                    raise asyncio.CancelledError("stopped by disable")

            gated_llm = _GatedStreamLLM()
            container.llm_client = gated_llm
            container.turn_orchestrator.llm_client = gated_llm
            # Disable phone debounce here so the DM stream begins immediately for mid-stream disable testing.
            await container.db.set_config("phone_debounce_enabled", False)

            run, _queue = await container.turn_orchestrator.start_send_turn(
                channel="phone",
                room_key="phone:dm:char_alpha",
                visible_char_ids=["char_alpha"],
                content="生成途中立刻停用",
            )
            await asyncio.wait_for(stream_started.wait(), timeout=2.0)

            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
                off_resp = await ac.patch(
                    "/api/characters/char_alpha/enabled",
                    json={"enabled": False},
                    headers=headers,
                )
                assert off_resp.status_code == 200
                assert off_resp.json()["enabled"] is False

            await asyncio.wait_for(run.done_event.wait(), timeout=2.0)
            assert run.stopped is True
            char_msgs = await container.db.fetchall(
                "SELECT id FROM timeline_messages WHERE room_key = 'phone:dm:char_alpha' "
                "AND sender_type = 'character' AND recalled_at IS NULL"
            )
            assert char_msgs == []

        _run_on_client_loop(client, _check_disable_cancels_inflight_dm_run)
        _run_on_client_loop(client, lambda: container.turn_orchestrator.flush_post_turn_tasks(timeout=2.0))
