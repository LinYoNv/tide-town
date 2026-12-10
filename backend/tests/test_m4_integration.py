"""Full-stack M4 integration tests via real `create_app()` assembly.

External paid APIs (Fish Audio TTS, LLM upstreams, ntfy webhook server) are stubbed
via `respx` ([STUB]); FastAPI app lifespan, auth, SQLite WAL/FKs, SecretManager,
TTSCacheService, PersonaJudge, PushDispatcher, ProactiveEngine, TurnOrchestrator,
PromptComposer, WireInspector, and BackgroundLifeScheduler all run for real.

Covers:
- Real `create_app()` container wiring & 100% 401 auth gate across all M4 routes
- M4-01 ~ M4-03: per-character voice binding, S2 adapt_tags code protection, sha256
  cache hit (0 external calls), Cache-Control: private, no-cache + ETag/304, strict
  supply vs auto-voice policy decoupling (manual works when auto off; auto only fires
  when enabled + matching channel), and cache clear triggering FK ON DELETE SET NULL + 404
- M4-04 ~ M4-05: real chat "晚安" triggers rest silence, non-rest local instruction
  unlocks without false trigger & cancels stale pending proactive records, approved
  proactive message reinjects timeline_messages(is_proactive=1) & dispatches ntfy,
  user reply "好呀" outbound WireSnapshot naturally includes the proactive message
  while preserving strict char_a / char_b isolation
- BackgroundLifeScheduler.run_tick(): schedule switch & idle-care proactive evaluation,
  PersonaJudge fail-closed, exception isolation, and /api/proactive/test-push
"""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, AsyncIterator
from zoneinfo import ZoneInfo

import httpx
import pytest
import respx
from httpx import ASGITransport, AsyncClient

from app.config import Settings
from app.db.crypto import ENC_PREFIX
from app.main import create_app
from app.proactive.dispatcher import PROACTIVE_CONFIG_KEY, USER_REST_SILENCE_KEY, PushDispatcher
from app.proactive.engine import ProactiveEngine
from app.tts.cache import TTS_CONFIG_KEY, TTSCacheService

TZ = ZoneInfo("Asia/Shanghai")


def _parse_sse_events(text: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for block in text.split("\n\n"):
        for line in block.splitlines():
            if line.startswith("data: "):
                raw = line[6:].strip()
                if raw:
                    events.append(json.loads(raw))
    return events


def _sse_openai_body(content: str, thought: str = "") -> bytes:
    chunks: list[str] = []
    if thought:
        chunks.append(
            "data: "
            + json.dumps(
                {"choices": [{"delta": {"reasoning_content": thought}, "finish_reason": None}]},
                ensure_ascii=False,
            )
            + "\n\n"
        )
    chunks.append(
        "data: "
        + json.dumps(
            {"choices": [{"delta": {"content": content}, "finish_reason": None}]},
            ensure_ascii=False,
        )
        + "\n\n"
    )
    chunks.append(
        "data: "
        + json.dumps(
            {
                "choices": [{"delta": {}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 115, "completion_tokens": 24, "total_tokens": 139},
            },
            ensure_ascii=False,
        )
        + "\n\n"
    )
    chunks.append("data: [DONE]\n\n")
    return "".join(chunks).encode("utf-8")


def _decode_request_body(request: httpx.Request) -> str:
    """Decode JSON request body (handling \\uXXXX escapes) for prompt-type classification."""
    try:
        payload = json.loads(request.content.decode("utf-8"))
        return json.dumps(payload, ensure_ascii=False)
    except Exception:
        return request.content.decode("utf-8", errors="ignore")


def _is_persona_judge_request(request: httpx.Request) -> bool:
    """Identify PersonaJudge quality-gate requests."""
    decoded = _decode_request_body(request)
    return "主动消息质检裁判" in decoded or "只读评审" in decoded


def _is_daily_diary_request(request: httpx.Request) -> bool:
    """Identify BackstageService.generate_daily_diary (and rewrite) requests."""
    decoded = _decode_request_body(request)
    return "睡前日记" in decoded or "4 级证据边界" in decoded or "日记日期：" in decoded


def _is_proactive_draft_request(request: httpx.Request) -> bool:
    """Identify BackgroundLifeScheduler._draft_proactive_message requests."""
    decoded = _decode_request_body(request)
    if "主动消息质检裁判" in decoded or "只读评审" in decoded:
        return False
    if "睡前日记" in decoded or "4 级证据边界" in decoded or "日记日期：" in decoded:
        return False
    return "手机主动消息" in decoded or "简短主动消息" in decoded


def _json_openai_body(content: str) -> dict[str, Any]:
    return {
        "id": "chatcmpl-m4-util",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 70, "completion_tokens": 35, "total_tokens": 105},
    }


@asynccontextmanager
async def _running_m4_app(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> AsyncIterator[tuple[Any, Any, AsyncClient, dict[str, str]]]:
    """Start real `create_app()` lifespan with authenticated AsyncClient & mock LLM routes."""
    monkeypatch.setenv("RP_TOWN_DISABLE_SCHEDULER", "1")
    dist_dir = tmp_path / "dist"
    dist_dir.mkdir(exist_ok=True)
    (dist_dir / "index.html").write_text("<!doctype html><html><body>RP_TOWN_M4</body></html>", encoding="utf-8")

    settings = Settings(
        data_dir=tmp_path / "data",
        admin_password="M4IntegrationPassword!9",
        frontend_dist_dir=dist_dir,
    )
    app = create_app(settings)

    async with app.router.lifespan_context(app):
        container = app.state.container
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            login_res = await client.post(
                "/api/auth/login",
                json={
                    "password": "M4IntegrationPassword!9",
                    "device_name": "m4-integration-test",
                    "issue_token": True,
                },
            )
            assert login_res.status_code == 200
            token = login_res.json()["token"]
            headers = {"Authorization": f"Bearer {token}"}

            p_main = await client.post(
                "/api/providers",
                headers=headers,
                json={
                    "id": "prov_main",
                    "name": "Mock Relay Main",
                    "protocol": "openai_chat",
                    "base_url": "http://mock-main.local:8080/v1",
                    "api_key": "sk-m4-main-secret-1111",
                    "is_aether_tunnel": True,
                    "models": ["rp-main-pro"],
                },
            )
            assert p_main.status_code == 201

            p_util = await client.post(
                "/api/providers",
                headers=headers,
                json={
                    "id": "prov_util",
                    "name": "Mock Cheap Utility",
                    "protocol": "openai_chat",
                    "base_url": "http://mock-util.local:9000/v1",
                    "api_key": "sk-m4-util-secret-2222",
                    "is_aether_tunnel": False,
                    "models": ["cheap-mini"],
                },
            )
            assert p_util.status_code == 201

            routes_res = await client.put(
                "/api/model-routes",
                headers=headers,
                json={
                    "routes": [
                        {"purpose": "chat_main", "provider_id": "prov_main", "model_id": "rp-main-pro"},
                        {"purpose": "utility_default", "provider_id": "prov_util", "model_id": "cheap-mini"},
                        {"purpose": "persona_judge", "provider_id": "prov_util", "model_id": "cheap-mini"},
                        {"purpose": "schedule_planner", "provider_id": "prov_util", "model_id": "cheap-mini"},
                    ]
                },
            )
            assert routes_res.status_code == 200

            # Disable phone debounce wait in deterministic integration tests so sends complete immediately.
            cfg_res = await client.put(
                "/api/system/config",
                headers=headers,
                json={"phone_debounce_enabled": False},
            )
            assert cfg_res.status_code == 200

            yield app, container, client, headers


async def _seed_m4_characters(
    client: AsyncClient,
    headers: dict[str, str],
    *,
    room_a: str = "cafe_bar",
    room_b: str = "park_lake",
    user_room: str = "home_my_bedroom",
) -> None:
    move_res = await client.post("/api/map/move-user", headers=headers, json={"room_id": user_room})
    assert move_res.status_code == 200

    res_a = await client.post(
        "/api/characters",
        headers=headers,
        json={
            "id": "char_a",
            "name": "林小雨",
            "aliases": ["小雨"],
            "short_bio": "温柔细心，爱喝热可可",
            "persona_text": "你是林小雨，温柔细心，和{{user}}住在小镇里。",
            "room_id": room_a,
            "tts_provider": "fish_audio",
            "tts_voice_id": "voice_a_sweet_001",
        },
    )
    assert res_a.status_code == 201

    res_b = await client.post(
        "/api/characters",
        headers=headers,
        json={
            "id": "char_b",
            "name": "苏晚晴",
            "aliases": ["晚晴"],
            "short_bio": "安静理性，常在书架旁看书",
            "persona_text": "你是苏晚晴，冷静幽默，喜欢阅读与手冲咖啡。",
            "room_id": room_b,
            "tts_provider": "fish_audio",
            "tts_voice_id": "voice_b_cool_002",
        },
    )
    assert res_b.status_code == 201


async def _seed_deterministic_24h_slots(
    db: Any,
    character_id: str,
    local_date: str,
    hour_overrides: dict[int, tuple[str, str]] | None = None,
) -> None:
    """Seed 24 complete schedule_slots so BackgroundLifeScheduler doesn't invoke schedule_planner LLM."""
    overrides = hour_overrides or {}
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    async with db.write_transaction() as conn:
        for h in range(24):
            if h in overrides:
                room_id, activity = overrides[h]
            elif h < 7 or h >= 23:
                room_id, activity = "home_char_a_bedroom", "在卧室睡觉休息"
            else:
                room_id, activity = "home_living", "在客厅安静看书"
            await conn.execute(
                """
                INSERT INTO schedule_slots (
                  character_id, local_date, hour, start_minute, duration_minutes, room_id, activity, detail_note,
                  companion_with_json, status, execution_receipt, source, locked_by_user, updated_at
                )
                VALUES (?, ?, ?, 0, 60, ?, ?, '', '[]', 'planned', NULL, 'daily_gen', 0, ?)
                ON CONFLICT(character_id, local_date, hour, start_minute) DO UPDATE SET
                  duration_minutes = excluded.duration_minutes,
                  room_id = excluded.room_id,
                  activity = excluded.activity,
                  status = 'planned',
                  updated_at = excluded.updated_at
                """,
                (character_id, local_date, h, room_id, activity, now_iso),
            )


# ---------------------------------------------------------------------------
# 1. Real create_app() container wiring & 100% unauthenticated 401 gate
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_m4_app_assembly_routes_auth_and_container(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with _running_m4_app(tmp_path, monkeypatch) as (app, container, _auth_client, _headers):
        assert isinstance(container.tts_service, TTSCacheService)
        assert isinstance(container.push_dispatcher, PushDispatcher)
        assert isinstance(container.proactive_engine, ProactiveEngine)

        assert container.turn_orchestrator.tts_service is container.tts_service
        assert container.turn_orchestrator.proactive_engine is container.proactive_engine
        assert container.background_life.proactive_engine is container.proactive_engine
        assert container.proactive_engine.dispatcher is container.push_dispatcher
        assert container.push_dispatcher.ws_hub is container.ws_hub

        # Fresh unauthenticated client (no cookies, no Bearer header)
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as anon:
            unauth_cases: list[tuple[str, str, dict[str, Any] | None]] = [
                ("GET", "/api/tts/config", None),
                ("PUT", "/api/tts/config", {"enabled": True}),
                ("POST", "/api/tts/synthesize", {"text": "hello"}),
                ("DELETE", "/api/audio/cache", None),
                ("GET", "/api/audio/aud_missing_asset", None),
                ("GET", "/api/proactive/config", None),
                ("PUT", "/api/proactive/config", {"enabled": True}),
                ("GET", "/api/proactive/records", None),
                ("POST", "/api/proactive/test-push", {"text": "ping"}),
            ]
            for method, path, payload in unauth_cases:
                if payload is not None:
                    resp = await anon.request(method, path, json=payload)
                else:
                    resp = await anon.request(method, path)
                assert resp.status_code == 401, (
                    f"Expected 401 for unauthenticated {method} {path}, got {resp.status_code}"
                )


# ---------------------------------------------------------------------------
# 2. M4-01 ~ M4-03: TTS full-stack voice binding, cache hit, headers, decoupling, auto-voice, clear FK
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_m4_01_to_03_tts_voices_cache_headers_decoupling_auto_voice_and_clear_fk(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with _running_m4_app(tmp_path, monkeypatch) as (_app, container, client, headers):
        await _seed_m4_characters(client, headers)

        # Save TTS config: supply enabled=True, auto-voice policy OFF (decoupled)
        secret_key = "fish-audio-secret-key-7744"
        put_tts = await client.put(
            "/api/tts/config",
            headers=headers,
            json={
                "enabled": True,
                "provider": "fish_audio",
                "base_url": "http://mock-fish.local",
                "api_key": secret_key,
                "model_id": "s2.1-pro",
                "format": "ogg",
                "speed": 1.0,
                "volume": 0.0,
                "auto_voice_in_phone": False,
                "auto_voice_autonomous": False,
            },
        )
        assert put_tts.status_code == 200
        tts_cfg = put_tts.json()
        assert tts_cfg["enabled"] is True
        assert tts_cfg["auto_voice_in_phone"] is False
        assert tts_cfg["has_api_key"] is True
        assert tts_cfg["key_hint"] == "****7744"
        assert secret_key not in json.dumps(tts_cfg, ensure_ascii=False)

        # Verify AES-256-GCM encryption in DB and zero plaintext
        raw_tts_row = await container.db.fetchone(
            "SELECT value_json FROM system_config WHERE key = ?",
            (TTS_CONFIG_KEY,),
        )
        assert raw_tts_row is not None
        assert secret_key not in str(raw_tts_row["value_json"])
        stored_tts = json.loads(raw_tts_row["value_json"])
        assert str(stored_tts.get("api_key_enc", "")).startswith(ENC_PREFIX)

        fish_calls: list[dict[str, Any]] = []
        reply_queue = [
            "晚风好舒服呀 (whispering) 代码里写着 `(keep)` 哦。",
            "我们在吧台面对面聊，不要自动合成语音。",
            "手机自动语音测试回复，请帮我自动合成！",
        ]

        with respx.mock(assert_all_called=False) as mock:
            def _main_llm(_req: httpx.Request) -> httpx.Response:
                return httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=_sse_openai_body(reply_queue.pop(0)),
                )

            def _fish_handler(request: httpx.Request) -> httpx.Response:
                assert request.headers.get("authorization") == f"Bearer {secret_key}"
                body = json.loads(request.content.decode("utf-8"))
                fish_calls.append(
                    {
                        "model_header": request.headers.get("model"),
                        "body": body,
                    }
                )
                audio_payload = f"OggS-AUDIO-{len(fish_calls)}-{body.get('reference_id')}".encode("utf-8")
                return httpx.Response(200, content=audio_payload, headers={"content-type": "audio/ogg"})

            mock.post("http://mock-main.local:8080/v1/chat/completions").mock(side_effect=_main_llm)
            mock.post("http://mock-util.local:9000/v1/chat/completions").mock(
                return_value=httpx.Response(200, json=_json_openai_body("{}"))
            )
            mock.post("http://mock-fish.local/v1/tts").mock(side_effect=_fish_handler)

            # 1) Phone chat with auto_voice_in_phone=False -> ZERO auto TTS calls!
            send_1 = await client.post(
                "/api/chat/send",
                headers=headers,
                json={
                    "channel": "phone",
                    "room_key": "phone:dm:char_a",
                    "visible_char_ids": ["char_a"],
                    "content": "今晚风好舒服呀",
                },
            )
            assert send_1.status_code == 200
            evts_1 = _parse_sse_events(send_1.text)
            done_1 = next(e for e in evts_1 if e.get("type") == "character_done")
            msg_a_id = int(done_1["message_id"])
            await container.turn_orchestrator.flush_post_turn_tasks(timeout=5.0)

            assert len(fish_calls) == 0, "Auto TTS MUST NOT fire when auto_voice_in_phone=False"
            msg_row_1 = await container.db.fetchone(
                "SELECT audio_asset_id FROM timeline_messages WHERE id = ?",
                (msg_a_id,),
            )
            assert msg_row_1 is not None and msg_row_1["audio_asset_id"] is None

            # 2) Manual on-demand synthesis still works (M4-03 decoupling + M4-01 voice binding + S2 tag protection)
            synth_1 = await client.post(
                "/api/tts/synthesize",
                headers=headers,
                json={"message_id": msg_a_id},
            )
            assert synth_1.status_code == 200
            s1 = synth_1.json()
            assert s1["cached"] is False
            assert s1["voice_id"] == "voice_a_sweet_001"
            assert len(fish_calls) == 1
            assert fish_calls[0]["model_header"] == "s2.1-pro"
            assert fish_calls[0]["body"]["reference_id"] == "voice_a_sweet_001"
            assert "[whispering]" in fish_calls[0]["body"]["text"]
            assert "`(keep)`" in fish_calls[0]["body"]["text"]
            asset_a_id = str(s1["asset_id"])

            # 3) Second manual synthesis on same message -> sha256 cache hit, 0 external calls!
            synth_2 = await client.post(
                "/api/tts/synthesize",
                headers=headers,
                json={"message_id": msg_a_id},
            )
            assert synth_2.status_code == 200
            s2 = synth_2.json()
            assert s2["cached"] is True
            assert s2["asset_id"] == asset_a_id
            assert len(fish_calls) == 1, "Cache hit must invoke 0 external Fish Audio calls"

            # 4) Character B uses distinct bound voice_id
            synth_b = await client.post(
                "/api/tts/synthesize",
                headers=headers,
                json={"character_id": "char_b", "text": "手冲咖啡刚萃好。"},
            )
            assert synth_b.status_code == 200
            assert synth_b.json()["voice_id"] == "voice_b_cool_002"
            assert len(fish_calls) == 2
            assert fish_calls[1]["body"]["reference_id"] == "voice_b_cool_002"

            # 5) GET /api/audio/{asset_id} returns private, no-cache + ETag + 304
            aud_resp = await client.get(f"/api/audio/{asset_a_id}", headers=headers)
            assert aud_resp.status_code == 200
            assert aud_resp.headers.get("cache-control") == "private, no-cache"
            etag = aud_resp.headers.get("etag")
            assert etag and len(etag) >= 10
            assert aud_resp.content.startswith(b"OggS-AUDIO-1-voice_a_sweet_001")

            aud_304 = await client.get(
                f"/api/audio/{asset_a_id}",
                headers={**headers, "If-None-Match": etag},
            )
            assert aud_304.status_code == 304

            # 6) Enable auto_voice_in_phone=True -> in_person still 0 auto TTS, phone triggers async auto TTS!
            upd_auto = await client.put(
                "/api/tts/config",
                headers=headers,
                json={"auto_voice_in_phone": True},
            )
            assert upd_auto.status_code == 200
            assert upd_auto.json()["auto_voice_in_phone"] is True

            # Move user into cafe_bar for in_person chat
            assert (await client.post("/api/map/move-user", headers=headers, json={"room_id": "cafe_bar"})).status_code == 200
            send_in_person = await client.post(
                "/api/chat/send",
                headers=headers,
                json={
                    "channel": "in_person",
                    "room_key": "room:cafe_bar",
                    "room_id": "cafe_bar",
                    "visible_char_ids": ["char_a"],
                    "content": "当面聊一句",
                },
            )
            assert send_in_person.status_code == 200
            await container.turn_orchestrator.flush_post_turn_tasks(timeout=5.0)
            assert len(fish_calls) == 2, "in_person chat must NOT trigger auto_voice_in_phone"

            # Move user away to home_my_bedroom and send phone chat -> auto TTS fires asynchronously!
            assert (await client.post("/api/map/move-user", headers=headers, json={"room_id": "home_my_bedroom"})).status_code == 200
            send_phone_auto = await client.post(
                "/api/chat/send",
                headers=headers,
                json={
                    "channel": "phone",
                    "room_key": "phone:dm:char_a",
                    "visible_char_ids": ["char_a"],
                    "content": "发一条语音给我吧",
                },
            )
            assert send_phone_auto.status_code == 200
            evts_auto = _parse_sse_events(send_phone_auto.text)
            done_auto = next(e for e in evts_auto if e.get("type") == "character_done")
            auto_msg_id = int(done_auto["message_id"])
            await container.turn_orchestrator.flush_post_turn_tasks(timeout=5.0)

            assert len(fish_calls) == 3, "Phone reply must trigger async auto-TTS when enabled + auto_voice_in_phone=True"
            auto_msg_row = await container.db.fetchone(
                "SELECT audio_asset_id FROM timeline_messages WHERE id = ?",
                (auto_msg_id,),
            )
            assert auto_msg_row is not None and auto_msg_row["audio_asset_id"] is not None
            auto_asset_id = str(auto_msg_row["audio_asset_id"])
            auto_aud_resp = await client.get(f"/api/audio/{auto_asset_id}", headers=headers)
            assert auto_aud_resp.status_code == 200

            # 7) Clear audio cache -> DB rows deleted, FK sets timeline_messages.audio_asset_id NULL, disk cleaned, 404!
            del_res = await client.delete("/api/audio/cache", headers=headers)
            assert del_res.status_code == 200
            assert del_res.json()["deleted_count"] == 3

            cnt_row = await container.db.fetchone("SELECT COUNT(*) AS cnt FROM audio_assets")
            assert int(cnt_row["cnt"]) == 0
            for mid in (msg_a_id, auto_msg_id):
                r = await container.db.fetchone(
                    "SELECT audio_asset_id FROM timeline_messages WHERE id = ?",
                    (mid,),
                )
                assert r is not None and r["audio_asset_id"] is None, f"FK ON DELETE SET NULL failed for msg {mid}"

            assert list(container.settings.audio_dir.glob("*.ogg")) == []
            assert (await client.get(f"/api/audio/{asset_a_id}", headers=headers)).status_code == 404
            assert (await client.get(f"/api/audio/{auto_asset_id}", headers=headers)).status_code == 404


# ---------------------------------------------------------------------------
# 3. M4-04 ~ M4-05: Real chat rest silence, auto unlock & pending cancel, reinjection & WireSnapshot continuity
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_m4_04_and_05_proactive_rest_silence_unlock_cancel_reinjection_and_wire_continuity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with _running_m4_app(tmp_path, monkeypatch) as (_app, container, client, headers):
        await _seed_m4_characters(client, headers)

        # Configure proactive + encrypted ntfy token
        ntfy_secret = "tk_ntfy_integration_secret_4499"
        put_pro = await client.put(
            "/api/proactive/config",
            headers=headers,
            json={
                "enabled": True,
                "quiet_start": "23:30",
                "quiet_end": "08:00",
                "intensity": "balanced",
                "daily_limit_per_char": 4,
                "unanswered_pause_after": 2,
                "cooldown_minutes": 10,
                "persona_judge_min_score": 70,
                "ntfy_enabled": True,
                "ntfy_url": "http://mock-ntfy.local",
                "ntfy_topic": "rp-town-private",
                "public_base_url": "https://town.example.test",
                "ntfy_token": ntfy_secret,
            },
        )
        assert put_pro.status_code == 200
        pro_cfg = put_pro.json()
        assert pro_cfg["has_ntfy_token"] is True
        assert pro_cfg["ntfy_token_hint"] == "****4499"
        assert ntfy_secret not in json.dumps(pro_cfg, ensure_ascii=False)

        raw_pro_row = await container.db.fetchone(
            "SELECT value_json FROM system_config WHERE key = ?",
            (PROACTIVE_CONFIG_KEY,),
        )
        assert raw_pro_row is not None
        assert ntfy_secret not in str(raw_pro_row["value_json"])
        assert str(json.loads(raw_pro_row["value_json"]).get("ntfy_token_enc", "")).startswith(ENC_PREFIX)

        captured_main_bodies: list[dict[str, Any]] = []
        captured_ntfy_reqs: list[httpx.Request] = []
        proactive_text = "你忙完啦？要不要一起吃夜宵，听说镇口新开了家热腾腾的拉面铺"

        reply_queue = [
            "晚安呀，好梦！",
            "好呀，今天这杯拿铁确实很香。",
            "太好了，那我们现在就去吃拉面吧！",
            "我在公园长椅上看书呢。",
        ]

        with respx.mock(assert_all_called=False) as mock:
            def _main_handler(request: httpx.Request) -> httpx.Response:
                body = json.loads(request.content.decode("utf-8"))
                captured_main_bodies.append(body)
                return httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=_sse_openai_body(reply_queue.pop(0)),
                )

            def _util_handler(_request: httpx.Request) -> httpx.Response:
                return httpx.Response(
                    200,
                    json=_json_openai_body(
                        json.dumps(
                            {"decision": "send", "score": 92, "reason": "自然温暖，高度契合人设"},
                            ensure_ascii=False,
                        )
                    ),
                )

            def _ntfy_handler(request: httpx.Request) -> httpx.Response:
                captured_ntfy_reqs.append(request)
                return httpx.Response(200, json={"id": "ntfy-ok-1"})

            mock.post("http://mock-main.local:8080/v1/chat/completions").mock(side_effect=_main_handler)
            mock.post("http://mock-util.local:9000/v1/chat/completions").mock(side_effect=_util_handler)
            mock.post("http://mock-ntfy.local/rp-town-private").mock(side_effect=_ntfy_handler)

            # Step A: User says "晚安我先睡了" via real POST /api/chat/send -> sets user_rest_silence_until
            goodnight_res = await client.post(
                "/api/chat/send",
                headers=headers,
                json={
                    "channel": "phone",
                    "room_key": "phone:dm:char_a",
                    "visible_char_ids": ["char_a"],
                    "content": "晚安我先睡了",
                },
            )
            assert goodnight_res.status_code == 200
            await container.turn_orchestrator.flush_post_turn_tasks(timeout=5.0)

            silence_val = await container.db.get_config(USER_REST_SILENCE_KEY, None)
            assert isinstance(silence_val, dict) and silence_val.get("until"), (
                "Saying 晚安 via real chat must persist user_rest_silence_until"
            )

            # Proactive opportunity during rest silence MUST be blocked at user_rest_silence gate
            # Use a daytime timestamp guaranteed to be before silence_val['until'] (set silence explicitly to tomorrow 16:00)
            tomorrow_local = (datetime.now(TZ) + timedelta(days=1)).replace(
                hour=14, minute=0, second=0, microsecond=0
            )
            # First test with real silence timestamp: pick now + 10s if daytime, or verify via quiet-free window
            # Explicitly verify real silence_val['until'] blocks an evaluation right before its expiry!
            until_str = str(silence_val["until"])
            until_dt = datetime.fromisoformat(until_str.replace("Z", "+00:00"))
            # Adjust quiet hours temporarily to a 1-minute dead-night span so we strictly isolate Gate 2 (user_rest_silence)
            test_dt_before_until = until_dt - timedelta(minutes=30)
            local_before = test_dt_before_until.astimezone(TZ)
            non_matching_quiet_start = f"{(local_before.hour + 3) % 24:02d}:00"
            non_matching_quiet_end = f"{(local_before.hour + 4) % 24:02d}:00"
            await client.put(
                "/api/proactive/config",
                headers=headers,
                json={"quiet_start": non_matching_quiet_start, "quiet_end": non_matching_quiet_end},
            )

            blocked_res = await container.proactive_engine.evaluate_opportunity(
                character_id="char_a",
                intent="care",
                draft="睡醒了吗？",
                dedupe_key="test:blocked_by_goodnight",
                now=test_dt_before_until,
            )
            assert blocked_res.allowed is False
            assert blocked_res.gate == "user_rest_silence"
            assert blocked_res.reason == "user_rest_silence"
            assert len(captured_ntfy_reqs) == 0

            # Restore standard overnight quiet hours 23:30-08:00
            await client.put(
                "/api/proactive/config",
                headers=headers,
                json={"quiet_start": "23:30", "quiet_end": "08:00"},
            )

            # Step B: Seed an in-flight pending proactive record, then send non-rest message "别评价这张图，今天咖啡真香"
            now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
            stale_pending_id = await container.db.execute_write(
                """
                INSERT INTO proactive_records (
                  character_id, intent, dedupe_key, status,
                  judge_result_json, message_id, delivery_channel,
                  fallback_used, error_text, created_at, updated_at
                )
                VALUES ('char_a', 'greeting', 'greeting:char_a:stale_pending', 'pending', NULL, NULL, NULL, 0, NULL, ?, ?)
                """,
                (now_iso, now_iso),
            )

            unlock_res = await client.post(
                "/api/chat/send",
                headers=headers,
                json={
                    "channel": "phone",
                    "room_key": "phone:dm:char_a",
                    "visible_char_ids": ["char_a"],
                    "content": "别评价这张图，今天咖啡真香",
                },
            )
            assert unlock_res.status_code == 200
            await container.turn_orchestrator.flush_post_turn_tasks(timeout=5.0)

            # Verify: rest silence auto-unlocked AND local instruction "别评价这张图" did NOT re-trigger silence
            assert await container.db.get_config(USER_REST_SILENCE_KEY, None) is None
            stale_row = await container.db.fetchone(
                "SELECT status, error_text FROM proactive_records WHERE id = ?",
                (stale_pending_id,),
            )
            assert stale_row is not None
            assert stale_row["status"] == "judged_drop"
            assert stale_row["error_text"] == "cancelled_by_user_message"

            # Step C (M4-05): Approve proactive message -> reinjected into timeline_messages(is_proactive=1) + ntfy
            eval_res = await container.proactive_engine.evaluate_opportunity(
                character_id="char_a",
                intent="care",
                draft=proactive_text,
                dedupe_key="life_event:char_a:ramen_invite_m405",
                now=tomorrow_local,
            )
            assert eval_res.allowed is True
            assert eval_res.action == "sent"
            assert eval_res.message_id is not None

            pro_msg_row = await container.db.fetchone(
                "SELECT channel, room_key, sender_type, sender_id, visible_char_ids_json, content, is_proactive FROM timeline_messages WHERE id = ?",
                (eval_res.message_id,),
            )
            assert pro_msg_row is not None
            assert pro_msg_row["is_proactive"] == 1
            assert pro_msg_row["channel"] == "phone"
            assert pro_msg_row["room_key"] == "phone:dm:char_a"
            assert pro_msg_row["sender_type"] == "character"
            assert pro_msg_row["sender_id"] == "char_a"
            assert json.loads(pro_msg_row["visible_char_ids_json"]) == ["char_a"]
            assert pro_msg_row["content"] == proactive_text

            # Verify ntfy delivery headers (Bearer token + Click + Icon)
            assert len(captured_ntfy_reqs) == 1
            ntfy_req = captured_ntfy_reqs[0]
            assert ntfy_req.headers.get("authorization") == f"Bearer {ntfy_secret}"
            assert ntfy_req.headers.get("click") == "https://town.example.test/phone/char_a"
            assert ntfy_req.headers.get("icon") == "https://town.example.test/api/characters/char_a/avatar"

            # Verify GET /api/proactive/records surfaces the dispatched record cleanly
            rec_resp = await client.get(
                "/api/proactive/records",
                headers=headers,
                params={"character_id": "char_a", "status": "dispatched"},
            )
            assert rec_resp.status_code == 200
            records = rec_resp.json()["records"]
            assert any(
                r["id"] == eval_res.record_id
                and r["message_id"] == eval_res.message_id
                and r["message_content"] == proactive_text
                for r in records
            )

            # Step D (M4-05 continuity): User replies "好呀" on char_a phone chat -> WireSnapshot contains proactive message!
            reply_res = await client.post(
                "/api/chat/send",
                headers=headers,
                json={
                    "channel": "phone",
                    "room_key": "phone:dm:char_a",
                    "visible_char_ids": ["char_a"],
                    "content": "好呀",
                },
            )
            assert reply_res.status_code == 200
            await container.turn_orchestrator.flush_post_turn_tasks(timeout=5.0)

            trace_a_resp = await client.get("/api/traces/latest-chat", headers=headers)
            assert trace_a_resp.status_code == 200
            wire_a = trace_a_resp.json()["trace"]["wire_request"]
            wire_a_msgs = wire_a["body"]["messages"]
            # Proactive message appears as assistant history BEFORE user's "好呀"
            proactive_idx = next(
                (i for i, m in enumerate(wire_a_msgs) if m.get("role") == "assistant" and proactive_text in str(m.get("content", ""))),
                None,
            )
            user_haoya_idx = next(
                (i for i, m in enumerate(wire_a_msgs) if m.get("role") == "user" and "好呀" in str(m.get("content", ""))),
                None,
            )
            assert proactive_idx is not None, f"Proactive message missing from WireSnapshot: {wire_a_msgs}"
            assert user_haoya_idx is not None and proactive_idx < user_haoya_idx

            # Also double-check the actual HTTP payload sent to prov_main
            last_main_msgs = captured_main_bodies[-1]["messages"]
            assert any(
                m.get("role") == "assistant" and proactive_text in str(m.get("content", ""))
                for m in last_main_msgs
            )

            # Step E: Hard isolation check — char_b MUST NEVER see char_a's proactive message
            chat_b = await client.post(
                "/api/chat/send",
                headers=headers,
                json={
                    "channel": "phone",
                    "room_key": "phone:dm:char_b",
                    "visible_char_ids": ["char_b"],
                    "content": "你在干嘛呀？",
                },
            )
            assert chat_b.status_code == 200
            await container.turn_orchestrator.flush_post_turn_tasks(timeout=5.0)

            trace_b_resp = await client.get("/api/traces/latest-chat", headers=headers)
            assert trace_b_resp.status_code == 200
            wire_b_serialized = json.dumps(trace_b_resp.json()["trace"]["wire_request"], ensure_ascii=False)
            assert "拉面铺" not in wire_b_serialized
            assert proactive_text not in wire_b_serialized


# ---------------------------------------------------------------------------
# 4. BackgroundLifeScheduler.run_tick() proactive evaluation, fail-closed, exception isolation & test-push
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_m4_background_life_tick_proactive_fail_closed_approval_isolation_and_test_push(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with _running_m4_app(tmp_path, monkeypatch) as (_app, container, client, headers):
        await _seed_m4_characters(client, headers, room_a="home_living", room_b="home_char_b_bedroom")

        # Keep only char_a active for deterministic tick assertions
        await container.db.execute_write("UPDATE characters SET enabled = 0 WHERE id = 'char_b'")

        target_date = "2026-12-05"
        await _seed_deterministic_24h_slots(
            container.db,
            "char_a",
            target_date,
            hour_overrides={
                14: ("cafe_window", "靠窗翻看画册"),
                15: ("bookstore_terrace", "在二楼露台吹风"),
                16: ("park_lake", "在湖边长椅发呆"),
            },
        )

        # Configure proactive with cooldown=0 & short pacing interval so consecutive test ticks evaluate cleanly
        put_pro = await client.put(
            "/api/proactive/config",
            headers=headers,
            json={
                "enabled": True,
                "quiet_start": "23:30",
                "quiet_end": "08:00",
                "cooldown_minutes": 0,
                "daily_limit_per_char": 4,
                "unanswered_pause_after": 3,
                "base_interval_minutes": 10,
                "ntfy_enabled": True,
                "ntfy_url": "http://mock-ntfy.local",
                "ntfy_topic": "rp-town-bg",
                "public_base_url": "https://town.example.test",
                "ntfy_token": "tk_bg_secret_1234",
            },
        )
        assert put_pro.status_code == 200

        ntfy_calls: list[httpx.Request] = []
        judge_mode = {"fail": True}

        with respx.mock(assert_all_called=False) as mock:
            def _util_handler(request: httpx.Request) -> httpx.Response:
                if not _is_persona_judge_request(request):
                    # Dynamic proactive draft via fast utility model ([STUB])
                    return httpx.Response(
                        200,
                        json=_json_openai_body("窗边光线洒下来好舒服呀，待会儿翻翻画册，你这会儿忙完没？"),
                    )
                if judge_mode["fail"]:
                    return httpx.Response(500, json={"error": "upstream judge unavailable"})
                return httpx.Response(
                    200,
                    json=_json_openai_body(
                        json.dumps(
                            {"decision": "send", "score": 88, "reason": "日程切换问候自然不突兀"},
                            ensure_ascii=False,
                        )
                    ),
                )

            def _ntfy_handler(request: httpx.Request) -> httpx.Response:
                ntfy_calls.append(request)
                return httpx.Response(200, json={"id": f"ntfy-{len(ntfy_calls)}"})

            mock.post("http://mock-util.local:9000/v1/chat/completions").mock(side_effect=_util_handler)
            mock.post("http://mock-ntfy.local/rp-town-bg").mock(side_effect=_ntfy_handler)

            # Sub-case 1: Hour 14 room switch -> PersonaJudge HTTP 500 => strictly fail-closed!
            tick_14 = await container.background_life.run_tick(now=datetime(2026, 12, 5, 14, 0, tzinfo=TZ))
            assert tick_14["proactive_sent"] == 0
            assert len(tick_14["proactive"]) == 1
            assert tick_14["proactive"][0]["allowed"] is False
            assert tick_14["proactive"][0]["gate"] == "persona_judge"
            assert len(ntfy_calls) == 0

            cnt_pro_14 = await container.db.fetchone(
                "SELECT COUNT(*) AS cnt FROM timeline_messages WHERE is_proactive = 1"
            )
            assert int(cnt_pro_14["cnt"]) == 0

            # Sub-case 2: Hour 15 room switch -> PersonaJudge approves => reinjected + dispatched!
            judge_mode["fail"] = False
            tick_15 = await container.background_life.run_tick(now=datetime(2026, 12, 5, 15, 0, tzinfo=TZ))
            assert tick_15["proactive_sent"] == 1
            assert len(tick_15["proactive"]) == 1
            assert tick_15["proactive"][0]["allowed"] is True
            assert tick_15["proactive"][0]["action"] == "sent"
            assert len(ntfy_calls) == 1

            cnt_pro_15 = await container.db.fetchone(
                "SELECT COUNT(*) AS cnt FROM timeline_messages WHERE is_proactive = 1"
            )
            assert int(cnt_pro_15["cnt"]) == 1

            # Sub-case 3: Exception isolation — proactive_engine crash must NEVER crash run_tick()!
            async def _boom(*_args: Any, **_kwargs: Any) -> Any:
                raise RuntimeError("simulated proactive engine failure")

            monkeypatch.setattr(container.proactive_engine, "evaluate_opportunity", _boom)
            tick_16 = await container.background_life.run_tick(now=datetime(2026, 12, 5, 16, 0, tzinfo=TZ))
            assert tick_16["current_hour"] == 16
            assert tick_16["proactive_sent"] == 0
            assert len(tick_16["proactive"]) == 1
            assert tick_16["proactive"][0]["reason"] == "hook_error"
            assert tick_16["proactive"][0]["gate"] == "background_tick"

            # Sub-case 4: POST /api/proactive/test-push delivers via ntfy without polluting timeline_messages
            before_tl = int((await container.db.fetchone("SELECT COUNT(*) AS cnt FROM timeline_messages"))["cnt"])
            test_push_res = await client.post(
                "/api/proactive/test-push",
                headers=headers,
                json={"character_id": "char_a", "text": "M4 全栈测试推送"},
            )
            assert test_push_res.status_code == 200
            tp = test_push_res.json()
            assert tp["ok"] is True
            assert tp["delivery_channel"] == "ntfy"
            assert len(ntfy_calls) == 2

            after_tl = int((await container.db.fetchone("SELECT COUNT(*) AS cnt FROM timeline_messages"))["cnt"])
            assert after_tl == before_tl, "test-push must NEVER write into timeline_messages"


# ---------------------------------------------------------------------------
# 5. BackgroundLifeScheduler long-idle care signal + rest silence & dedupe guard
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_m4_background_life_idle_care_respects_rest_silence_and_dedupe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with _running_m4_app(tmp_path, monkeypatch) as (_app, container, client, headers):
        await _seed_m4_characters(client, headers, room_a="home_living", room_b="home_char_b_bedroom")
        await container.db.execute_write("UPDATE characters SET enabled = 0 WHERE id = 'char_b'")

        target_date = "2026-12-06"
        # Character stays in home_living (no room move) so idle_care signal is selected
        await _seed_deterministic_24h_slots(container.db, "char_a", target_date)

        # Insert a real non-proactive interaction 6 hours before 15:00 local (09:00 local)
        six_hours_ago_iso = (
            datetime(2026, 12, 6, 9, 0, tzinfo=TZ).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        )
        msg = await container.timeline_service.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="早上好呀",
        )
        await container.db.execute_write(
            "UPDATE timeline_messages SET created_at = ? WHERE id = ?",
            (six_hours_ago_iso, msg["id"]),
        )

        await client.put(
            "/api/proactive/config",
            headers=headers,
            json={
                "enabled": True,
                "quiet_start": "23:30",
                "quiet_end": "08:00",
                "cooldown_minutes": 10,
                "ntfy_enabled": True,
                "ntfy_url": "http://mock-ntfy.local",
                "ntfy_topic": "rp-town-idle",
                "ntfy_token": "tk_idle_5678",
            },
        )

        # Set active user_rest_silence_until covering 15:00
        until_iso = (
            datetime(2026, 12, 6, 17, 0, tzinfo=TZ).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        )
        await container.db.set_config(USER_REST_SILENCE_KEY, {"until": until_iso, "reason": "user_rest_nap"})

        draft_calls = 0
        judge_calls = 0
        diary_calls = 0
        unexpected_util_calls: list[str] = []
        ntfy_calls = 0

        with respx.mock(assert_all_called=False) as mock:
            def _util_handler(request: httpx.Request) -> httpx.Response:
                nonlocal draft_calls, judge_calls, diary_calls
                if _is_persona_judge_request(request):
                    judge_calls += 1
                    return httpx.Response(
                        200,
                        json=_json_openai_body(
                            json.dumps({"decision": "send", "score": 90, "reason": "久未联系自然关心"}, ensure_ascii=False)
                        ),
                    )
                if _is_proactive_draft_request(request):
                    draft_calls += 1
                    return httpx.Response(
                        200,
                        json=_json_openai_body("一下午没听见你动静啦，忙得还顺手吗？记得喝口水歇歇。"),
                    )
                if _is_daily_diary_request(request):
                    diary_calls += 1
                    return httpx.Response(
                        200,
                        json=_json_openai_body("今天和对方互相打了个招呼，屋里安安静静的，心里觉得踏实又轻松。"),
                    )
                unexpected_util_calls.append(_decode_request_body(request)[:240])
                return httpx.Response(500, json={"error": "unexpected utility LLM request"})

            def _ntfy_handler(_request: httpx.Request) -> httpx.Response:
                nonlocal ntfy_calls
                ntfy_calls += 1
                return httpx.Response(200, json={"id": f"idle-{ntfy_calls}"})

            mock.post("http://mock-util.local:9000/v1/chat/completions").mock(side_effect=_util_handler)
            mock.post("http://mock-ntfy.local/rp-town-idle").mock(side_effect=_ntfy_handler)

            # While user rest silence is active: blocked at 0ms before draft & PersonaJudge (0 LLM calls!)
            tick_silenced = await container.background_life.run_tick(now=datetime(2026, 12, 6, 15, 0, tzinfo=TZ))
            assert tick_silenced["proactive_sent"] == 0
            assert len(tick_silenced["proactive"]) == 1
            assert tick_silenced["proactive"][0]["intent"] == "care"
            assert tick_silenced["proactive"][0]["gate"] == "user_rest_silence"
            assert draft_calls == 0
            assert judge_calls == 0
            assert unexpected_util_calls == []
            assert ntfy_calls == 0

            # Clear user rest silence -> dynamic draft + PersonaJudge approved & dispatched once
            await container.db.set_config(USER_REST_SILENCE_KEY, None)
            tick_ok = await container.background_life.run_tick(now=datetime(2026, 12, 6, 15, 30, tzinfo=TZ))
            assert tick_ok["proactive_sent"] == 1
            assert tick_ok["proactive"][0]["intent"] == "care"
            assert tick_ok["proactive"][0]["action"] == "sent"
            assert draft_calls == 1
            assert judge_calls == 1
            assert unexpected_util_calls == []
            assert ntfy_calls == 1

            # Second tick same day -> blocked by dedupe_key (idle_care:char_a:2026-12-06), 0 extra proactive LLM calls & 0 pushes!
            tick_dup = await container.background_life.run_tick(now=datetime(2026, 12, 6, 16, 0, tzinfo=TZ))
            assert tick_dup["proactive_sent"] == 0
            assert tick_dup["proactive"][0]["allowed"] is False
            assert tick_dup["proactive"][0]["gate"] == "dedupe"
            assert draft_calls == 1
            assert judge_calls == 1
            assert diary_calls <= 1
            assert unexpected_util_calls == []
            assert ntfy_calls == 1


# ---------------------------------------------------------------------------
# 6. BackgroundLifeScheduler Priority 1: backstage theater moment -> proactive opportunity
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_m4_background_life_backstage_moment_triggers_proactive(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with _running_m4_app(tmp_path, monkeypatch) as (_app, container, client, headers):
        await _seed_m4_characters(client, headers, room_a="home_living", room_b="home_living")

        target_date = "2026-12-07"
        await _seed_deterministic_24h_slots(container.db, "char_a", target_date)
        await _seed_deterministic_24h_slots(container.db, "char_b", target_date)

        # Backstage theater fires when both chars share a room, both awake, user idle >= 45m
        await client.put(
            "/api/proactive/config",
            headers=headers,
            json={
                "enabled": True,
                "quiet_start": "23:30",
                "quiet_end": "08:00",
                "cooldown_minutes": 0,
                "ntfy_enabled": True,
                "ntfy_url": "http://mock-ntfy.local",
                "ntfy_topic": "rp-town-bs",
                "ntfy_token": "tk_bs_9012",
            },
        )

        # Stub backstage_service.maybe_run_backstage_theater to return a deterministic triggered episode
        async def _fake_theater(now: datetime | None = None) -> dict[str, Any]:
            return {
                "triggered": True,
                "skipped_reason": None,
                "local_date": target_date,
                "room_id": "home_living",
                "room_key": "backstage:home_living",
                "character_ids": ["char_a", "char_b"],
                "messages": [
                    {"sender_id": "char_a", "content": "小雨泡了两杯热可可，聊起昨天一起挑的绘本"},
                    {"sender_id": "char_b", "content": "晚晴笑着说下次想拉你一起去书店二楼露台"},
                ],
                "turn_count": 2,
                "daily_count": 1,
                "daily_limit": 3,
            }

        monkeypatch.setattr(container.backstage_service, "maybe_run_backstage_theater", _fake_theater)

        ntfy_calls: list[httpx.Request] = []
        with respx.mock(assert_all_called=False) as mock:
            def _bs_util_handler(request: httpx.Request) -> httpx.Response:
                if _is_persona_judge_request(request):
                    return httpx.Response(
                        200,
                        json=_json_openai_body(
                            json.dumps({"decision": "send", "score": 93, "reason": "幕后趣事自然分享"}, ensure_ascii=False)
                        ),
                    )
                return httpx.Response(
                    200,
                    json=_json_openai_body("刚才在客厅跟晚晴聊起昨天那本绘本，突然好想拉你下次一起去书店露台吹风呀！"),
                )

            mock.post("http://mock-util.local:9000/v1/chat/completions").mock(side_effect=_bs_util_handler)
            mock.post("http://mock-ntfy.local/rp-town-bs").mock(
                side_effect=lambda req: (ntfy_calls.append(req) or httpx.Response(200, json={"id": "bs-1"}))
            )

            tick_res = await container.background_life.run_tick(now=datetime(2026, 12, 7, 15, 0, tzinfo=TZ))
            assert tick_res["backstage_generated"] == 1
            assert tick_res["proactive_sent"] == 1
            assert len(tick_res["proactive"]) == 1
            assert tick_res["proactive"][0]["character_id"] == "char_a"
            assert tick_res["proactive"][0]["intent"] == "backstage"
            assert tick_res["proactive"][0]["action"] == "sent"
            assert len(ntfy_calls) == 1


