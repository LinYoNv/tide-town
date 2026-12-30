"""Comprehensive unit & FastAPI integration tests for v1.5.0 chat_assist (2A)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from fastapi.responses import JSONResponse

from app.api.chat import router as chat_router
from app.api.providers import router as providers_router
from app.api.system import PUBLIC_CONFIG_KEYS, router as system_router
from app.auth.deps import get_container, require_auth
from app.auth.service import AuthService, AuthSessionInfo
from app.chat.assist_service import (
    CHAT_ASSIST_CUSTOM_PROMPT_MAX_LENGTH,
    CHAT_ASSIST_MAX_DRAFT_CHARS,
    CHAT_ASSIST_PRESET_ORDER,
    _clean_assist_output,
    generate_chat_assist_reply,
)
from app.config import AppError, Settings
from app.db.crypto import SecretManager
from app.db.database import Database, utc_now_iso
from app.db.migrations import DEFAULT_SYSTEM_CONFIG, SCHEMA_VERSION, run_migrations
from app.llm.client import LLMClient
from app.llm.route_registry import (
    ALL_MODEL_PURPOSES,
    DEFAULT_MODEL_PURPOSES,
    MODEL_ROUTE_PURPOSE_META,
    UTILITY_APPLY_TARGET_PURPOSES,
    UTILITY_TEXT_PURPOSES,
)
from app.llm.wire_inspector import WireInspector
from app.runtime import AppContainer


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_openai_sse_response(content: str) -> httpx.Response:
    chunk_payload = {
        "id": "chatcmpl-assist-test",
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": {"content": content}, "finish_reason": None}],
    }
    done_payload = {
        "id": "chatcmpl-assist-test",
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 120, "completion_tokens": 24, "total_tokens": 144},
    }
    body = (
        f"data: {json.dumps(chunk_payload, ensure_ascii=False)}\n\n"
        f"data: {json.dumps(done_payload, ensure_ascii=False)}\n\n"
        "data: [DONE]\n\n"
    )
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream; charset=utf-8"},
        content=body.encode("utf-8"),
    )


async def _make_test_env(
    tmp_path: Path,
    *,
    http_client: httpx.AsyncClient | None = None,
    bypass_auth: bool = True,
) -> tuple[FastAPI, AppContainer, Database, SecretManager]:
    settings = Settings(data_dir=tmp_path)
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    await run_migrations(db)
    secrets = SecretManager(settings.secret_path)
    wire_inspector = WireInspector(db, settings)
    llm_client = LLMClient(
        db,
        secrets,
        wire_inspector,
        settings,
        http_client=http_client,
        primary_retry_backoff_s=0.0,
    )
    auth_service = AuthService(db, settings)
    container = AppContainer(
        settings=settings,
        db=db,
        secrets=secrets,
        auth_service=auth_service,
        wire_inspector=wire_inspector,
        llm_client=llm_client,
    )

    app = FastAPI()
    app.state.container = container

    @app.exception_handler(AppError)
    async def _handle_app_error(_req: Any, exc: AppError) -> Any:
        return JSONResponse(status_code=exc.status_code, content=exc.to_dict())

    app.include_router(providers_router)
    app.include_router(system_router)
    app.include_router(chat_router)
    app.dependency_overrides[get_container] = lambda: container
    if bypass_auth:
        app.dependency_overrides[require_auth] = lambda: AuthSessionInfo(
            token_hash="test_hash",
            device_name="pytest",
            device_type="web",
            expires_at="2099-01-01T00:00:00Z",
        )
    return app, container, db, secrets


async def _seed_provider_and_route(
    db: Database,
    secrets: SecretManager,
    *,
    provider_id: str,
    model_id: str,
    purpose: str | None = None,
    enabled: bool = True,
    base_url: str = "https://assist-mock.example.test/v1",
    fallback_provider_id: str | None = None,
    fallback_model_id: str | None = None,
) -> None:
    now = utc_now_iso()
    enc = secrets.encrypt(f"sk-{provider_id}-secret")
    await db.execute_write(
        """
        INSERT OR REPLACE INTO providers
          (id, name, protocol, base_url, api_key_enc, is_aether_tunnel,
           extra_headers_json, models_json, enabled, created_at, updated_at)
        VALUES (?, ?, 'openai_chat', ?, ?, 0, '{}', ?, ?, ?, ?)
        """,
        (
            provider_id,
            f"Provider {provider_id}",
            base_url,
            enc,
            json.dumps([model_id]),
            1 if enabled else 0,
            now,
            now,
        ),
    )
    if purpose is not None:
        await db.execute_write(
            """
            INSERT INTO model_routes
              (purpose, provider_id, provider_key_id, model_id,
               fallback_provider_id, fallback_provider_key_id, fallback_model_id,
               params_json, updated_at)
            VALUES (?, ?, NULL, ?, ?, NULL, ?, '{}', ?)
            ON CONFLICT(purpose) DO UPDATE SET
              provider_id = excluded.provider_id,
              provider_key_id = excluded.provider_key_id,
              model_id = excluded.model_id,
              fallback_provider_id = excluded.fallback_provider_id,
              fallback_provider_key_id = excluded.fallback_provider_key_id,
              fallback_model_id = excluded.fallback_model_id,
              updated_at = excluded.updated_at
            """,
            (
                purpose,
                provider_id,
                model_id,
                fallback_provider_id,
                fallback_model_id,
                now,
            ),
        )


async def _seed_character(
    db: Database,
    *,
    char_id: str,
    name: str,
    room_id: str | None = "home_living",
    short_bio: str = "",
    persona_text: str = "温柔细心的小镇伙伴。",
    enabled: bool = True,
    sort_order: int = 0,
) -> None:
    now = utc_now_iso()
    await db.execute_write(
        """
        INSERT OR REPLACE INTO characters
          (id, name, aliases_json, short_bio, persona_text, sort_order, enabled, created_at, updated_at)
        VALUES (?, ?, '[]', ?, ?, ?, ?, ?, ?)
        """,
        (char_id, name, short_bio, persona_text, sort_order, 1 if enabled else 0, now, now),
    )
    await db.execute_write(
        """
        INSERT OR REPLACE INTO character_states
          (character_id, room_id, activity_text, mood_updated_at, updated_at)
        VALUES (?, ?, '', ?, ?)
        """,
        (char_id, room_id, now, now),
    )


async def _seed_timeline_message(
    db: Database,
    *,
    seq: int,
    channel: str,
    room_key: str,
    room_id: str | None,
    sender_type: str,
    sender_id: str,
    content: str,
    visible_char_ids: list[str] | None = None,
    recalled_at: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> int:
    now = utc_now_iso()
    await db.execute_write(
        """
        INSERT INTO timeline_messages
          (seq, channel, room_key, room_id, sender_type, sender_id,
           visible_char_ids_json, content, attachments_json, recalled_at, metadata_json, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, '[]', ?, ?, ?)
        """,
        (
            seq,
            channel,
            room_key,
            room_id,
            sender_type,
            sender_id,
            json.dumps(visible_char_ids or [], ensure_ascii=False),
            content,
            recalled_at,
            json.dumps(metadata, ensure_ascii=False) if metadata is not None else None,
            now,
        ),
    )
    row = await db.fetchone("SELECT id FROM timeline_messages WHERE seq = ?", (seq,))
    assert row is not None
    return int(row["id"])


# ---------------------------------------------------------------------------
# 1. Route Registry, Zero-Migration Startup Backfill, and Providers API
# ---------------------------------------------------------------------------


def test_chat_assist_route_registry_metadata_and_ordering() -> None:
    assert SCHEMA_VERSION == 16
    assert "chat_assist" in MODEL_ROUTE_PURPOSE_META
    meta = MODEL_ROUTE_PURPOSE_META["chat_assist"]
    assert meta == {
        "label": "AI 帮写 / 扩写",
        "description": "在聊天输入框旁一键代答或扩写草稿（留空自动回落默认小模型或主对话模型）",
        "category": "utility",
        "inherits_from": "utility_default",
        "supports_fallback": False,
        "testable": False,
    }

    purposes = list(ALL_MODEL_PURPOSES)
    assert purposes == list(DEFAULT_MODEL_PURPOSES)
    assert purposes.index("chat_image_prompt") + 1 == purposes.index("chat_assist")
    assert purposes.index("chat_assist") + 1 == purposes.index("embedding")

    assert "chat_assist" in UTILITY_TEXT_PURPOSES
    assert "chat_assist" in UTILITY_APPLY_TARGET_PURPOSES
    assert DEFAULT_SYSTEM_CONFIG["chat_assist_prompt_preset"] == "auto"
    assert DEFAULT_SYSTEM_CONFIG["chat_assist_custom_prompt"] == ""
    assert "chat_assist_prompt_preset" in PUBLIC_CONFIG_KEYS
    assert "chat_assist_custom_prompt" in PUBLIC_CONFIG_KEYS


@pytest.mark.asyncio
async def test_legacy_v16_db_auto_backfills_chat_assist_without_schema_bump(
    tmp_path: Path,
) -> None:
    app, _container, db, _secrets = await _make_test_env(tmp_path)
    try:
        # Simulate an existing v16 database prior to v1.5.0 (missing chat_assist route & config keys)
        await db.execute_write("DELETE FROM model_routes WHERE purpose = 'chat_assist'")
        await db.execute_write(
            "DELETE FROM system_config WHERE key IN ('chat_assist_prompt_preset', 'chat_assist_custom_prompt')"
        )
        assert await db.fetchone("SELECT 1 FROM model_routes WHERE purpose = 'chat_assist'") is None

        # Re-run startup migrations: must backfill seamlessly without changing SCHEMA_VERSION
        await run_migrations(db)

        versions = {int(r["version"]) for r in await db.fetchall("SELECT version FROM schema_migrations")}
        assert max(versions) == 16 == SCHEMA_VERSION

        route_row = await db.fetchone("SELECT * FROM model_routes WHERE purpose = 'chat_assist'")
        assert route_row is not None
        assert route_row["provider_id"] is None
        assert route_row["model_id"] is None

        assert await db.get_config("chat_assist_prompt_preset") == "auto"
        assert await db.get_config("chat_assist_custom_prompt") == ""

        # Custom values survive subsequent restarts untouched
        await db.set_config("chat_assist_prompt_preset", "casual_daily")
        await db.set_config("chat_assist_custom_prompt", "  保留缩进\n  第二行  ")
        await run_migrations(db)
        assert await db.get_config("chat_assist_prompt_preset") == "casual_daily"
        assert await db.get_config("chat_assist_custom_prompt") == "  保留缩进\n  第二行  "

        # Providers API lists chat_assist in exact order and apply-utility-default includes it
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as api:
            r_list = await api.get("/api/model-routes")
            assert r_list.status_code == 200
            ordered_purposes = [r["purpose"] for r in r_list.json()["routes"]]
            assert ordered_purposes.index("chat_image_prompt") + 1 == ordered_purposes.index("chat_assist")
            assert ordered_purposes.index("chat_assist") + 1 == ordered_purposes.index("embedding")
            assist_item = next(r for r in r_list.json()["routes"] if r["purpose"] == "chat_assist")
            assert assist_item["label"] == "AI 帮写 / 扩写"

            await api.post(
                "/api/providers",
                json={
                    "id": "prov_small",
                    "name": "Small",
                    "protocol": "openai_chat",
                    "base_url": "https://small.example.test/v1",
                    "api_key": "sk-small-1",
                    "models": ["small-chat"],
                },
            )
            await api.put(
                "/api/model-routes",
                json={"purpose": "utility_default", "provider_id": "prov_small", "model_id": "small-chat"},
            )
            r_apply = await api.post("/api/model-routes/apply-utility-default")
            assert r_apply.status_code == 200
            assert "chat_assist" in r_apply.json()["applied_purposes"]
            applied_assist = next(
                r for r in r_apply.json()["routes"] if r["purpose"] == "chat_assist"
            )
            assert applied_assist["provider_id"] == "prov_small"
            assert applied_assist["model_id"] == "small-chat"
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 2. LLMClient.resolve_route("chat_assist") Fallback Chain & Failover
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_resolve_route_chat_assist_fallback_chain(tmp_path: Path) -> None:
    _app, container, db, secrets = await _make_test_env(tmp_path)
    llm_client = container.llm_client
    assert llm_client is not None
    try:
        # 1) Nothing configured -> 400 ERR_MODEL_ROUTE_UNCONFIGURED
        with pytest.raises(AppError) as err0:
            await llm_client.resolve_route("chat_assist")
        assert err0.value.status_code == 400
        assert err0.value.code == "ERR_MODEL_ROUTE_UNCONFIGURED"

        # 2) Only chat_main configured -> chat_assist falls back to chat_main
        await _seed_provider_and_route(
            db, secrets, provider_id="prov_main", model_id="gpt-main", purpose="chat_main"
        )
        r_main = await llm_client.resolve_route("chat_assist")
        assert r_main.provider["id"] == "prov_main"
        assert r_main.model_id == "gpt-main"

        # 3) utility_default configured -> chat_assist prefers utility_default over chat_main
        await _seed_provider_and_route(
            db, secrets, provider_id="prov_util", model_id="gpt-mini", purpose="utility_default"
        )
        r_util = await llm_client.resolve_route("chat_assist")
        assert r_util.provider["id"] == "prov_util"
        assert r_util.model_id == "gpt-mini"

        # 4) utility_default provider disabled -> falls back to chat_main
        await db.execute_write("UPDATE providers SET enabled = 0 WHERE id = 'prov_util'")
        r_main_again = await llm_client.resolve_route("chat_assist")
        assert r_main_again.provider["id"] == "prov_main"
        assert r_main_again.model_id == "gpt-main"

        # 5) Explicit chat_assist configured -> takes highest priority
        await db.execute_write("UPDATE providers SET enabled = 1 WHERE id = 'prov_util'")
        await _seed_provider_and_route(
            db, secrets, provider_id="prov_assist", model_id="assist-pro", purpose="chat_assist"
        )
        r_direct = await llm_client.resolve_route("chat_assist")
        assert r_direct.provider["id"] == "prov_assist"
        assert r_direct.model_id == "assist-pro"
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_chat_assist_supports_primary_to_fallback_failover(tmp_path: Path) -> None:
    calls: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        model = str(body.get("model") or "")
        calls.append(model)
        if model == "primary-util":
            return httpx.Response(429, json={"error": {"message": "rate limited"}})
        return _make_openai_sse_response("好呀，我现在就过去找你。")

    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
    _app, container, db, secrets = await _make_test_env(tmp_path, http_client=mock_http)
    try:
        await _seed_provider_and_route(
            db,
            secrets,
            provider_id="prov_fb",
            model_id="backup-util",
            purpose=None,
            base_url="https://backup.example.test/v1",
        )
        await _seed_provider_and_route(
            db,
            secrets,
            provider_id="prov_pri",
            model_id="primary-util",
            purpose="utility_default",
            base_url="https://primary.example.test/v1",
            fallback_provider_id="prov_fb",
            fallback_model_id="backup-util",
        )
        await _seed_character(db, char_id="char_a", name="林晚", room_id="home_living")

        res = await generate_chat_assist_reply(
            db,
            container.llm_client,
            room_key="room:home_living",
            draft="",
        )
        assert calls == ["primary-util", "backup-util"]
        assert res["text"] == "好呀，我现在就过去找你。"
        assert res["model"] == "backup-util"
        assert res["purpose"] == "chat_assist"
    finally:
        await mock_http.aclose()
        await db.close()


# ---------------------------------------------------------------------------
# 3. GET / PUT / PATCH /api/system/config Validation & Verbatim Preservation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_system_config_chat_assist_validation_and_verbatim_custom_prompt(
    tmp_path: Path,
) -> None:
    app, _container, db, _secrets = await _make_test_env(tmp_path)
    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as api:
            r0 = await api.get("/api/system/config")
            assert r0.status_code == 200
            cfg0 = r0.json()
            assert cfg0["chat_assist_prompt_preset"] == "auto"
            assert cfg0["chat_assist_custom_prompt"] == ""

            # Valid presets accepted via BOTH PATCH and PUT
            for idx, preset in enumerate(CHAT_ASSIST_PRESET_ORDER):
                method = api.patch if idx % 2 == 0 else api.put
                resp = await method(
                    "/api/system/config",
                    json={"chat_assist_prompt_preset": preset},
                )
                assert resp.status_code == 200, (preset, resp.text)
                assert resp.json()["chat_assist_prompt_preset"] == preset

            # Invalid presets rejected with 400 ERR_INVALID_CONFIG
            for bad_preset in ("", "unknown", " auto ", "AUTO", 123, True, None, ["auto"]):
                r_bad = await api.patch(
                    "/api/system/config",
                    json={"chat_assist_prompt_preset": bad_preset},
                )
                assert r_bad.status_code == 400, (bad_preset, r_bad.text)
                assert r_bad.json()["error"]["code"] == "ERR_INVALID_CONFIG"

            # Custom prompt preserves leading/trailing spaces, indentation, and newlines verbatim
            raw_prompt = "  第一行保留缩进\n\n\t第二行保留制表符与尾部空格   \n"
            r_custom = await api.patch(
                "/api/system/config",
                json={"chat_assist_custom_prompt": raw_prompt},
            )
            assert r_custom.status_code == 200
            assert r_custom.json()["chat_assist_custom_prompt"] == raw_prompt

            r_readback = await api.get("/api/system/config")
            assert r_readback.status_code == 200
            assert r_readback.json()["chat_assist_custom_prompt"] == raw_prompt

            # Boundary: exact 2000 chars allowed; 2001 chars or non-string rejected with 400 ERR_INVALID_CONFIG
            max_prompt = "字" * CHAT_ASSIST_CUSTOM_PROMPT_MAX_LENGTH
            r_exact = await api.put(
                "/api/system/config",
                json={"chat_assist_custom_prompt": max_prompt},
            )
            assert r_exact.status_code == 200
            assert len(r_exact.json()["chat_assist_custom_prompt"]) == CHAT_ASSIST_CUSTOM_PROMPT_MAX_LENGTH

            r_too_long = await api.patch(
                "/api/system/config",
                json={"chat_assist_custom_prompt": "字" * (CHAT_ASSIST_CUSTOM_PROMPT_MAX_LENGTH + 1)},
            )
            assert r_too_long.status_code == 400
            assert r_too_long.json()["error"]["code"] == "ERR_INVALID_CONFIG"

            for bad_prompt in (123, False, None, {"text": "x"}, ["x"]):
                r_bad_type = await api.patch(
                    "/api/system/config",
                    json={"chat_assist_custom_prompt": bad_prompt},
                )
                assert r_bad_type.status_code == 400
                assert r_bad_type.json()["error"]["code"] == "ERR_INVALID_CONFIG"
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 4. Output Post-Processing Unit Tests
# ---------------------------------------------------------------------------


def test_clean_assist_output_strips_tags_fences_and_redundant_quotes_safely() -> None:
    assert _clean_assist_output('“好呀，我马上就过来。”') == "好呀，我马上就过来。"
    assert _clean_assist_output("「今晚吃番茄炒蛋吧。」") == "今晚吃番茄炒蛋吧。"
    assert _clean_assist_output('"没问题，一会儿见！"') == "没问题，一会儿见！"
    assert (
        _clean_assist_output(
            '<thought>先想想怎么说</thought>好呀，我这就去厨房看看。<move room="home_kitchen" /><voice sec="4">马上到</voice>'
        )
        == "好呀，我这就去厨房看看。"
    )
    assert _clean_assist_output("```text\n“我去泡壶热茶。”\n```") == "我去泡壶热茶。"
    # Must NOT corrupt multi-quote dialogue whose opening quote closes before the end!
    multi_quote = "“快点来”我笑着冲她摆摆手，“不然汤要凉了”"
    assert _clean_assist_output(multi_quote) == multi_quote
    # Only control tags / whitespace -> empty string
    assert _clean_assist_output('<move room="home_kitchen" />   ') == ""
    assert _clean_assist_output("<thought>内部思考</thought><voice></voice>") == ""


# ---------------------------------------------------------------------------
# 5. POST /api/chat/assist E2E: Auth, Compose/Expand, Presets, Isolation, Zero KV Mutation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_chat_assist_requires_auth(tmp_path: Path) -> None:
    app, _container, db, _secrets = await _make_test_env(tmp_path, bypass_auth=False)
    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as api:
            resp = await api.post("/api/chat/assist", json={"room_key": "room:home_living"})
            assert resp.status_code == 401
            assert resp.json()["error"]["code"] == "ERR_UNAUTHORIZED"
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_chat_assist_compose_expand_presets_reply_and_zero_kv_mutation(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    captured_requests: list[dict[str, Any]] = []
    next_reply = {"text": "“（端起温热的马克杯笑了一下）我刚好也歇一会儿，今天你忙完啦？”<move room='home_kitchen' />"}

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_requests.append(body)
        return _make_openai_sse_response(next_reply["text"])

    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
    app, _container, db, secrets = await _make_test_env(tmp_path, http_client=mock_http)
    try:
        await _seed_provider_and_route(
            db, secrets, provider_id="prov_main", model_id="main-llm", purpose="chat_main"
        )
        await db.set_config(
            "user_persona",
            {"name": "阿青", "description": "温柔随和的小镇插画师，说话自然真诚。"},
        )
        await _seed_character(
            db,
            char_id="char_a",
            name="林晚",
            room_id="home_living",
            short_bio="喜欢烘焙与旧胶片相机的邻家姐姐。",
            persona_text="非常长的人设原文……",
            sort_order=1,
        )
        long_persona = "知" * 260
        await _seed_character(
            db,
            char_id="char_b",
            name="苏栀",
            room_id="cafe_bar",
            short_bio="",
            persona_text=long_persona,
            sort_order=2,
        )
        await _seed_character(
            db,
            char_id="char_disabled",
            name="封存角色",
            room_id="home_living",
            short_bio="绝不能泄露的封存角色简介",
            enabled=False,
            sort_order=3,
        )

        # Seed 15 messages in room:home_living (only latest 12 should enter prompt) + 1 recalled message
        msg_ids: list[int] = []
        for idx in range(1, 16):
            mid = await _seed_timeline_message(
                db,
                seq=idx,
                channel="in_person",
                room_key="room:home_living",
                room_id="home_living",
                sender_type="character" if idx % 2 == 1 else "user",
                sender_id="char_a" if idx % 2 == 1 else "user",
                content=f"客厅消息第{idx:02d}条",
                visible_char_ids=["char_a"],
            )
            msg_ids.append(mid)

        recalled_id = await _seed_timeline_message(
            db,
            seq=16,
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="character",
            sender_id="char_a",
            content="已撤回的绝密台词不应泄露",
            visible_char_ids=["char_a"],
            recalled_at=utc_now_iso(),
        )
        other_room_id = await _seed_timeline_message(
            db,
            seq=17,
            channel="in_person",
            room_key="room:cafe_bar",
            room_id="cafe_bar",
            sender_type="character",
            sender_id="char_b",
            content="咖啡馆跨房消息不应泄露",
            visible_char_ids=["char_b"],
        )
        # Seed a window anchor & read cursor to verify zero main-chat KV-cache mutation
        now = utc_now_iso()
        await db.execute_write(
            "INSERT INTO character_window_anchors (character_id, anchor_seq, updated_at) VALUES ('char_a', 5, ?)",
            (now,),
        )
        await db.execute_write(
            "INSERT INTO character_read_cursors (character_id, scope_key, last_seen_seq) VALUES ('char_a', 'room:home_living', 15)"
        )

        before_msg_count = int((await db.fetchone("SELECT COUNT(*) AS c FROM timeline_messages"))["c"])
        before_anchor = int(
            (await db.fetchone("SELECT anchor_seq FROM character_window_anchors WHERE character_id = 'char_a'"))[
                "anchor_seq"
            ]
        )

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as api:
            # 1) Compose mode (empty draft) in in-person room with valid reply_to_message_id
            r_compose = await api.post(
                "/api/chat/assist",
                json={
                    "room_key": "room:home_living",
                    "draft": "   \n  ",
                    "reply_to_message_id": msg_ids[10],
                },
            )
            assert r_compose.status_code == 200, r_compose.text
            data_c = r_compose.json()
            assert data_c == {
                "text": "（端起温热的马克杯笑了一下）我刚好也歇一会儿，今天你忙完啦？",
                "mode": "compose",
                "preset": "auto",
                "purpose": "chat_assist",
                "model": "main-llm",
            }
            req1_sys = captured_requests[-1]["messages"][0]["content"]
            req1_user = captured_requests[-1]["messages"][1]["content"]
            assert "面对面当面聊" in req1_sys
            assert "第一人称" in req1_sys
            assert "阿青" in req1_user
            assert "林晚" in req1_user and "喜欢烘焙与旧胶片相机" in req1_user
            assert "绝不能泄露的封存角色简介" not in req1_user
            assert "客厅消息第11条" in req1_user  # reply target & recent
            assert "客厅消息第15条" in req1_user  # latest
            assert "客厅消息第04条" in req1_user  # 12th from end (15-12+1=4)
            assert "客厅消息第03条" not in req1_user  # older than 12
            assert "已撤回的绝密台词不应泄露" not in req1_user
            assert "咖啡馆跨房消息不应泄露" not in req1_user

            # Verify trace manifest recorded cleanly
            trace_row = await db.fetchone(
                "SELECT purpose, manifest_json, status FROM llm_call_traces ORDER BY rowid DESC LIMIT 1"
            )
            assert trace_row is not None
            assert trace_row["purpose"] == "chat_assist"
            assert trace_row["status"] == "ok"
            manifest = json.loads(trace_row["manifest_json"])
            assert manifest["task"] == "chat_assist"
            assert manifest["mode"] == "compose"
            assert manifest["preset"] == "auto"

            # 2) Expand mode preserves verbatim user draft (indentation/newlines intact)
            verbatim_draft = "  我刚画完稿子\n  有点累，想先喝口热茶  "
            next_reply["text"] = "我刚把手头的稿子收尾，现在有点犯困，想先泡杯热茶缓一缓。"
            r_expand = await api.post(
                "/api/chat/assist",
                json={
                    "room_key": "room:home_living",
                    "draft": verbatim_draft,
                    "preset_override": "immersive_rp",
                },
            )
            assert r_expand.status_code == 200, r_expand.text
            data_e = r_expand.json()
            assert data_e["mode"] == "expand"
            assert data_e["preset"] == "immersive_rp"
            req2_sys = captured_requests[-1]["messages"][0]["content"]
            req2_user = captured_requests[-1]["messages"][1]["content"]
            assert "沉浸式角色扮演" in req2_sys
            assert f"<user_draft>\n{verbatim_draft}\n</user_draft>" in req2_user

            # 3) Phone DM with auto preset uses phone no-bracket-actions guidance & 200-char persona summary
            next_reply["text"] = "刚到楼下啦，你还在吧台忙吗？"
            r_dm = await api.post(
                "/api/chat/assist",
                json={"room_key": "phone:dm:char_b", "draft": ""},
            )
            assert r_dm.status_code == 200, r_dm.text
            req3_sys = captured_requests[-1]["messages"][0]["content"]
            req3_user = captured_requests[-1]["messages"][1]["content"]
            assert "严禁写括号动作" in req3_sys
            assert "苏栀" in req3_user
            assert ("知" * 199 + "…") in req3_user
            assert ("知" * 201) not in req3_user

            # 4) Phone group works with BOTH canonical `phone:group` and `phone:group:all`
            await _seed_timeline_message(
                db,
                seq=20,
                channel="phone",
                room_key="phone:group",
                room_id=None,
                sender_type="character",
                sender_id="char_a",
                content="今晚大家想吃火锅吗？",
                visible_char_ids=["char_a", "char_b"],
            )
            next_reply["text"] = "好啊，我举双手赞成！"
            for group_rk in ("phone:group", "phone:group:all"):
                r_grp = await api.post(
                    "/api/chat/assist",
                    json={"room_key": group_rk, "preset_override": "concise_short"},
                )
                assert r_grp.status_code == 200, (group_rk, r_grp.text)
                assert r_grp.json()["preset"] == "concise_short"
                assert "今晚大家想吃火锅吗？" in captured_requests[-1]["messages"][1]["content"]

            # 5) Custom preset: empty custom prompt logs INFO and falls back to auto
            await api.patch(
                "/api/system/config",
                json={"chat_assist_prompt_preset": "custom", "chat_assist_custom_prompt": "   "},
            )
            with caplog.at_level(logging.INFO, logger="app.chat.assist_service"):
                r_custom_empty = await api.post(
                    "/api/chat/assist",
                    json={"room_key": "room:home_living", "draft": "好"},
                )
            assert r_custom_empty.status_code == 200
            assert r_custom_empty.json()["preset"] == "auto"
            assert any("falling back to built-in 'auto'" in rec.message for rec in caplog.records)

            # Custom preset with real custom prompt injects verbatim text & returns preset="custom"
            custom_style = "  用温柔略带调侃的古风雅致口吻\n  字数控制在两句以内  "
            await api.patch(
                "/api/system/config",
                json={"chat_assist_prompt_preset": "custom", "chat_assist_custom_prompt": custom_style},
            )
            r_custom_ok = await api.post(
                "/api/chat/assist",
                json={"room_key": "room:home_living", "draft": "去散步吧"},
            )
            assert r_custom_ok.status_code == 200
            assert r_custom_ok.json()["preset"] == "custom"
            assert custom_style in captured_requests[-1]["messages"][0]["content"]

            # 6) Recalled & cross-room reply_to_message_id MUST NOT leak into prompt
            for bad_rt in (recalled_id, other_room_id):
                r_rt = await api.post(
                    "/api/chat/assist",
                    json={
                        "room_key": "room:home_living",
                        "draft": "",
                        "reply_to_message_id": bad_rt,
                        "preset_override": "casual_daily",
                    },
                )
                assert r_rt.status_code == 200
                prompt_text = captured_requests[-1]["messages"][1]["content"]
                assert "已撤回的绝密台词不应泄露" not in prompt_text
                assert "咖啡馆跨房消息不应泄露" not in prompt_text

            # 7) Empty cleaned model output -> 502 ERR_CHAT_ASSIST_EMPTY
            next_reply["text"] = "<move room='home_kitchen' />"
            r_empty = await api.post(
                "/api/chat/assist",
                json={"room_key": "room:home_living", "draft": "", "preset_override": "auto"},
            )
            assert r_empty.status_code == 502
            assert r_empty.json()["error"]["code"] == "ERR_CHAT_ASSIST_EMPTY"

        # 8) Strict zero main-chat KV-Cache mutation check
        after_msg_count = int((await db.fetchone("SELECT COUNT(*) AS c FROM timeline_messages"))["c"])
        after_anchor = int(
            (await db.fetchone("SELECT anchor_seq FROM character_window_anchors WHERE character_id = 'char_a'"))[
                "anchor_seq"
            ]
        )
        # Only the 1 explicit phone:group message we seeded in test step 4 was added
        assert after_msg_count == before_msg_count + 1
        assert after_anchor == before_anchor == 5
    finally:
        await mock_http.aclose()
        await db.close()


@pytest.mark.asyncio
async def test_chat_assist_strict_world_isolation_and_error_guards(tmp_path: Path) -> None:
    captured_prompts: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_prompts.append(body["messages"][1]["content"])
        return _make_openai_sse_response("好的，我们这就出发。")

    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
    app, _container, db, secrets = await _make_test_env(tmp_path, http_client=mock_http)
    try:
        await _seed_provider_and_route(
            db, secrets, provider_id="prov_main", model_id="main-llm", purpose="chat_main"
        )
        await _seed_character(db, char_id="char_a", name="林晚", room_id="home_living")
        await _seed_character(db, char_id="char_off", name="停用角色", room_id=None, enabled=False)

        # Create a second world & its own place/room
        now = utc_now_iso()
        await db.execute_write(
            """
            INSERT INTO worlds (id, name, badge_char, subtitle, created_at, updated_at)
            VALUES ('world_cyber', '霓虹夜城', '霓', '赛博世界', ?, ?)
            """,
            (now, now),
        )
        await db.execute_write(
            """
            INSERT INTO town_places (id, name, description, category, created_at, world_id)
            VALUES ('cyber_hub', '夜城中枢', '霓虹广场', 'public', ?, 'world_cyber')
            """,
            (now,),
        )
        await db.execute_write(
            """
            INSERT INTO rooms (id, place_id, name, description, created_at)
            VALUES ('cyber_bar', 'cyber_hub', '霓虹酒吧', '赛博朋克酒吧', ?)
            """,
            (now,),
        )

        # Seed active-world message, foreign-world tagged message, backstage message, and peer private message
        await _seed_timeline_message(
            db,
            seq=1,
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="character",
            sender_id="char_a",
            content="潮汐小镇正常消息",
            visible_char_ids=["char_a"],
            metadata={"world_id": "tide_town"},
        )
        await _seed_timeline_message(
            db,
            seq=2,
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="character",
            sender_id="char_a",
            content="异世界泄漏内容绝不能出现",
            visible_char_ids=["char_a"],
            metadata={"world_id": "world_cyber"},
        )
        await _seed_timeline_message(
            db,
            seq=3,
            channel="backstage",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="character",
            sender_id="char_a",
            content="幕后旁白绝不能出现",
            visible_char_ids=["char_a"],
        )
        await _seed_timeline_message(
            db,
            seq=4,
            channel="phone",
            room_key="phone:peer:scene_1",
            room_id=None,
            sender_type="character",
            sender_id="char_a",
            content="私密旁路消息绝不能出现",
            visible_char_ids=["char_a"],
        )
        await _seed_timeline_message(
            db,
            seq=5,
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="character",
            sender_id="char_a",
            content="标记为私密的旁路内容绝不能出现",
            visible_char_ids=["char_a"],
            metadata={"world_id": "tide_town", "private_bypass": True},
        )

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as api:
            # Active world room only sees active-world non-private message
            r_ok = await api.post("/api/chat/assist", json={"room_key": "room:home_living"})
            assert r_ok.status_code == 200, r_ok.text
            prompt = captured_prompts[-1]
            assert "潮汐小镇正常消息" in prompt
            assert "异世界泄漏内容绝不能出现" not in prompt
            assert "幕后旁白绝不能出现" not in prompt
            assert "私密旁路消息绝不能出现" not in prompt
            assert "标记为私密的旁路内容绝不能出现" not in prompt

            # Requesting room from inactive world -> 404 ERR_ROOM_NOT_FOUND
            r_other_world = await api.post("/api/chat/assist", json={"room_key": "room:cyber_bar"})
            assert r_other_world.status_code == 404
            assert r_other_world.json()["error"]["code"] == "ERR_ROOM_NOT_FOUND"

            # Requesting DM of disabled character -> 409 ERR_CHARACTER_DISABLED
            r_disabled = await api.post("/api/chat/assist", json={"room_key": "phone:dm:char_off"})
            assert r_disabled.status_code == 409
            assert r_disabled.json()["error"]["code"] == "ERR_CHARACTER_DISABLED"

            # Invalid room_key formats -> 400 ERR_INVALID_ROOM_KEY
            for bad_rk in (
                "   ",
                "room:",
                "room:has space",
                "phone:dm:",
                "phone:peer:scene_1",
                "backstage:home_living",
                "phone:group:other",
                "random_key",
            ):
                r_bad = await api.post("/api/chat/assist", json={"room_key": bad_rk})
                assert r_bad.status_code == 400, (bad_rk, r_bad.text)
                assert r_bad.json()["error"]["code"] == "ERR_INVALID_ROOM_KEY"

            # Invalid preset_override -> 400 ERR_INVALID_PRESET
            r_bad_preset = await api.post(
                "/api/chat/assist",
                json={"room_key": "room:home_living", "preset_override": "not_a_preset"},
            )
            assert r_bad_preset.status_code == 400
            assert r_bad_preset.json()["error"]["code"] == "ERR_INVALID_PRESET"

            # Oversized draft -> 422 from FastAPI Pydantic validation
            r_long = await api.post(
                "/api/chat/assist",
                json={"room_key": "room:home_living", "draft": "a" * (CHAT_ASSIST_MAX_DRAFT_CHARS + 1)},
            )
            assert r_long.status_code == 422

        # Unconfigured model routes via API -> 400 ERR_MODEL_ROUTE_UNCONFIGURED
        await db.execute_write("UPDATE model_routes SET provider_id = NULL, model_id = NULL")
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as api:
            r_unconf = await api.post("/api/chat/assist", json={"room_key": "room:home_living"})
            assert r_unconf.status_code == 400
            assert r_unconf.json()["error"]["code"] == "ERR_MODEL_ROUTE_UNCONFIGURED"
    finally:
        await mock_http.aclose()
        await db.close()
