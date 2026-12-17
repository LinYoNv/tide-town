"""Wave 1C unit & integration tests: DB v5 migration, binary-safe atomic write,
Android 16 CORS allowlist, auth last_seen throttling, shared HTTP pool,
ops maintenance & orphan upload GC, /api/health alignment, chat_image_prompt route fallback,
and backup/restore script integrity.

External LLM HTTP transports use explicit ``[STUB]`` MockTransports/stubs.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

from app.api import providers as providers_api
from app.auth.deps import require_auth
from app.auth.service import AuthService
from app.config import AppError, Settings
from app.db.crypto import SecretManager, atomic_write_bytes, hash_token
from app.db.database import Database, utc_now_iso
from app.db.migrations import SCHEMA_VERSION, run_migrations
from app.image_gen.chat_image import (
    build_image_prompt_with_chat_main,
    resolve_chat_image_prompt_purpose,
)
from app.llm.client import LLMClient, LLMResult
from app.llm.wire_inspector import WireInspector
from app.main import (
    APP_VERSION,
    SHARED_HTTP_MAX_CONNECTIONS,
    SHARED_HTTP_MAX_KEEPALIVE_CONNECTIONS,
    create_app,
    run_ops_maintenance,
)
from app.runtime import AppContainer


class FakeMonoClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class FakeUtcClock:
    def __init__(self, start: datetime | None = None) -> None:
        self.now = start or datetime(2026, 12, 5, 10, 0, 0, tzinfo=timezone.utc)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, **kwargs: float) -> None:
        self.now += timedelta(**kwargs)


def _make_openai_sse(content: str) -> bytes:
    chunks = [
        "data: " + json.dumps({"choices": [{"delta": {"content": content}}]}, ensure_ascii=False) + "\n\n",
        "data: " + json.dumps({"choices": [{"delta": {}, "finish_reason": "stop"}]}, ensure_ascii=False) + "\n\n",
        "data: [DONE]\n\n",
    ]
    return "".join(chunks).encode("utf-8")


# ---------------------------------------------------------------------------
# 1. DB v5 fresh & legacy v4 idempotent migration + expanded CHECK constraints
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_db_v5_fresh_and_legacy_v4_idempotent_migration(tmp_path: Path) -> None:
    assert SCHEMA_VERSION >= 6

    # A. Fresh DB initialization + strict idempotency
    fresh_db = Database(tmp_path / "fresh_v5.db")
    await fresh_db.connect()
    try:
        await run_migrations(fresh_db)
        await run_migrations(fresh_db)

        versions = {int(r["version"]) for r in await fresh_db.fetchall("SELECT version FROM schema_migrations")}
        assert {1, 2, 3, 4, 5, 6}.issubset(versions)
        assert versions == set(range(1, SCHEMA_VERSION + 1))

        tables = {
            str(r["name"])
            for r in await fresh_db.fetchall("SELECT name FROM sqlite_master WHERE type='table'")
        }
        assert {"character_window_anchors", "message_bookmarks"}.issubset(tables)

        indexes = {
            str(r["name"])
            for r in await fresh_db.fetchall("SELECT name FROM sqlite_master WHERE type='index'")
        }
        assert {
            "idx_message_bookmarks_created",
            "idx_timeline_room_recalled_seq",
        }.issubset(indexes)

        # Verify message_bookmarks UNIQUE & ON DELETE CASCADE
        now = utc_now_iso()
        msg_id = await fresh_db.execute_write(
            """
            INSERT INTO timeline_messages
              (seq, channel, room_key, sender_type, sender_id, visible_char_ids_json, content, created_at)
            VALUES (1, 'phone', 'phone:dm:char_a', 'character', 'char_a', '["char_a"]', '海风真温柔', ?)
            """,
            (now,),
        )
        await fresh_db.execute_write(
            "INSERT INTO message_bookmarks (message_id, note, created_at) VALUES (?, ?, ?)",
            (msg_id, "喜欢这一句", now),
        )
        with pytest.raises(sqlite3.IntegrityError):
            await fresh_db.execute_write(
                "INSERT INTO message_bookmarks (message_id, note, created_at) VALUES (?, ?, ?)",
                (msg_id, "重复收藏", now),
            )
        await fresh_db.execute_write("DELETE FROM timeline_messages WHERE id = ?", (msg_id,))
        remaining_bm = await fresh_db.fetchall("SELECT * FROM message_bookmarks")
        assert remaining_bm == []

        # Verify v5 expanded CHECK constraints accept new values
        await fresh_db.execute_write(
            "INSERT INTO characters (id, name, persona_text, created_at, updated_at) VALUES ('c1', '林晚', '温柔', ?, ?)",
            (now, now),
        )
        await fresh_db.execute_write(
            """
            INSERT INTO schedule_slots
              (character_id, local_date, hour, room_id, activity, source, updated_at)
            VALUES ('c1', '2026-12-05', 9, 'home_living', '泡红茶', 'fallback', ?)
            """,
            (now,),
        )
        for trace_idx, p in enumerate(("utility_default", "chat_image_prompt")):
            await fresh_db.execute_write(
                """
                INSERT INTO llm_call_traces
                  (id, purpose, manifest_json, wire_request_json, wire_response_meta, status, created_at)
                VALUES (?, ?, '{}', '{}', '{}', 'ok', ?)
                """,
                (f"tr_v5_{trace_idx}", p, now),
            )
        routes = {str(r["purpose"]) for r in await fresh_db.fetchall("SELECT purpose FROM model_routes")}
        assert "chat_image_prompt" in routes
    finally:
        await fresh_db.close()

    # B. Legacy v4 DB with old restrictive CHECK constraints -> idempotent v5 upgrade preserving rows
    legacy_path = tmp_path / "legacy_v4.db"
    now = utc_now_iso()
    raw = sqlite3.connect(legacy_path)
    try:
        raw.executescript(
            f"""
            PRAGMA foreign_keys=ON;
            CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL);
            INSERT INTO schema_migrations VALUES (1, '{now}'), (2, '{now}'), (3, '{now}'), (4, '{now}');

            CREATE TABLE providers (
              id TEXT PRIMARY KEY, name TEXT NOT NULL,
              protocol TEXT NOT NULL CHECK (protocol IN ('openai_chat', 'openai_responses', 'gemini_native')),
              base_url TEXT NOT NULL, api_key_enc TEXT, is_aether_tunnel INTEGER NOT NULL DEFAULT 0,
              extra_headers_json TEXT NOT NULL DEFAULT '{{}}', models_json TEXT NOT NULL DEFAULT '[]',
              enabled INTEGER NOT NULL DEFAULT 1, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
            );
            CREATE TABLE provider_keys (
              id TEXT PRIMARY KEY, provider_id TEXT NOT NULL REFERENCES providers(id) ON DELETE CASCADE,
              name TEXT NOT NULL, api_key_enc TEXT, models_json TEXT NOT NULL DEFAULT '[]',
              sort_order INTEGER NOT NULL DEFAULT 0, enabled INTEGER NOT NULL DEFAULT 1,
              created_at TEXT NOT NULL, updated_at TEXT NOT NULL
            );
            CREATE TABLE model_routes (
              purpose TEXT PRIMARY KEY CHECK (purpose IN (
                'chat_main', 'utility_default', 'air_judge_a', 'air_judge_b',
                'schedule_planner', 'schedule_revisor', 'memory_summarizer',
                'embedding', 'rerank', 'persona_judge', 'backstage'
              )),
              provider_id TEXT REFERENCES providers(id) ON DELETE SET NULL,
              provider_key_id TEXT REFERENCES provider_keys(id) ON DELETE SET NULL,
              model_id TEXT, params_json TEXT NOT NULL DEFAULT '{{}}', updated_at TEXT NOT NULL
            );
            CREATE TABLE characters (
              id TEXT PRIMARY KEY, name TEXT NOT NULL, aliases_json TEXT NOT NULL DEFAULT '[]',
              avatar_url TEXT, ref_image_asset_id TEXT, ref_image_etag TEXT,
              appearance_tags TEXT NOT NULL DEFAULT '', short_bio TEXT NOT NULL DEFAULT '',
              persona_text TEXT NOT NULL, default_routine_json TEXT NOT NULL DEFAULT '{{}}',
              tts_provider TEXT NOT NULL DEFAULT 'fish_audio', tts_voice_id TEXT,
              tts_config_json TEXT NOT NULL DEFAULT '{{}}', sort_order INTEGER NOT NULL DEFAULT 0,
              enabled INTEGER NOT NULL DEFAULT 1, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
            );
            CREATE TABLE town_places (
              id TEXT PRIMARY KEY, name TEXT NOT NULL, description TEXT NOT NULL DEFAULT '',
              category TEXT NOT NULL DEFAULT 'residential', map_x REAL NOT NULL DEFAULT 50.0,
              map_y REAL NOT NULL DEFAULT 50.0, cover_image_url TEXT, icon TEXT,
              sort_order INTEGER NOT NULL DEFAULT 0, enabled INTEGER NOT NULL DEFAULT 1, created_at TEXT NOT NULL
            );
            CREATE TABLE rooms (
              id TEXT PRIMARY KEY, place_id TEXT NOT NULL REFERENCES town_places(id) ON DELETE CASCADE,
              name TEXT NOT NULL, description TEXT NOT NULL DEFAULT '', room_x REAL NOT NULL DEFAULT 50.0,
              room_y REAL NOT NULL DEFAULT 50.0, bg_image_url TEXT, icon TEXT,
              sort_order INTEGER NOT NULL DEFAULT 0, enabled INTEGER NOT NULL DEFAULT 1, created_at TEXT NOT NULL
            );
            CREATE TABLE schedule_slots (
              id INTEGER PRIMARY KEY AUTOINCREMENT,
              character_id TEXT NOT NULL REFERENCES characters(id) ON DELETE CASCADE,
              local_date TEXT NOT NULL, hour INTEGER NOT NULL CHECK (hour BETWEEN 0 AND 23),
              room_id TEXT REFERENCES rooms(id) ON DELETE SET NULL, activity TEXT NOT NULL,
              detail_note TEXT NOT NULL DEFAULT '', companion_with_json TEXT NOT NULL DEFAULT '[]',
              status TEXT NOT NULL DEFAULT 'planned' CHECK (status IN ('planned', 'in_progress', 'completed', 'modified', 'skipped')),
              execution_receipt TEXT,
              source TEXT NOT NULL DEFAULT 'daily_gen' CHECK (source IN ('daily_gen', 'user_interaction', 'peer_interaction', 'manual')),
              locked_by_user INTEGER NOT NULL DEFAULT 0, updated_at TEXT NOT NULL,
              UNIQUE(character_id, local_date, hour)
            );
            CREATE TABLE llm_call_traces (
              id TEXT PRIMARY KEY,
              purpose TEXT NOT NULL CHECK (purpose IN (
                'chat_main', 'air_judge_a', 'air_judge_b', 'schedule_planner',
                'schedule_revisor', 'memory_summarizer', 'embedding', 'rerank',
                'persona_judge', 'backstage'
              )),
              character_id TEXT, provider_id TEXT, model_id TEXT,
              manifest_json TEXT NOT NULL, wire_request_json TEXT NOT NULL,
              wire_response_meta TEXT NOT NULL DEFAULT '{{}}',
              status TEXT NOT NULL CHECK (status IN ('ok', 'error', 'aborted')),
              created_at TEXT NOT NULL
            );

            INSERT INTO providers (id, name, protocol, base_url, created_at, updated_at)
            VALUES ('p_legacy', 'Legacy', 'openai_chat', 'http://legacy.local/v1', '{now}', '{now}');
            INSERT INTO provider_keys (id, provider_id, name, created_at, updated_at)
            VALUES ('pk_legacy', 'p_legacy', '默认分组', '{now}', '{now}');
            INSERT INTO model_routes (purpose, provider_id, provider_key_id, model_id, params_json, updated_at)
            VALUES ('chat_main', 'p_legacy', 'pk_legacy', 'legacy-model', '{{}}', '{now}');
            INSERT INTO town_places (id, name, created_at) VALUES ('home', '家', '{now}');
            INSERT INTO rooms (id, place_id, name, created_at) VALUES ('home_living', 'home', '客厅', '{now}');
            INSERT INTO characters (id, name, persona_text, created_at, updated_at)
            VALUES ('char_legacy', '旧角色', '人设原文', '{now}', '{now}');
            INSERT INTO schedule_slots (character_id, local_date, hour, room_id, activity, source, updated_at)
            VALUES ('char_legacy', '2026-12-04', 8, 'home_living', '吃早餐', 'daily_gen', '{now}');
            INSERT INTO llm_call_traces (id, purpose, manifest_json, wire_request_json, status, created_at)
            VALUES ('tr_legacy_1', 'chat_main', '{{}}', '{{}}', 'ok', '{now}');
            """
        )
        raw.commit()
    finally:
        raw.close()

    legacy_db = Database(legacy_path)
    await legacy_db.connect()
    try:
        await run_migrations(legacy_db)
        await run_migrations(legacy_db)

        versions = {int(r["version"]) for r in await legacy_db.fetchall("SELECT version FROM schema_migrations")}
        assert {1, 2, 3, 4, 5, 6}.issubset(versions)
        assert versions == set(range(1, SCHEMA_VERSION + 1))

        # Existing data 100% preserved
        cm = await legacy_db.fetchone("SELECT * FROM model_routes WHERE purpose = 'chat_main'")
        assert cm is not None and cm["model_id"] == "legacy-model" and cm["provider_key_id"] == "pk_legacy"
        old_slot = await legacy_db.fetchone("SELECT * FROM schedule_slots WHERE character_id = 'char_legacy' AND hour = 8")
        assert old_slot is not None and old_slot["activity"] == "吃早餐"
        old_trace = await legacy_db.fetchone("SELECT * FROM llm_call_traces WHERE id = 'tr_legacy_1'")
        assert old_trace is not None and old_trace["purpose"] == "chat_main"

        # Newly expanded v5 CHECK constraints work on upgraded legacy DB
        await legacy_db.execute_write(
            """
            INSERT INTO schedule_slots (character_id, local_date, hour, room_id, activity, source, updated_at)
            VALUES ('char_legacy', '2026-12-05', 9, 'home_living', '兜底活动', 'fallback', ?)
            """,
            (now,),
        )
        await legacy_db.execute_write(
            """
            UPDATE model_routes SET provider_id = 'p_legacy', model_id = 'fast-img-prompt', updated_at = ?
            WHERE purpose = 'chat_image_prompt'
            """,
            (now,),
        )
        await legacy_db.execute_write(
            """
            INSERT INTO llm_call_traces (id, purpose, manifest_json, wire_request_json, status, created_at)
            VALUES ('tr_legacy_util', 'utility_default', '{}', '{}', 'ok', ?),
                   ('tr_legacy_img', 'chat_image_prompt', '{}', '{}', 'ok', ?)
            """,
            (now, now),
        )
        await legacy_db.execute_write(
            "INSERT INTO character_window_anchors (character_id, anchor_seq, updated_at) VALUES ('char_legacy', 42, ?)",
            (now,),
        )
        anchor = await legacy_db.fetchone("SELECT anchor_seq FROM character_window_anchors WHERE character_id = 'char_legacy'")
        assert anchor is not None and int(anchor["anchor_seq"]) == 42
    finally:
        await legacy_db.close()


# ---------------------------------------------------------------------------
# 2. Cross-platform binary-safe atomic_write_bytes (\x0a / \x0d / short writes)
# ---------------------------------------------------------------------------


def test_atomic_write_bytes_binary_fidelity_and_short_writes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = (
        b"\x89PNG\r\n\x1a\n"
        + b"\x00\x0a\x0d\x0a\x0d\x0a\x0a\x0d"
        + bytes(range(256))
        + b"\x0aTAIL\x0d"
    )
    target = tmp_path / "binary_sample.bin"

    seen_flags: list[int] = []
    write_chunk_sizes: list[int] = []
    real_open = os.open
    real_write = os.write

    def _spy_open(path: str, flags: int, mode: int = 0o777) -> int:
        seen_flags.append(flags)
        return real_open(path, flags, mode)

    def _short_write(fd: int, data: Any) -> int:
        mv = memoryview(data)
        chunk = mv[:7]
        n = real_write(fd, chunk)
        write_chunk_sizes.append(n)
        return n

    monkeypatch.setattr(os, "open", _spy_open)
    monkeypatch.setattr(os, "write", _short_write)

    atomic_write_bytes(target, payload, mode=0o600)

    assert target.read_bytes() == payload
    assert len(write_chunk_sizes) > 10, "Short-write loop should handle partial os.write calls"
    if hasattr(os, "O_BINARY"):
        assert seen_flags and (seen_flags[0] & os.O_BINARY) == os.O_BINARY
    leftover_tmps = [p for p in tmp_path.iterdir() if ".tmp." in p.name]
    assert leftover_tmps == []


# ---------------------------------------------------------------------------
# 3. P0-4 Android 16 CORS allowlist (https://localhost + capacitor://localhost)
# ---------------------------------------------------------------------------


def test_android16_cors_defaults_and_preflight(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("RP_TOWN_CORS_ORIGINS", raising=False)
    monkeypatch.setenv("RP_TOWN_DISABLE_SCHEDULER", "1")

    settings = Settings(data_dir=tmp_path / "cors_data", admin_password="CorsPass!2026")
    assert "https://localhost" in settings.cors_origins
    assert "capacitor://localhost" in settings.cors_origins
    assert "http://localhost" in settings.cors_origins
    assert "http://127.0.0.1:15173" in settings.cors_origins
    assert "http://localhost:15173" in settings.cors_origins

    app = create_app(settings)
    with TestClient(app) as client:
        for allowed_origin in ("https://localhost", "capacitor://localhost"):
            resp = client.options(
                "/api/auth/me",
                headers={
                    "Origin": allowed_origin,
                    "Access-Control-Request-Method": "GET",
                    "Access-Control-Request-Headers": "Authorization",
                },
            )
            assert resp.status_code == 200, f"Origin {allowed_origin} blocked: {resp.status_code} {resp.text}"
            assert resp.headers.get("access-control-allow-origin") == allowed_origin
            assert resp.headers.get("access-control-allow-credentials") == "true"

        evil_resp = client.options(
            "/api/auth/me",
            headers={
                "Origin": "https://evil.example",
                "Access-Control-Request-Method": "GET",
            },
        )
        assert evil_resp.status_code == 400
        assert evil_resp.headers.get("access-control-allow-origin") is None


# ---------------------------------------------------------------------------
# 4. P1 Auth last_seen_at 5-minute write-lock throttling + sliding 30-day TTL
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_auth_verify_token_throttles_last_seen_writes_and_slides_ttl(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / "auth_throttle", admin_password="ThrottlePass!2026")
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    try:
        await run_migrations(db)
        mono = FakeMonoClock(start=5000.0)
        utc = FakeUtcClock(datetime(2026, 12, 5, 10, 0, 0, tzinfo=timezone.utc))
        auth = AuthService(db, settings, clock=mono, utc_now=utc)

        raw_token, initial_session = await auth.login(
            client_ip="127.0.0.1",
            password="ThrottlePass!2026",
            device_name="pixel-android16",
            device_type="android_apk",
        )
        initial_row = await db.fetchone(
            "SELECT last_seen_at, expires_at FROM auth_sessions WHERE token_hash = ?",
            (initial_session.token_hash,),
        )
        assert initial_row is not None

        update_writes = 0
        real_execute_write = db.execute_write

        async def _counting_execute_write(sql: str, params: Any = ()) -> int:
            nonlocal update_writes
            if "UPDATE auth_sessions" in sql:
                update_writes += 1
            return await real_execute_write(sql, params)

        db.execute_write = _counting_execute_write  # type: ignore[method-assign]

        # 15 rapid/burst verify_token calls within < 300s -> ZERO DB UPDATE writes
        for step in range(15):
            mono.advance(15.0)  # total 225s < 300s
            utc.advance(seconds=15)
            verified = await auth.verify_token(raw_token)
            assert verified is not None
            assert verified.token_hash == initial_session.token_hash
        assert update_writes == 0

        # Advance past 300s threshold and fire 10 concurrent verify_token calls -> EXACTLY 1 DB UPDATE
        mono.advance(80.0)  # total 305s >= 300s
        utc.advance(days=1)
        results = await asyncio.gather(*(auth.verify_token(raw_token) for _ in range(10)))
        assert all(r is not None for r in results)
        assert update_writes == 1

        refreshed_row = await db.fetchone(
            "SELECT last_seen_at, expires_at FROM auth_sessions WHERE token_hash = ?",
            (initial_session.token_hash,),
        )
        assert refreshed_row is not None
        assert refreshed_row["last_seen_at"] > initial_row["last_seen_at"]
        assert refreshed_row["expires_at"] > initial_row["expires_at"]

        # Another burst right after refresh stays throttled (still 1 total write)
        mono.advance(120.0)
        assert await auth.verify_token(raw_token) is not None
        assert update_writes == 1

        # Logout revokes immediately
        await auth.logout(initial_session.token_hash)
        assert await auth.verify_token(raw_token) is None
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 5. P1 Shared httpx.AsyncClient reuse & app lifespan close
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_llm_client_shared_http_pool_reuse_and_app_lifespan(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[STUB] Verify shared AsyncClient stays open across calls and closes on app shutdown."""
    settings = Settings(data_dir=tmp_path / "http_pool", admin_password="PoolPass!2026")
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    try:
        await run_migrations(db)
        secrets = SecretManager(settings.secret_path)
        wire = WireInspector(db, settings)
        now = utc_now_iso()
        enc_key = secrets.encrypt("sk-pool-test-1234")
        await db.execute_write(
            """
            INSERT INTO providers
              (id, name, protocol, base_url, api_key_enc, enabled, created_at, updated_at)
            VALUES ('prov_pool', 'PoolStub', 'openai_chat', 'http://pool-stub.local/v1', ?, 1, ?, ?)
            """,
            (enc_key, now, now),
        )
        await db.execute_write(
            "UPDATE model_routes SET provider_id = 'prov_pool', model_id = 'stub-m1', updated_at = ? WHERE purpose = 'chat_main'",
            (now,),
        )

        seen_paths: list[str] = []

        def _handler(request: httpx.Request) -> httpx.Response:
            seen_paths.append(request.url.path)
            if request.url.path == "/v1/models":
                return httpx.Response(200, json={"data": [{"id": "stub-m1"}]})
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_make_openai_sse(f"reply-{len(seen_paths)}"),
            )

        shared = httpx.AsyncClient(
            transport=httpx.MockTransport(_handler),
            limits=httpx.Limits(max_connections=64, max_keepalive_connections=24),
        )
        try:
            llm = LLMClient(db, secrets, wire, settings, http_client=shared)
            for idx in range(3):
                out = await llm.complete(
                    purpose="chat_main",
                    system_prompt="sys",
                    messages=[{"role": "user", "content": f"ping-{idx}"}],
                    manifest={"idx": idx},
                )
                assert out.content.startswith("reply-")
                assert shared.is_closed is False

            probe = await llm.probe_provider("prov_pool")
            assert probe["ok"] is True
            assert probe["models"] == ["stub-m1"]
            assert shared.is_closed is False

            # External shared client is NOT closed by llm.aclose()
            await llm.aclose()
            assert shared.is_closed is False
        finally:
            await shared.aclose()
        assert shared.is_closed is True
    finally:
        await db.close()

    # App lifespan wires shared pool with 64/24 limits and closes it on shutdown
    monkeypatch.setenv("RP_TOWN_DISABLE_SCHEDULER", "1")
    app_settings = Settings(data_dir=tmp_path / "app_pool", admin_password="PoolPass!2026")
    app = create_app(app_settings)
    with TestClient(app) as client:
        assert client.get("/api/health").status_code == 200
        shared_client: httpx.AsyncClient = app.state.shared_http_client
        assert shared_client is app.state.container.llm_client._http_client
        assert shared_client.is_closed is False
        pool_limits = shared_client._transport._pool._max_connections  # type: ignore[attr-defined]
        keepalive_limits = shared_client._transport._pool._max_keepalive_connections  # type: ignore[attr-defined]
        assert pool_limits == SHARED_HTTP_MAX_CONNECTIONS == 64
        assert keepalive_limits == SHARED_HTTP_MAX_KEEPALIVE_CONNECTIONS == 24
    assert app.state.shared_http_client.is_closed is True


# ---------------------------------------------------------------------------
# 6. P1 Nightly ops maintenance (sessions, proactive drops, orphan uploads GC, WAL) + /api/health
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ops_maintenance_gc_safety_and_health_endpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(data_dir=tmp_path / "ops_gc", admin_password="OpsPass!2026")
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    try:
        await run_migrations(db)
        now_dt = datetime(2026, 12, 5, 4, 0, 0, tzinfo=timezone.utc)
        now_iso = now_dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        old_35d_iso = (now_dt - timedelta(days=35)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        recent_2d_iso = (now_dt - timedelta(days=2)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        future_10d_iso = (now_dt + timedelta(days=10)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")

        # Seed sessions (1 expired, 1 active)
        await db.execute_write(
            """
            INSERT INTO auth_sessions (token_hash, device_name, device_type, created_at, expires_at, last_seen_at)
            VALUES (?, 'old', 'web', ?, ?, ?),
                   (?, 'active', 'web', ?, ?, ?)
            """,
            (
                hash_token("expired-tok"),
                old_35d_iso,
                recent_2d_iso,
                old_35d_iso,
                hash_token("active-tok"),
                recent_2d_iso,
                future_10d_iso,
                now_iso,
            ),
        )

        # Seed character & proactive records
        await db.execute_write(
            "INSERT INTO characters (id, name, persona_text, created_at, updated_at) VALUES ('char_gc', '白桃', '人设', ?, ?)",
            (now_iso, now_iso),
        )
        await db.execute_write(
            """
            INSERT INTO proactive_records (character_id, intent, dedupe_key, status, created_at, updated_at)
            VALUES ('char_gc', 'care', 'dk_old_drop', 'judged_drop', ?, ?),
                   ('char_gc', 'care', 'dk_recent_drop', 'judged_drop', ?, ?),
                   ('char_gc', 'care', 'dk_old_sent', 'dispatched', ?, ?)
            """,
            (old_35d_iso, old_35d_iso, recent_2d_iso, recent_2d_iso, old_35d_iso, old_35d_iso),
        )

        # Seed timeline messages (1 active with attachment, 1 recalled with attachment)
        active_att = json.dumps(
            [{"id": "img_active_ref", "filename": "img_active_ref.png", "mime": "image/png"}]
        )
        recalled_att = json.dumps(
            [{"id": "img_recalled_only", "filename": "img_recalled_only.png", "mime": "image/png"}]
        )
        active_msg_id = await db.execute_write(
            """
            INSERT INTO timeline_messages
              (seq, channel, room_key, sender_type, sender_id, visible_char_ids_json, content, attachments_json, recalled_at, created_at)
            VALUES (1, 'phone', 'phone:dm:char_gc', 'user', 'user', '["char_gc"]', '看这张图', ?, NULL, ?)
            """,
            (active_att, now_iso),
        )
        await db.execute_write(
            """
            INSERT INTO timeline_messages
              (seq, channel, room_key, sender_type, sender_id, visible_char_ids_json, content, attachments_json, recalled_at, created_at)
            VALUES (2, 'phone', 'phone:dm:char_gc', 'user', 'user', '["char_gc"]', '撤回的图', ?, ?, ?)
            """,
            (recalled_att, now_iso, now_iso),
        )

        # Seed pending wardrobe gift referencing an upload
        await db.execute_write(
            """
            INSERT INTO wardrobe_pending_gifts
              (id, room_key, trigger_message_id, source_upload_id, item_json, status, created_at, updated_at)
            VALUES ('gift_1', 'phone:dm:char_gc', ?, 'img_pending_gift', '{}', 'pending', ?, ?)
            """,
            (active_msg_id, now_iso, now_iso),
        )

        # Create 5 upload files with controlled mtimes
        def _put_upload(name: str, age_hours: float) -> Path:
            p = settings.uploads_dir / name
            p.write_bytes(b"\x89PNG\r\n\x1a\n" + name.encode("ascii"))
            ts = now_dt.timestamp() - age_hours * 3600.0
            os.utime(p, (ts, ts))
            return p

        f_orphan_old = _put_upload("img_orphan_old.png", 48.0)
        f_orphan_young = _put_upload("img_orphan_young.png", 2.0)
        f_active_ref = _put_upload("img_active_ref.png", 72.0)
        f_recalled_only = _put_upload("img_recalled_only.png", 48.0)
        f_pending_gift = _put_upload("img_pending_gift.png", 48.0)

        summary = await run_ops_maintenance(
            db,
            settings,
            now_utc=now_dt,
            proactive_drop_retention_days=30,
            orphan_upload_min_age_hours=24.0,
            checkpoint_mode="TRUNCATE",
        )

        assert summary["expired_sessions_deleted"] == 1
        assert summary["proactive_drops_deleted"] == 1
        assert summary["orphan_uploads_deleted"] == 2
        assert summary["uploads_gc_aborted"] is False
        assert summary["wal_checkpoint"]["mode"] == "TRUNCATE"

        # Verify DB survivors
        remaining_sessions = {str(r["device_name"]) for r in await db.fetchall("SELECT device_name FROM auth_sessions")}
        assert remaining_sessions == {"active"}
        remaining_proactive = {str(r["dedupe_key"]) for r in await db.fetchall("SELECT dedupe_key FROM proactive_records")}
        assert remaining_proactive == {"dk_recent_drop", "dk_old_sent"}

        # Verify exact upload survivors vs deletions
        assert not f_orphan_old.exists(), "Old unreferenced upload must be deleted"
        assert not f_recalled_only.exists(), "Old upload referenced only by recalled message must be deleted"
        assert f_orphan_young.exists(), "Young (<24h) unreferenced upload must be kept"
        assert f_active_ref.exists(), "Active message referenced upload must NEVER be deleted"
        assert f_pending_gift.exists(), "Pending wardrobe gift upload must NEVER be deleted"

        # Fail-closed check: corrupt attachments_json aborts upload deletion completely
        f_orphan_guard = _put_upload("img_orphan_guard.png", 96.0)
        await db.execute_write(
            """
            INSERT INTO timeline_messages
              (seq, channel, room_key, sender_type, sender_id, visible_char_ids_json, content, attachments_json, recalled_at, created_at)
            VALUES (3, 'phone', 'phone:dm:char_gc', 'user', 'user', '["char_gc"]', '坏JSON', '{not-json', NULL, ?)
            """,
            (now_iso,),
        )
        aborted_summary = await run_ops_maintenance(db, settings, now_utc=now_dt, checkpoint_mode="PASSIVE")
        assert aborted_summary["uploads_gc_aborted"] is True
        assert aborted_summary["orphan_uploads_deleted"] == 0
        assert f_orphan_guard.exists()
    finally:
        await db.close()

    # /api/health reports real APP_VERSION and real scheduler runtime state
    monkeypatch.setenv("RP_TOWN_DISABLE_SCHEDULER", "0")
    app_running = create_app(Settings(data_dir=tmp_path / "health_run", admin_password="HealthPass!2026"))
    with TestClient(app_running) as client:
        h = client.get("/api/health")
        assert h.status_code == 200
        body = h.json()
        assert body["status"] == "ok"
        assert body["db"] == "ok"
        assert APP_VERSION == "1.1.0"
        assert body["version"] == APP_VERSION
        assert body["version"] != "0.1.0"
        assert body["scheduler"] == "running"

    monkeypatch.setenv("RP_TOWN_DISABLE_SCHEDULER", "1")
    app_disabled = create_app(Settings(data_dir=tmp_path / "health_dis", admin_password="HealthPass!2026"))
    with TestClient(app_disabled) as client:
        h2 = client.get("/api/health")
        assert h2.status_code == 200
        assert h2.json()["scheduler"] == "disabled"
        assert h2.json()["version"] == APP_VERSION


# ---------------------------------------------------------------------------
# 7. P1 chat_image_prompt independent route & fallback order
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_chat_image_prompt_route_api_and_fallback_order(tmp_path: Path) -> None:
    """[STUB] Verify chat_image_prompt route metadata, persistence, and chat_image_prompt -> utility_default -> chat_main fallback."""
    settings = Settings(data_dir=tmp_path / "img_route", admin_password="ImgRoutePass!2026")
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    try:
        await run_migrations(db)
        secrets = SecretManager(settings.secret_path)
        wire = WireInspector(db, settings)
        llm_client = LLMClient(db, secrets, wire, settings)

        app = FastAPI()
        app.state.container = AppContainer(
            settings=settings,
            db=db,
            secrets=secrets,
            wire_inspector=wire,
            llm_client=llm_client,
        )

        @app.exception_handler(AppError)
        async def _handle_app_error(_request: Request, exc: AppError) -> JSONResponse:
            return JSONResponse(status_code=exc.status_code, content=exc.to_dict())

        app.dependency_overrides[require_auth] = lambda: None
        app.include_router(providers_api.router)

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as api:
            # Create 3 providers representing dedicated image-prompt model, utility_default, and chat_main
            for pid, pname, model in (
                ("prov_img", "FastImgPrompt", "fast-prompt-model"),
                ("prov_util", "UtilityFast", "cheap-utility-model"),
                ("prov_main", "FlagshipMain", "flagship-main-model"),
            ):
                resp = await api.post(
                    "/api/providers",
                    json={
                        "id": pid,
                        "name": pname,
                        "protocol": "openai_chat",
                        "base_url": f"http://{pid}.local/v1",
                        "api_key": f"sk-{pid}-1234",
                        "models": [model],
                    },
                )
                assert resp.status_code == 201

            # GET /api/model-routes exposes chat_image_prompt with Chinese label & fallback description
            r_list = await api.get("/api/model-routes")
            assert r_list.status_code == 200
            routes_by_purpose = {r["purpose"]: r for r in r_list.json()["routes"]}
            assert "chat_image_prompt" in routes_by_purpose
            assert routes_by_purpose["chat_image_prompt"]["label"] == "生图提示词编写"
            assert "utility_default" in routes_by_purpose["chat_image_prompt"]["description"]
            assert "chat_main" in routes_by_purpose["chat_image_prompt"]["description"]

            # Configure all 3 routes
            r_set = await api.put(
                "/api/model-routes",
                json={
                    "routes": [
                        {"purpose": "chat_image_prompt", "provider_id": "prov_img", "model_id": "fast-prompt-model"},
                        {"purpose": "utility_default", "provider_id": "prov_util", "model_id": "cheap-utility-model"},
                        {"purpose": "chat_main", "provider_id": "prov_main", "model_id": "flagship-main-model"},
                    ]
                },
            )
            assert r_set.status_code == 200

            class _RecordingStubLLM:
                def __init__(self) -> None:
                    self.calls: list[dict[str, Any]] = []

                async def complete(
                    self,
                    *,
                    purpose: str,
                    system_prompt: str,
                    messages: list[dict[str, Any]],
                    manifest: dict[str, Any] | Any = None,
                    character_id: str | None = None,
                ) -> LLMResult:
                    self.calls.append({"purpose": purpose, "manifest": manifest})
                    await wire.record_trace(
                        purpose=purpose,
                        character_id=character_id,
                        provider_id="stub",
                        model_id=f"model-for-{purpose}",
                        manifest=manifest or {},
                        wire_request={"messages": messages},
                        response_meta={"ok": True},
                        status="ok",
                    )
                    return LLMResult(
                        content="1girl, solo, cozy cafe, soft sunlight, smiling",
                        thought_content="",
                        raw_reasoning="",
                        trace_id=f"tr_{len(self.calls)}",
                    )

            stub_llm = _RecordingStubLLM()
            target_msg = {"id": 10, "sender_id": "char_a", "sender_name": "林晚", "content": "窗外起风啦"}
            primary_char = {"id": "char_a", "name": "林晚", "short_bio": "银发少女", "persona_text": "银发琥珀眼"}

            # 1) All 3 configured -> uses chat_image_prompt
            assert await resolve_chat_image_prompt_purpose(db) == "chat_image_prompt"
            resolved_1 = await llm_client.resolve_route("chat_image_prompt")
            assert resolved_1.model_id == "fast-prompt-model"
            p1 = await build_image_prompt_with_chat_main(
                db,
                stub_llm,
                mode="scene",
                backend_type="sta1n",
                target_msg=target_msg,
                primary_char=primary_char,
            )
            assert "1girl" in p1
            assert stub_llm.calls[-1]["purpose"] == "chat_image_prompt"

            # 2) Clear chat_image_prompt -> falls back to utility_default
            await api.put(
                "/api/model-routes",
                json={"purpose": "chat_image_prompt", "provider_id": None, "model_id": None},
            )
            assert await resolve_chat_image_prompt_purpose(db) == "utility_default"
            resolved_2 = await llm_client.resolve_route("chat_image_prompt")
            assert resolved_2.model_id == "cheap-utility-model"
            await build_image_prompt_with_chat_main(
                db,
                stub_llm,
                mode="scene",
                backend_type="sta1n",
                target_msg=target_msg,
                primary_char=primary_char,
            )
            assert stub_llm.calls[-1]["purpose"] == "utility_default"

            # 3) Clear utility_default too -> falls back to chat_main
            await api.put(
                "/api/model-routes",
                json={"purpose": "utility_default", "provider_id": None, "model_id": None},
            )
            assert await resolve_chat_image_prompt_purpose(db) == "chat_main"
            resolved_3 = await llm_client.resolve_route("chat_image_prompt")
            assert resolved_3.model_id == "flagship-main-model"
            await build_image_prompt_with_chat_main(
                db,
                stub_llm,
                mode="selfie",
                backend_type="sta1n",
                target_msg=target_msg,
                primary_char=primary_char,
            )
            assert stub_llm.calls[-1]["purpose"] == "chat_main"

            # Prompt Inspector latest-chat remains completely unpolluted
            assert await wire.get_latest_chat_trace() is None
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 8. Deploy backup.sh & restore.sh LF line-ending, embedded Python & media contract
# ---------------------------------------------------------------------------


def test_backup_and_restore_scripts_contract() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    backup_sh = repo_root / "deploy" / "scripts" / "backup.sh"
    restore_sh = repo_root / "deploy" / "scripts" / "restore.sh"
    deploy_sh = repo_root / "deploy" / "scripts" / "deploy.sh"

    for script_path in (backup_sh, restore_sh, deploy_sh):
        raw = script_path.read_bytes()
        assert b"\r\n" not in raw, f"{script_path.name} must use pure LF line endings"
        text = raw.decode("utf-8")
        py_blocks = re.findall(r"<<'PYEOF'\n(.*?)\nPYEOF", text, flags=re.DOTALL)
        assert py_blocks, f"Expected embedded Python block(s) in {script_path.name}"
        for idx, block in enumerate(py_blocks):
            compile(block, f"{script_path.name}:PYEOF#{idx}", "exec")

    backup_text = backup_sh.read_text(encoding="utf-8")
    for expected_dir in ("map-assets", "wardrobe-assets", "generated-images", "uploads", "character-assets", "user-assets"):
        assert expected_dir in backup_text
    assert 'MEDIA_CANDIDATE_DIRS=("map-assets" "wardrobe-assets" "generated-images" "uploads" "character-assets" "user-assets")' in backup_text
    assert "media-${STAMP}.tar.gz" in backup_text
    assert ".sha256" in backup_text

    restore_text = restore_sh.read_text(encoding="utf-8")
    for expected_dir in ("audio", "uploads", "map-assets", "wardrobe-assets", "generated-images", "character-assets", "user-assets"):
        assert expected_dir in restore_text
    assert "media-*.tar.gz" in restore_text
    assert "SHA-256 mismatch for media archive" in restore_text

    deploy_text = deploy_sh.read_text(encoding="utf-8")
    assert "# >>> RP-TOWN-MANAGED-START >>>" in deploy_text
    assert "# <<< RP-TOWN-MANAGED-END <<<" in deploy_text
    systemd_services = {p.name for p in (repo_root / "deploy" / "systemd").glob("*.service")}
    assert systemd_services == {"ntfy.service", "rp-town-backup.service", "rp-town.service"}, (
        f"Unexpected systemd service units: {sorted(systemd_services)}"
    )
