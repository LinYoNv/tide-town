"""Comprehensive unit & integration tests for Tide Town v1.1.0 Wave 1 B4 deliverables:
- Version 1.1.0 alignment across config.py, pyproject.toml, and api/auth.py
- Deploy backup.sh / restore.sh (`user-assets`) & rp-town.caddy (`68MB`) contracts
- C1: GET /api/system/storage-status
- C2: Default weak-password detection, POST /api/auth/change-password, GET/DELETE /api/auth/sessions
- C3: GET /api/system/readiness & GET /api/system/llm-stats
- D5: GET/POST/DELETE /api/system/fridge-notes (max 3, verbatim text, auto-prune expired)
- F1: GET /api/characters/{id}/bond-book (read-only aggregation, zero numbers, strict cross-char isolation)
- F2: SillyTavern PNG v2/v3 & JSON import + Tide Town .zip export/import roundtrip + Zip Slip/symlink/limit defenses
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import json
import re
import sqlite3
import subprocess
import sys
import tarfile
import threading
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from PIL import Image, PngImagePlugin
from starlette.websockets import WebSocketDisconnect

from app.api import auth as auth_api
from app.auth import service as auth_service_mod
from app.auth.service import DEFAULT_DEV_PASSWORD, AuthService
from app.config import APP_VERSION, AppError, Settings
from app.db.database import Database, utc_now_iso
from app.db.migrations import run_migrations
from app.main import create_app
from app.realtime.ws_hub import WSHub
from app.world.character_pack import CHAR_ZIP_MAX_FILES
from app.world.state_service import CARE_WARMTH_LABEL

STRONG_PASSWORD = "TideTown!Strong2026"


@pytest.fixture(autouse=True)
def _disable_bg_scheduler(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RP_TOWN_DISABLE_SCHEDULER", "1")


def _make_pillow_png(
    color: tuple[int, int, int] = (120, 175, 210),
    *,
    size: tuple[int, int] = (8, 8),
    text_chunks: dict[str, str] | None = None,
) -> bytes:
    img = Image.new("RGB", size, color)
    pnginfo = PngImagePlugin.PngInfo()
    for key, val in (text_chunks or {}).items():
        pnginfo.add_text(key, val)
    buf = io.BytesIO()
    img.save(buf, format="PNG", pnginfo=pnginfo)
    return buf.getvalue()


def _b64_json(obj: dict[str, Any]) -> str:
    raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
    return base64.b64encode(raw).decode("ascii")


def _login(
    client: TestClient,
    password: str,
    *,
    device_name: str = "pytest-web",
    device_type: str = "web",
) -> tuple[str, dict[str, str]]:
    resp = client.post(
        "/api/auth/login",
        json={
            "password": password,
            "device_name": device_name,
            "device_type": device_type,
            "issue_token": True,
        },
    )
    assert resp.status_code == 200, resp.text
    token = resp.json()["token"]
    assert isinstance(token, str) and token
    return token, {"Authorization": f"Bearer {token}"}


def _run_on_client_loop(client: TestClient, coro_factory):
    portal = getattr(client, "portal", None)
    assert portal is not None
    return portal.call(coro_factory)


# ---------------------------------------------------------------------------
# 1. Version 1.1.0 & Deploy Scripts / Caddy Static Contracts
# ---------------------------------------------------------------------------


def test_version_110_and_deploy_scripts_and_caddy_contract() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    assert APP_VERSION == "1.1.0"
    assert auth_api.APP_VERSION == "1.1.0"

    pyproject_text = (repo_root / "backend" / "pyproject.toml").read_text(encoding="utf-8")
    assert 'version = "1.1.0"' in pyproject_text

    backup_sh = repo_root / "deploy" / "scripts" / "backup.sh"
    restore_sh = repo_root / "deploy" / "scripts" / "restore.sh"
    caddy_file = repo_root / "deploy" / "caddy" / "rp-town.caddy"

    for path in (backup_sh, restore_sh, caddy_file):
        raw = path.read_bytes()
        assert b"\r\n" not in raw, f"{path.name} must use pure LF line endings"

    # Embedded Python blocks in backup.sh and restore.sh must compile cleanly
    for script_path in (backup_sh, restore_sh):
        text = script_path.read_text(encoding="utf-8")
        py_blocks = re.findall(r"<<'PYEOF'\n(.*?)\nPYEOF", text, flags=re.DOTALL)
        assert py_blocks
        for idx, block in enumerate(py_blocks):
            compile(block, f"{script_path.name}:PYEOF#{idx}", "exec")

    backup_text = backup_sh.read_text(encoding="utf-8")
    assert (
        'MEDIA_CANDIDATE_DIRS=("map-assets" "wardrobe-assets" "generated-images" '
        '"uploads" "character-assets" "user-assets")'
    ) in backup_text

    restore_text = restore_sh.read_text(encoding="utf-8")
    assert '"user-assets"' in restore_text
    assert 'ALL_DATA_SUBDIRS=("audio" "uploads" "map-assets" "wardrobe-assets" "generated-images" "character-assets" "user-assets")' in restore_text
    assert 'for mdir in "map-assets" "wardrobe-assets" "generated-images" "uploads" "character-assets" "user-assets"; do' in restore_text

    caddy_text = caddy_file.read_text(encoding="utf-8")
    block_8411 = caddy_text.split("\n:8416 {")[0]
    assert ":8411 {" in block_8411
    assert "max_size 68MB" in block_8411
    assert "max_size 20MB" not in block_8411


# ---------------------------------------------------------------------------
# 2. C2 Default Password Detection, Change Password & Session Management
# ---------------------------------------------------------------------------


def test_c2_default_password_change_password_and_sessions(tmp_path: Path) -> None:
    # Start without RP_TOWN_PASSWORD so AuthService initializes default dev password
    settings = Settings(data_dir=tmp_path / "auth_data", admin_password="")
    app = create_app(settings)

    with TestClient(app) as client:
        # Unauthenticated calls must be rejected
        assert client.get("/api/auth/sessions").status_code == 401
        assert client.post(
            "/api/auth/change-password",
            json={"old_password": DEFAULT_DEV_PASSWORD, "new_password": STRONG_PASSWORD},
        ).status_code == 401

        # Log in on two devices with default password
        tok_a, hdr_a = _login(client, DEFAULT_DEV_PASSWORD, device_name="Mac-Chrome", device_type="web")
        tok_b, hdr_b = _login(client, DEFAULT_DEV_PASSWORD, device_name="Phone-APK", device_type="android_apk")

        # /api/auth/me reports is_default_password=True and opaque session_id
        me_a = client.get("/api/auth/me", headers=hdr_a)
        assert me_a.status_code == 200
        me_a_data = me_a.json()
        assert me_a_data["is_default_password"] is True
        assert me_a_data["session_id"].startswith("sess_")
        assert tok_a not in json.dumps(me_a_data)

        # Inject an expired session directly in DB to ensure list_sessions excludes expired rows
        expired_iso = (datetime.now(timezone.utc) - timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        now_iso = utc_now_iso()

        async def _seed_expired_session() -> list[str]:
            await app.state.container.db.execute_write(
                """
                INSERT INTO auth_sessions (token_hash, device_name, device_type, created_at, expires_at, last_seen_at)
                VALUES ('deadbeef' || '00000000000000000000000000000000000000000000000000000000',
                        'Expired-Tablet', 'web', ?, ?, ?)
                """,
                (expired_iso, expired_iso, expired_iso),
            )
            rows = await app.state.container.db.fetchall("SELECT token_hash FROM auth_sessions")
            return [str(r["token_hash"]) for r in rows]

        db_token_hashes = _run_on_client_loop(client, _seed_expired_session)

        # GET /api/auth/sessions lists only the 2 active sessions, never leaking raw tokens or token_hashes
        sess_resp = client.get("/api/auth/sessions", headers=hdr_a)
        assert sess_resp.status_code == 200
        sess_body = sess_resp.json()
        sess_text = json.dumps(sess_body)
        assert sess_body["total"] == 2
        assert len(sess_body["sessions"]) == 2
        assert tok_a not in sess_text and tok_b not in sess_text
        for th in db_token_hashes:
            assert th not in sess_text

        by_name = {s["device_name"]: s for s in sess_body["sessions"]}
        assert set(by_name.keys()) == {"Mac-Chrome", "Phone-APK"}
        assert by_name["Mac-Chrome"]["is_current"] is True
        assert by_name["Phone-APK"]["is_current"] is False
        assert by_name["Phone-APK"]["device_type"] == "android_apk"
        sess_a_id = by_name["Mac-Chrome"]["id"]
        sess_b_id = by_name["Phone-APK"]["id"]

        # Self-revocation via DELETE /api/auth/sessions/{current} is blocked
        self_kick = client.delete(f"/api/auth/sessions/{sess_a_id}", headers=hdr_a)
        assert self_kick.status_code == 400
        assert self_kick.json()["error"]["code"] == "ERR_CANNOT_REVOKE_CURRENT_SESSION"
        assert client.get("/api/auth/me", headers=hdr_a).status_code == 200

        # Revoking non-existent session -> 404
        assert client.delete("/api/auth/sessions/sess_000000000000000000000000", headers=hdr_a).status_code == 404

        # Revoking remote session succeeds and immediately invalidates device B
        kick_b = client.delete(f"/api/auth/sessions/{sess_b_id}", headers=hdr_a)
        assert kick_b.status_code == 200
        assert kick_b.json()["revoked"] is True
        assert client.get("/api/auth/me", headers=hdr_b).status_code == 401
        assert client.get("/api/auth/me", headers=hdr_a).status_code == 200

        # Log in a 3rd device C before testing change-password revocation
        _tok_c, hdr_c = _login(client, DEFAULT_DEV_PASSWORD, device_name="Pad-Web", device_type="web")
        assert client.get("/api/auth/me", headers=hdr_c).status_code == 200

        # Negative change-password cases
        r_wrong = client.post(
            "/api/auth/change-password",
            json={"old_password": "wrong-password", "new_password": STRONG_PASSWORD},
            headers=hdr_a,
        )
        assert r_wrong.status_code == 400
        assert r_wrong.json()["error"]["code"] == "ERR_INVALID_CREDENTIALS"

        r_short = client.post(
            "/api/auth/change-password",
            json={"old_password": DEFAULT_DEV_PASSWORD, "new_password": "1234567"},
            headers=hdr_a,
        )
        assert r_short.status_code == 400
        assert r_short.json()["error"]["code"] == "ERR_WEAK_PASSWORD"

        r_dev_pw = client.post(
            "/api/auth/change-password",
            json={"old_password": DEFAULT_DEV_PASSWORD, "new_password": DEFAULT_DEV_PASSWORD},
            headers=hdr_a,
        )
        assert r_dev_pw.status_code == 400
        assert r_dev_pw.json()["error"]["code"] == "ERR_WEAK_PASSWORD"

        # Valid change-password revokes other sessions (device C) while keeping device A logged in
        r_ok = client.post(
            "/api/auth/change-password",
            json={
                "old_password": DEFAULT_DEV_PASSWORD,
                "new_password": STRONG_PASSWORD,
                "revoke_other_sessions": True,
            },
            headers=hdr_a,
        )
        assert r_ok.status_code == 200
        ok_data = r_ok.json()
        assert ok_data["ok"] is True
        assert ok_data["revoked_sessions_count"] == 1
        assert ok_data["is_default_password"] is False

        # Device A stays valid with is_default_password=False; Device C is kicked
        me_a_after = client.get("/api/auth/me", headers=hdr_a)
        assert me_a_after.status_code == 200
        assert me_a_after.json()["is_default_password"] is False
        assert client.get("/api/auth/me", headers=hdr_c).status_code == 401

        # Old password rejected; new password accepted
        bad_login = client.post("/api/auth/login", json={"password": DEFAULT_DEV_PASSWORD})
        assert bad_login.status_code == 401
        _tok_d, hdr_d = _login(client, STRONG_PASSWORD, device_name="New-Device")
        assert client.get("/api/auth/me", headers=hdr_d).status_code == 200


# ---------------------------------------------------------------------------
# 3. C1 storage-status, C3 readiness & llm-stats
# ---------------------------------------------------------------------------


def test_c1_storage_status_and_c3_readiness_and_llm_stats(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / "ops_data", admin_password="")
    app = create_app(settings)

    with TestClient(app) as client:
        # Auth required on all 3 endpoints
        assert client.get("/api/system/storage-status").status_code == 401
        assert client.get("/api/system/readiness").status_code == 401
        assert client.get("/api/system/llm-stats").status_code == 401

        _tok, headers = _login(client, DEFAULT_DEV_PASSWORD)

        # --- C1 storage-status ---
        (settings.user_assets_dir / "ua_sample.bin").write_bytes(b"A" * 1234)
        (settings.uploads_dir / "up_sample.bin").write_bytes(b"B" * 567)

        st_resp = client.get("/api/system/storage-status", headers=headers)
        assert st_resp.status_code == 200
        st = st_resp.json()
        assert st["app_version"] == "1.1.0"
        assert st["scheduler_running"] is False
        assert st["db_size_bytes"] > 0
        assert st["wal_size_bytes"] >= 0
        dirs_by_name = {d["name"]: d for d in st["media_dirs"]}
        assert "user-assets" in dirs_by_name
        assert dirs_by_name["user-assets"]["exists"] is True
        assert dirs_by_name["user-assets"]["file_count"] == 1
        assert dirs_by_name["user-assets"]["bytes"] == 1234
        assert dirs_by_name["uploads"]["file_count"] == 1
        assert dirs_by_name["uploads"]["bytes"] == 567
        expected_total = st["db_size_bytes"] + st["wal_size_bytes"] + sum(d["bytes"] for d in st["media_dirs"])
        assert st["total_bytes"] == expected_total

        # --- C3 readiness progression ---
        r0 = client.get("/api/system/readiness", headers=headers).json()
        assert r0 == {
            "has_chat_main": False,
            "active_character_count": 0,
            "is_default_password": True,
            "ready": False,
        }

        # Step 1: change default password
        assert client.post(
            "/api/auth/change-password",
            json={"old_password": DEFAULT_DEV_PASSWORD, "new_password": STRONG_PASSWORD},
            headers=headers,
        ).status_code == 200
        r1 = client.get("/api/system/readiness", headers=headers).json()
        assert r1["is_default_password"] is False
        assert r1["ready"] is False

        # Step 2: add 1 enabled + 1 disabled character -> active_character_count == 1
        assert client.post(
            "/api/characters",
            json={"id": "char_ready", "name": "林汐", "persona_text": "温柔的镇民", "enabled": True},
            headers=headers,
        ).status_code == 201
        assert client.post(
            "/api/characters",
            json={"id": "char_disabled", "name": "休眠角色", "persona_text": "休眠中", "enabled": False},
            headers=headers,
        ).status_code == 201
        r2 = client.get("/api/system/readiness", headers=headers).json()
        assert r2["active_character_count"] == 1
        assert r2["ready"] is False

        # Step 3: add enabled provider + chat_main route -> ready=True
        assert client.post(
            "/api/providers",
            json={
                "id": "prov_main",
                "name": "MainProvider",
                "protocol": "openai_chat",
                "base_url": "http://127.0.0.1:9999/v1",
                "api_key": "sk-test-ready",
                "models": ["model-main"],
            },
            headers=headers,
        ).status_code == 201
        assert client.put(
            "/api/model-routes",
            json={"purpose": "chat_main", "provider_id": "prov_main", "model_id": "model-main"},
            headers=headers,
        ).status_code == 200
        r3 = client.get("/api/system/readiness", headers=headers).json()
        assert r3 == {
            "has_chat_main": True,
            "active_character_count": 1,
            "is_default_password": False,
            "ready": True,
        }

        # Disabling the provider flips has_chat_main & ready back to False
        assert client.put(
            "/api/providers/prov_main",
            json={"enabled": False},
            headers=headers,
        ).status_code == 200
        r4 = client.get("/api/system/readiness", headers=headers).json()
        assert r4["has_chat_main"] is False
        assert r4["ready"] is False

        # --- C3 llm-stats real aggregation ---
        now_utc = datetime.now(timezone.utc)
        recent_iso = (now_utc - timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        old_iso = (now_utc - timedelta(hours=40)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")

        async def _seed_traces() -> None:
            db = app.state.container.db
            rows = [
                # OpenAI Chat ok with cached tokens
                (
                    "tr_stat_1",
                    "chat_main",
                    json.dumps(
                        {
                            "latency_ms": 1000,
                            "usage": {
                                "prompt_tokens": 1000,
                                "completion_tokens": 200,
                                "prompt_tokens_details": {"cached_tokens": 800},
                            },
                        }
                    ),
                    "ok",
                    recent_iso,
                ),
                # OpenAI Responses ok with input_tokens_details.cached_tokens
                (
                    "tr_stat_2",
                    "chat_main",
                    json.dumps(
                        {
                            "latency_ms": 600,
                            "usage": {
                                "input_tokens": 500,
                                "output_tokens": 100,
                                "input_tokens_details": {"cached_tokens": 250},
                            },
                        }
                    ),
                    "ok",
                    recent_iso,
                ),
                # Error trace with malformed JSON wire_response_meta -> must not crash
                ("tr_stat_3", "chat_main", "{broken-json", "error", recent_iso),
                # Gemini Native usage on utility_default
                (
                    "tr_stat_4",
                    "utility_default",
                    json.dumps(
                        {
                            "latency_ms": 400,
                            "usage": {
                                "prompt_tokens": 400,
                                "completion_tokens": 50,
                                "raw": {"cachedContentTokenCount": 100},
                            },
                        }
                    ),
                    "ok",
                    recent_iso,
                ),
                # Older trace (40h ago): excluded at hours=24, included at hours=72
                (
                    "tr_stat_old",
                    "backstage",
                    json.dumps({"latency_ms": 300, "usage": {"prompt_tokens": 200, "completion_tokens": 40}}),
                    "ok",
                    old_iso,
                ),
            ]
            async with db.write_transaction() as conn:
                for tid, purpose, meta, status, ts in rows:
                    await conn.execute(
                        """
                        INSERT INTO llm_call_traces
                          (id, purpose, manifest_json, wire_request_json, wire_response_meta, status, created_at)
                        VALUES (?, ?, '{}', '{}', ?, ?, ?)
                        """,
                        (tid, purpose, meta, status, ts),
                    )

        _run_on_client_loop(client, _seed_traces)

        stats_24 = client.get("/api/system/llm-stats?hours=24", headers=headers)
        assert stats_24.status_code == 200
        s24 = stats_24.json()
        assert s24["hours"] == 24
        routes_map = {r["route_name"]: r for r in s24["routes"]}
        assert set(routes_map.keys()) == {"chat_main", "utility_default"}

        cm = routes_map["chat_main"]
        assert cm["call_count"] == 3
        assert cm["error_count"] == 1
        assert cm["avg_latency_ms"] == 800.0  # (1000 + 600) / 2 valid latency samples
        assert cm["prompt_tokens"] == 1500
        assert cm["completion_tokens"] == 300
        assert cm["cached_tokens"] == 1050
        assert cm["cache_hit_ratio"] == round(1050 / 1500, 4)

        ud = routes_map["utility_default"]
        assert ud["call_count"] == 1
        assert ud["error_count"] == 0
        assert ud["cached_tokens"] == 100
        assert ud["cache_hit_ratio"] == 0.25

        tot = s24["total"]
        assert tot["call_count"] == 4
        assert tot["error_count"] == 1
        assert tot["prompt_tokens"] == 1900
        assert tot["completion_tokens"] == 350
        assert tot["cached_tokens"] == 1150

        stats_72 = client.get("/api/system/llm-stats?hours=72", headers=headers).json()
        assert stats_72["total"]["call_count"] == 5
        assert any(r["route_name"] == "backstage" for r in stats_72["routes"])

        # Out-of-range hours rejected
        assert client.get("/api/system/llm-stats?hours=0", headers=headers).status_code == 422
        assert client.get("/api/system/llm-stats?hours=999", headers=headers).status_code == 422


# ---------------------------------------------------------------------------
# 4. D5 Fridge Notes CRUD + Max 3 Limit + Auto Expiry + Verbatim Text
# ---------------------------------------------------------------------------


def test_d5_fridge_notes_crud_limits_expiry_and_verbatim(tmp_path: Path) -> None:
    app = create_app(Settings(data_dir=tmp_path / "fridge_data", admin_password=STRONG_PASSWORD))

    with TestClient(app) as client:
        assert client.get("/api/system/fridge-notes").status_code == 401
        _tok, headers = _login(client, STRONG_PASSWORD)

        # Initially empty
        g0 = client.get("/api/system/fridge-notes", headers=headers)
        assert g0.status_code == 200
        assert g0.json() == {"notes": [], "max_count": 3}

        # Validation negative cases
        assert client.post("/api/system/fridge-notes", json={"text": "   ", "ttl_hours": 24}, headers=headers).status_code == 400
        assert client.post("/api/system/fridge-notes", json={"text": "x" * 121, "ttl_hours": 24}, headers=headers).status_code == 400
        assert client.post("/api/system/fridge-notes", json={"text": "买牛奶", "ttl_hours": 12}, headers=headers).status_code == 400

        # Create 3 notes; verify verbatim whitespace preservation on note 1
        verbatim_text = "  明天早起一起去买草莓吐司  "
        c1 = client.post("/api/system/fridge-notes", json={"text": verbatim_text, "ttl_hours": 48}, headers=headers)
        assert c1.status_code == 201
        note1 = c1.json()["note"]
        assert note1["text"] == verbatim_text
        assert note1["ttl_hours"] == 48

        c2 = client.post("/api/system/fridge-notes", json={"text": "冰箱里有冰镇蜜桃乌龙", "ttl_hours": 24}, headers=headers)
        assert c2.status_code == 201
        note2 = c2.json()["note"]

        c3 = client.post("/api/system/fridge-notes", json={"text": "晚上八点一起看电影", "ttl_hours": 24}, headers=headers)
        assert c3.status_code == 201
        note3 = c3.json()["note"]

        # 4th note rejected with clear 400
        c4 = client.post("/api/system/fridge-notes", json={"text": "第四张贴不下", "ttl_hours": 24}, headers=headers)
        assert c4.status_code == 400
        assert c4.json()["error"]["code"] == "ERR_FRIDGE_NOTES_FULL"

        # Verify persisted in system_config under fridge_notes_json with verbatim text
        async def _read_raw_fridge() -> Any:
            return await app.state.container.db.get_config("fridge_notes_json")

        stored = _run_on_client_loop(client, _read_raw_fridge)
        assert isinstance(stored, list) and len(stored) == 3
        assert stored[0]["text"] == verbatim_text

        # Delete note 2 -> 2 remaining; deleting again -> 404
        d2 = client.delete(f"/api/system/fridge-notes/{note2['id']}", headers=headers)
        assert d2.status_code == 200
        assert d2.json()["ok"] is True
        assert [n["id"] for n in d2.json()["notes"]] == [note1["id"], note3["id"]]
        assert client.delete(f"/api/system/fridge-notes/{note2['id']}", headers=headers).status_code == 404

        # Inject an expired note in DB -> GET auto-cleans expired item and persists cleanup
        past_iso = (datetime.now(timezone.utc) - timedelta(minutes=5)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")

        async def _inject_expired() -> None:
            cur = await app.state.container.db.get_config("fridge_notes_json", [])
            cur.append(
                {
                    "id": "fn_expired_01",
                    "text": "已经过期的旧纸条",
                    "ttl_hours": 24,
                    "created_at": past_iso,
                    "expires_at": past_iso,
                }
            )
            await app.state.container.db.set_config("fridge_notes_json", cur)

        _run_on_client_loop(client, _inject_expired)

        g_after = client.get("/api/system/fridge-notes", headers=headers)
        assert g_after.status_code == 200
        ids_after = [n["id"] for n in g_after.json()["notes"]]
        assert ids_after == [note1["id"], note3["id"]]

        stored_after_prune = _run_on_client_loop(client, _read_raw_fridge)
        assert [n["id"] for n in stored_after_prune] == [note1["id"], note3["id"]]


# ---------------------------------------------------------------------------
# 5. F1 Bond Book Pure Read-Only Aggregation & Strict Cross-Character Isolation
# ---------------------------------------------------------------------------


def test_f1_bond_book_aggregation_and_cross_character_isolation(tmp_path: Path) -> None:
    app = create_app(Settings(data_dir=tmp_path / "bond_data", admin_password=STRONG_PASSWORD))

    with TestClient(app) as client:
        assert client.get("/api/characters/char_a/bond-book").status_code == 401
        _tok, headers = _login(client, STRONG_PASSWORD)
        assert client.get("/api/characters/missing_char/bond-book", headers=headers).status_code == 404

        # Create 3 characters
        for cid, name, aliases in (
            ("char_a", "林汐", ["汐汐"]),
            ("char_b", "苏黎", ["小黎"]),
            ("char_c", "沈澄", ["澄澄"]),
        ):
            r = client.post(
                "/api/characters",
                json={"id": cid, "name": name, "aliases": aliases, "persona_text": f"{name}人设"},
                headers=headers,
            )
            assert r.status_code == 201

        # Configure an upcoming important date (5 days from today)
        today_local = datetime.now(timezone(timedelta(hours=8))).date()
        target_anniv = today_local + timedelta(days=5)
        assert client.put(
            "/api/system/config",
            json={
                "important_dates": [
                    {
                        "id": "ann_test_5d",
                        "title": "海边野餐纪念日",
                        "month": target_anniv.month,
                        "day": target_anniv.day,
                        "is_lunar": False,
                        "note": "带柑橘汽水",
                    }
                ]
            },
            headers=headers,
        ).status_code == 200

        async def _seed_bond_data() -> None:
            db = app.state.container.db
            now_dt = datetime.now(timezone.utc)
            now_iso = now_dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
            three_days_ago = (now_dt - timedelta(days=3)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
            future_iso = (now_dt + timedelta(hours=4)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
            past_iso = (now_dt - timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")

            async with db.write_transaction() as conn:
                # Set char_a creation 3 days ago & active/expired mood conditions
                await conn.execute("UPDATE characters SET created_at = ? WHERE id = 'char_a'", (three_days_ago,))
                await conn.execute(
                    """
                    UPDATE character_states
                    SET mood_joy = 7.8, conditions_json = ?
                    WHERE character_id = 'char_a'
                    """,
                    (
                        json.dumps(
                            [
                                {"label": CARE_WARMTH_LABEL, "category": "care_warmth", "expires_at": future_iso},
                                {"label": "过期心境不该出现", "category": "mood", "expires_at": past_iso},
                            ],
                            ensure_ascii=False,
                        ),
                    ),
                )

                # Timeline messages:
                # seq 1: user -> char_a in home_living (in_person)
                # seq 2: char_a reply in home_living (bookmarked!)
                # seq 3: char_a reply in cafe_window
                # seq 4: char_a phone DM
                # seq 5: char_a RECALLED message (must NOT count!)
                # seq 6: char_b ONLY message (bookmarked! must NOT count for char_a!)
                # seq 7 & 8: backstage co-appearance of char_a & char_b (1 episode via trace_id)
                # seq 9: backstage of char_b & char_c WITHOUT char_a (must NOT leak char_c!)
                msgs = [
                    (1, "in_person", "in_person:home_living", "home_living", "user", "user", '["char_a"]', "早安林汐", None, None, three_days_ago),
                    (2, "in_person", "in_person:home_living", "home_living", "character", "char_a", '["char_a"]', "早安呀，今天海风很轻", None, None, three_days_ago),
                    (3, "in_person", "in_person:cafe_window", "cafe_window", "character", "char_a", '["char_a"]', "窗边位置给你留好了", None, None, now_iso),
                    (4, "phone", "phone:dm:char_a", None, "character", "char_a", '["char_a"]', "晚点记得带伞", None, None, now_iso),
                    (5, "phone", "phone:dm:char_a", None, "character", "char_a", '["char_a"]', "已撤回的消息", now_iso, None, now_iso),
                    (6, "phone", "phone:dm:char_b", None, "character", "char_b", '["char_b"]', "苏黎私聊秘密消息", None, None, now_iso),
                    (7, "backstage", "backstage:cafe_window", "cafe_window", "character", "char_a", '["char_a","char_b"]', "小黎尝尝新烤的司康", None, "bs_ep_1", now_iso),
                    (8, "backstage", "backstage:cafe_window", "cafe_window", "character", "char_b", '["char_a","char_b"]', "嗯！配红茶超赞", None, "bs_ep_1", now_iso),
                    (9, "backstage", "backstage:park_lake", "park_lake", "character", "char_b", '["char_b","char_c"]', "只有苏黎和沈澄知道的事", None, "bs_ep_2", now_iso),
                ]
                msg_ids: dict[int, int] = {}
                for row_vals in msgs:
                    cur = await conn.execute(
                        """
                        INSERT INTO timeline_messages (
                          seq, channel, room_key, room_id, sender_type, sender_id,
                          visible_char_ids_json, content, recalled_at, trace_id, created_at
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        row_vals,
                    )
                    msg_ids[row_vals[0]] = int(cur.lastrowid)

                await conn.execute(
                    "INSERT INTO message_bookmarks (message_id, note, created_at) VALUES (?, ?, ?)",
                    (msg_ids[2], "最温柔的一句", now_iso),
                )
                await conn.execute(
                    "INSERT INTO message_bookmarks (message_id, note, created_at) VALUES (?, ?, ?)",
                    (msg_ids[6], "苏黎的金句不应算入林汐", now_iso),
                )

                # Core cards for char_a and char_b
                await conn.execute(
                    """
                    INSERT INTO character_core_cards (character_id, label, kind, content, priority, enabled, updated_by, updated_at)
                    VALUES
                      ('char_a', '专属称呼', 'address', '喜欢轻声喊你阿潮', 90, 1, 'user', ?),
                      ('char_b', '苏黎私密卡片', 'profile', 'SECRET_CHAR_B_CORE_CARD', 95, 1, 'user', ?)
                    """,
                    (now_iso, now_iso),
                )

                # Memories for char_a (diary + imprint + pinned) and char_b (imprint + pinned -> MUST NOT LEAK!)
                cur_a_imp = await conn.execute(
                    """
                    INSERT INTO memories (
                      character_id, tier, atom_type, imprint_level, content, tokenized_content,
                      importance, status, created_at, updated_at
                    )
                    VALUES ('char_a', 'episodic', 'relational', 'imprint', '在雨夜和苏黎一起等晴天', '雨夜 苏黎 晴天',
                            0.92, 'active', ?, ?)
                    """,
                    (now_iso, now_iso),
                )
                mem_a_imp_id = int(cur_a_imp.lastrowid)
                await conn.execute(
                    """
                    INSERT INTO memories (
                      character_id, tier, atom_type, imprint_level, content, tokenized_content,
                      importance, status, created_at, updated_at
                    )
                    VALUES
                      ('char_a', 'pinned', 'preference', 'normal', '你喝咖啡总要加半勺肉桂', '咖啡 肉桂', 0.85, 'active', ?, ?),
                      ('char_a', 'diary', 'episodic', 'normal', '今天的风很柔软。', '今天 风', 0.6, 'active', ?, ?),
                      ('char_b', 'pinned', 'relational', 'imprint', 'SECRET_CHAR_B_MEMORY_LEAK', 'secret char b', 0.99, 'active', ?, ?)
                    """,
                    (now_iso, now_iso, now_iso, now_iso, now_iso, now_iso),
                )
                cur_b_mem = await conn.execute("SELECT id FROM memories WHERE character_id = 'char_b' LIMIT 1")
                mem_b_id = int((await cur_b_mem.fetchone())["id"])

                # Graph edges: char_a -> 苏黎; char_b -> 沈澄 (MUST NOT LEAK into char_a!)
                await conn.execute(
                    """
                    INSERT INTO memory_graph_edges (character_id, source_entity, relation, target_entity, memory_id, weight, created_at)
                    VALUES
                      ('char_a', '林汐', '一起喝茶', '苏黎', ?, 1.0, ?),
                      ('char_b', '苏黎', '私密约定', '沈澄', ?, 1.0, ?)
                    """,
                    (mem_a_imp_id, now_iso, mem_b_id, now_iso),
                )

        _run_on_client_loop(client, _seed_bond_data)

        resp = client.get("/api/characters/char_a/bond-book", headers=headers)
        assert resp.status_code == 200
        book = resp.json()
        raw_dump = json.dumps(book, ensure_ascii=False)

        # Strict cross-character isolation assertions
        assert "SECRET_CHAR_B_CORE_CARD" not in raw_dump
        assert "SECRET_CHAR_B_MEMORY_LEAK" not in raw_dump
        assert "苏黎私聊秘密消息" not in raw_dump
        assert "只有苏黎和沈澄知道的事" not in raw_dump

        # Milestones
        ms = book["milestones"]
        assert ms["days_together"] >= 4
        assert ms["rooms_chatted_count"] == 2  # home_living + cafe_window
        assert ms["total_messages"] == 4  # seq 1, 2, 3, 4 (recalled seq 5 & char_b seq 6 excluded)
        assert ms["bookmarked_count"] == 1  # only char_a bookmark
        assert ms["diary_count"] == 1
        assert ms["next_important_date"] is not None
        assert ms["next_important_date"]["title"] == "海边野餐纪念日"
        assert ms["next_important_date"]["days_until"] == 5

        # Core cards & imprints
        assert [c["label"] for c in book["core_cards"]] == ["专属称呼"]
        imprint_texts = [m["content"] for m in book["imprints"]]
        assert "你喝咖啡总要加半勺肉桂" in imprint_texts
        assert "在雨夜和苏黎一起等晴天" in imprint_texts

        # Social circle: only char_b (1 backstage episode + 1 graph edge = 2), NOT char_c!
        assert len(book["social_circle"]) == 1
        peer_b = book["social_circle"][0]
        assert peer_b["character_id"] == "char_b"
        assert peer_b["name"] == "苏黎"
        assert peer_b["backstage_count"] == 1
        assert peer_b["memory_edge_count"] == 1
        assert peer_b["interaction_count"] == 2
        assert peer_b["recent_summary"]

        # Mood warmth: strictly qualitative, zero digits/numbers, expired condition excluded
        mw = book["mood_warmth"]
        assert mw["mood_whisper"] == "被你照顾后暖暖的"
        assert not re.search(r"\d", mw["mood_whisper"])
        assert not re.search(r"\d", mw["tone_summary"])
        assert "mood_joy" not in mw and "energy" not in mw
        assert [c["label"] for c in mw["active_conditions"]] == [CARE_WARMTH_LABEL]


# ---------------------------------------------------------------------------
# 6. F2 SillyTavern PNG v2/v3 & JSON Import + Tide Town .zip Roundtrip & Security
# ---------------------------------------------------------------------------


def test_f2_sillytavern_png_v2_v3_and_json_import(tmp_path: Path) -> None:
    app = create_app(Settings(data_dir=tmp_path / "st_data", admin_password=STRONG_PASSWORD))

    with TestClient(app) as client:
        assert client.post("/api/characters/import-card").status_code == 401
        _tok, headers = _login(client, STRONG_PASSWORD)

        # A. SillyTavern v2 PNG (`chara` chunk)
        st_v2_card = {
            "spec": "chara_card_v2",
            "spec_version": "2.0",
            "data": {
                "name": "白露",
                "description": "住在海边灯塔旁的实习天文观测员。",
                "personality": "安静细心，喜欢记录潮汐时间。",
                "scenario": "傍晚的观测露台吹着海风。",
                "first_mes": "你来得正好，今晚的天空特别通透。",
                "creator_notes": "温柔陪伴型角色卡",
                "tags": ["cozy", "stargazing", "cozy"],
            },
        }
        v2_png = _make_pillow_png((80, 140, 200), text_chunks={"chara": _b64_json(st_v2_card)})
        r_v2 = client.post(
            "/api/characters/import-card",
            files={"file": ("bailu_v2.png", v2_png, "image/png")},
            headers=headers,
        )
        assert r_v2.status_code == 201, r_v2.text
        v2_body = r_v2.json()
        assert v2_body["source_format"] == "st_v2"
        char_v2 = v2_body["character"]
        assert char_v2["name"] == "白露"
        assert "实习天文观测员" in char_v2["persona_text"]
        assert "安静细心" in char_v2["persona_text"]
        assert "观测露台" in char_v2["persona_text"]
        assert char_v2["short_bio"] == "温柔陪伴型角色卡"
        assert v2_body["tags"] == ["cozy", "stargazing"]
        assert char_v2["ref_image_asset_id"]
        assert char_v2["avatar_url"] and char_v2["avatar_url"].startswith("/api/characters/assets/")

        # Avatar/ref PNG is actually served intact via API
        asset_resp = client.get(char_v2["avatar_url"], headers=headers)
        assert asset_resp.status_code == 200
        assert asset_resp.content == v2_png

        # B. SillyTavern v3 PNG (`ccv3` takes priority over `chara` + nickname -> aliases + name dedup!)
        st_v3_card = {
            "spec": "chara_card_v3",
            "spec_version": "3.0",
            "data": {
                "name": "白露",  # Same name as v2 -> auto-deduplicated to "白露 (2)"
                "nickname": "露露",
                "description": "V3 升级版灯塔观星师。",
                "personality": "清澈温柔",
                "first_mes": "欢迎回到海角灯塔。",
                "tags": ["v3", "lighthouse"],
            },
        }
        stale_v2_card = {
            "spec": "chara_card_v2",
            "data": {"name": "旧版占位名", "description": "不应被选中的旧内容"},
        }
        v3_png = _make_pillow_png(
            (220, 180, 120),
            text_chunks={"chara": _b64_json(stale_v2_card), "ccv3": _b64_json(st_v3_card)},
        )
        r_v3 = client.post(
            "/api/characters/import-card",
            files={"file": ("bailu_v3.png", v3_png, "image/png")},
            headers=headers,
        )
        assert r_v3.status_code == 201, r_v3.text
        v3_body = r_v3.json()
        assert v3_body["source_format"] == "st_v3"
        assert v3_body["character"]["name"] == "白露 (2)"
        assert v3_body["character"]["aliases"] == ["露露"]
        assert "V3 升级版灯塔观星师" in v3_body["character"]["persona_text"]
        assert "不应被选中" not in v3_body["character"]["persona_text"]
        assert v3_body["character"]["short_bio"] == "欢迎回到海角灯塔。"

        # C. Plain PNG without ccv3/chara chunk -> rejected with 400
        plain_png = _make_pillow_png((10, 20, 30))
        r_plain = client.post(
            "/api/characters/import-card",
            files={"file": ("plain.png", plain_png, "image/png")},
            headers=headers,
        )
        assert r_plain.status_code == 400
        assert r_plain.json()["error"]["code"] == "ERR_INVALID_ST_CARD"

        # D. Pure JSON SillyTavern v1 card import
        v1_json = json.dumps(
            {
                "name": "青禾",
                "description": "小镇书店管理员。",
                "personality": "慢热但真诚",
                "first_mes": "这本书我刚好也翻到第三章。",
            },
            ensure_ascii=False,
        ).encode("utf-8")
        r_json = client.post(
            "/api/characters/import-card",
            files={"file": ("qinghe.json", v1_json, "application/json")},
            headers=headers,
        )
        assert r_json.status_code == 201
        assert r_json.json()["source_format"] == "st_v1"
        assert r_json.json()["character"]["name"] == "青禾"


def test_f2_tide_town_zip_export_import_roundtrip_and_zip_slip_defenses(tmp_path: Path) -> None:
    app = create_app(Settings(data_dir=tmp_path / "pack_data", admin_password=STRONG_PASSWORD))

    with TestClient(app) as client:
        _tok, headers = _login(client, STRONG_PASSWORD)

        # Create character with verbatim whitespace persona, ref/avatar image, wardrobe image, core card & private memory
        verbatim_persona = "  星野汐：喜欢热可可与雨后窗台。\n保留尾随空格  "
        c_resp = client.post(
            "/api/characters",
            json={
                "id": "char_pack_src",
                "name": "星野汐",
                "aliases": ["小汐"],
                "short_bio": "爱喝热可可的室友",
                "appearance_tags": "silver hair, amber eyes",
                "persona_text": verbatim_persona,
                "tts_config": {"speed": 1.05, "volume": -1.5},
            },
            headers=headers,
        )
        assert c_resp.status_code == 201

        ref_png = _make_pillow_png((200, 150, 190), size=(12, 12))
        up_ref = client.post(
            "/api/characters/char_pack_src/reference-image",
            files={"file": ("ref.png", ref_png, "image/png")},
            data={"set_as_avatar": "true"},
            headers=headers,
        )
        assert up_ref.status_code == 200

        # Add wardrobe item with image + core card + private memory
        wardrobe_png = _make_pillow_png((90, 160, 130), size=(10, 10))
        w_img_resp = client.post(
            "/api/wardrobe/assets",
            files={"file": ("cardigan.png", wardrobe_png, "image/png")},
            headers=headers,
        )
        assert w_img_resp.status_code == 200
        w_asset = w_img_resp.json()

        w_resp = client.post(
            "/api/wardrobe/items",
            json={
                "character_id": "char_pack_src",
                "name": "米白羊绒开衫",
                "category": "outdoor",
                "description": "柔软的米白色针织开衫配浅灰格纹裙",
                "visual_tags": "cream cardigan, pleated skirt",
                "seasons": ["autumn", "winter"],
                "weather_tags": ["多云"],
                "image_asset_id": w_asset["asset_id"],
                "image_etag": w_asset["etag"],
                "is_favorite": True,
            },
            headers=headers,
        )
        assert w_resp.status_code == 201

        async def _seed_private_and_core() -> None:
            now_iso = utc_now_iso()
            async with app.state.container.db.write_transaction() as conn:
                await conn.execute(
                    """
                    INSERT INTO character_core_cards (character_id, label, kind, content, priority, enabled, updated_by, updated_at)
                    VALUES ('char_pack_src', '私密约定', 'promise', 'PRIVATE_CORE_CARD_SECRET', 85, 1, 'user', ?)
                    """,
                    (now_iso,),
                )
                await conn.execute(
                    """
                    INSERT INTO memories (
                      character_id, tier, content, tokenized_content, status, created_at, updated_at
                    )
                    VALUES ('char_pack_src', 'pinned', 'NEVER_EXPORT_PRIVATE_MEMORY', 'private memory', 'active', ?, ?)
                    """,
                    (now_iso, now_iso),
                )

        _run_on_client_loop(client, _seed_private_and_core)

        # 1) Export pack with default include_core_card=False -> NO core_card.json, NO private memories
        exp_default = client.get("/api/characters/char_pack_src/export-pack", headers=headers)
        assert exp_default.status_code == 200
        assert exp_default.headers["content-type"] == "application/zip"
        assert "attachment;" in exp_default.headers["content-disposition"]
        assert "filename*=UTF-8''" in exp_default.headers["content-disposition"]

        with zipfile.ZipFile(io.BytesIO(exp_default.content), "r") as zf:
            names = set(zf.namelist())
            assert "manifest.json" in names
            assert "character.json" in names
            assert "avatar.png" in names
            assert "reference_images/ref_main.png" in names
            assert "wardrobe/item_0.png" in names
            assert "core_card.json" not in names
            char_json_text = zf.read("character.json").decode("utf-8")
            assert "PRIVATE_CORE_CARD_SECRET" not in char_json_text
            assert "NEVER_EXPORT_PRIVATE_MEMORY" not in char_json_text
            assert zf.read("avatar.png") == ref_png
            assert zf.read("wardrobe/item_0.png") == wardrobe_png

        # 2) Export pack with include_core_card=True -> includes core_card.json, still excludes private memories
        exp_with_cc = client.get(
            "/api/characters/char_pack_src/export-pack?include_core_card=true",
            headers=headers,
        )
        assert exp_with_cc.status_code == 200
        with zipfile.ZipFile(io.BytesIO(exp_with_cc.content), "r") as zf:
            assert "core_card.json" in zf.namelist()
            cc_parsed = json.loads(zf.read("core_card.json").decode("utf-8"))
            assert cc_parsed["cards"][0]["content"] == "PRIVATE_CORE_CARD_SECRET"
            assert b"NEVER_EXPORT_PRIVATE_MEMORY" not in exp_with_cc.content

        # 3) Round-trip import the exported ZIP back via POST /api/characters/import-card
        imp = client.post(
            "/api/characters/import-card",
            files={"file": ("xingye-pack.zip", exp_with_cc.content, "application/zip")},
            headers=headers,
        )
        assert imp.status_code == 201, imp.text
        imp_data = imp.json()
        assert imp_data["source_format"] == "tide_town_zip"
        new_char = imp_data["character"]
        assert new_char["id"] != "char_pack_src"
        assert new_char["name"] == "星野汐 (2)"  # Auto-deduplicated!
        assert new_char["persona_text"] == verbatim_persona  # Verbatim preserved!
        assert new_char["appearance_tags"] == "silver hair, amber eyes"
        assert new_char["ref_image_asset_id"]
        assert new_char["avatar_url"]
        assert imp_data["imported_wardrobe_count"] == 1
        assert imp_data["imported_core_cards_count"] == 1

        # Verify restored avatar/ref and wardrobe images are downloadable and match original bytes
        av_dl = client.get(new_char["avatar_url"], headers=headers)
        assert av_dl.status_code == 200 and av_dl.content == ref_png

        w_item = imp_data["wardrobe_items"][0]
        assert w_item["name"] == "米白羊绒开衫"
        assert w_item["image_url"]
        w_dl = client.get(w_item["image_url"], headers=headers)
        assert w_dl.status_code == 200 and w_dl.content == wardrobe_png

        # Verify core card was restored onto the newly imported character
        new_bond = client.get(f"/api/characters/{new_char['id']}/bond-book", headers=headers).json()
        assert [c["label"] for c in new_bond["core_cards"]] == ["私密约定"]

        # 4) Security defenses: Zip Slip (`../evil.txt`), Windows backslash `..\\evil.txt`, absolute path, symlink, file count, fake image
        def _make_zip(entries: list[tuple[str | zipfile.ZipInfo, bytes]]) -> bytes:
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for name_or_info, payload in entries:
                    zf.writestr(name_or_info, payload)
            return buf.getvalue()

        valid_char_bytes = json.dumps({"name": "安全测试", "persona_text": "正常"}).encode("utf-8")

        for malicious_path in ("../evil.txt", "sub/../../evil.txt", "..\\evil.txt", "/etc/passwd", "C:/evil.txt"):
            bad_zip = _make_zip([("character.json", valid_char_bytes), (malicious_path, b"pwned")])
            r_bad = client.post(
                "/api/characters/import-card",
                files={"file": ("evil.zip", bad_zip, "application/zip")},
                headers=headers,
            )
            assert r_bad.status_code == 400, f"Zip Slip path {malicious_path!r} must be rejected"
            assert r_bad.json()["error"]["code"] == "ERR_CHAR_PACK_UNSAFE_ZIP"

        # Symlink inside ZIP -> rejected
        sym_info = zipfile.ZipInfo("avatar.png")
        sym_info.external_attr = (0o120777 << 16)
        symlink_zip = _make_zip([("character.json", valid_char_bytes), (sym_info, b"/etc/passwd")])
        r_sym = client.post(
            "/api/characters/import-card",
            files={"file": ("symlink.zip", symlink_zip, "application/zip")},
            headers=headers,
        )
        assert r_sym.status_code == 400
        assert r_sym.json()["error"]["code"] == "ERR_CHAR_PACK_UNSAFE_ZIP"

        # File count exceeding CHAR_ZIP_MAX_FILES (80) -> rejected
        tiny_png = _make_pillow_png((1, 2, 3), size=(2, 2))
        too_many = [("character.json", valid_char_bytes)] + [
            (f"reference_images/img_{i}.png", tiny_png) for i in range(CHAR_ZIP_MAX_FILES)
        ]
        r_many = client.post(
            "/api/characters/import-card",
            files={"file": ("many.zip", _make_zip(too_many), "application/zip")},
            headers=headers,
        )
        assert r_many.status_code == 400
        assert r_many.json()["error"]["code"] == "ERR_CHAR_PACK_ZIP_LIMIT"

        # Corrupt / non-image file pretending to be avatar.png -> rejected by Pillow verify
        bad_img_zip = _make_zip([("character.json", valid_char_bytes), ("avatar.png", b"NOT_A_REAL_PNG_FILE")])
        r_bad_img = client.post(
            "/api/characters/import-card",
            files={"file": ("bad_img.zip", bad_img_zip, "application/zip")},
            headers=headers,
        )
        assert r_bad_img.status_code == 400
        assert r_bad_img.json()["error"]["code"] == "ERR_INVALID_IMAGE"


# ---------------------------------------------------------------------------
# 7. Codex Cross-Review Hardening Regressions (P1-01, P1-04, P1-05, Deploy P2)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_write_transaction_cancellation_and_commit_failure_rollback(tmp_path: Path) -> None:
    """P1-01: Cancelled or commit-failing write_transaction must always ROLLBACK before releasing the lock."""
    db = Database(tmp_path / "tx_cancel.db")
    await db.connect()
    try:
        await run_migrations(db)

        # A. Task cancelled mid-transaction must rollback and leave connection clean
        entered = asyncio.Event()
        never_set = asyncio.Event()

        async def _tx_that_gets_cancelled() -> None:
            async with db.write_transaction() as conn:
                await conn.execute(
                    """
                    INSERT INTO system_config (key, value_json, updated_at)
                    VALUES ('cancelled_tx_key', '{"dirty": true}', ?)
                    """,
                    (utc_now_iso(),),
                )
                entered.set()
                await never_set.wait()

        task = asyncio.create_task(_tx_that_gets_cancelled())
        await entered.wait()
        assert db.conn.in_transaction is True

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert db.conn.in_transaction is False
        assert await db.get_config("cancelled_tx_key") is None

        # Next write_transaction must succeed cleanly (no 'cannot start a transaction within a transaction')
        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO system_config (key, value_json, updated_at)
                VALUES ('after_cancel_key', '{"ok": true}', ?)
                """,
                (utc_now_iso(),),
            )
        assert db.conn.in_transaction is False
        assert await db.get_config("after_cancel_key") == {"ok": True}

        # B. Failure inside COMMIT (deferred FK violation) must also rollback cleanly
        with pytest.raises(sqlite3.IntegrityError):
            async with db.write_transaction() as conn:
                await conn.execute("PRAGMA defer_foreign_keys = ON;")
                await conn.execute(
                    """
                    INSERT INTO rooms (id, place_id, name, created_at)
                    VALUES ('ghost_room_fk', 'nonexistent_place_fk', 'Ghost Room', ?)
                    """,
                    (utc_now_iso(),),
                )

        assert db.conn.in_transaction is False
        assert await db.fetchone("SELECT id FROM rooms WHERE id = 'ghost_room_fk'") is None

        # Subsequent transaction still succeeds cleanly
        await db.set_config("after_commit_fail_key", {"recovered": True})
        assert db.conn.in_transaction is False
        assert await db.get_config("after_commit_fail_key") == {"recovered": True}
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_password_change_optimistic_cas_and_stale_login_protection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1-05: Concurrent change_password uses optimistic CAS (409 ERR_PASSWORD_CONFLICT); stale login cannot issue session."""
    settings = Settings(data_dir=tmp_path / "pw_cas_data", admin_password=STRONG_PASSWORD)
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    try:
        await run_migrations(db)
        auth = AuthService(db=db, settings=settings)
        await auth.ensure_password_initialized()

        # A. Two concurrent change_password requests that both pass old-password verification
        #    against the exact same hash must serialize via CAS: 1 succeeds, 1 gets 409 ERR_PASSWORD_CONFLICT.
        real_hash_password = auth_service_mod.hash_password
        barrier = threading.Barrier(2, timeout=5.0)

        def _synchronized_hash_password(password: str) -> str:
            barrier.wait()
            return real_hash_password(password)

        monkeypatch.setattr(auth_service_mod, "hash_password", _synchronized_hash_password)
        new_pw_a = "TideTown!WinnerA2026"
        new_pw_b = "TideTown!WinnerB2026"

        results = await asyncio.gather(
            auth.change_password(STRONG_PASSWORD, new_pw_a),
            auth.change_password(STRONG_PASSWORD, new_pw_b),
            return_exceptions=True,
        )
        monkeypatch.setattr(auth_service_mod, "hash_password", real_hash_password)

        successes = [r for r in results if isinstance(r, dict)]
        errors = [r for r in results if isinstance(r, BaseException)]
        assert len(successes) == 1, f"Expected exactly 1 CAS winner, got results={results!r}"
        assert successes[0]["ok"] is True
        assert len(errors) == 1
        assert isinstance(errors[0], AppError)
        assert errors[0].status_code == 409
        assert errors[0].code == "ERR_PASSWORD_CONFLICT"

        winning_pw = new_pw_a if isinstance(results[0], dict) else new_pw_b
        losing_pw = new_pw_b if winning_pw == new_pw_a else new_pw_a

        # Winning password logs in; losing and original passwords are rejected
        raw_win, _sess_win = await auth.login("127.0.0.1", winning_pw, device_name="winner-check")
        assert await auth.verify_token(raw_win) is not None
        for bad_pw in (STRONG_PASSWORD, losing_pw):
            with pytest.raises(AppError) as bad_exc:
                await auth.login("127.0.0.2", bad_pw)
            assert bad_exc.value.status_code == 401
            assert bad_exc.value.code == "ERR_INVALID_CREDENTIALS"

        # B. Stale login whose password check ran before a concurrent password rotation must NOT issue a session
        real_verify_password = auth_service_mod.verify_password
        login_verified_ev = threading.Event()
        rotation_done_ev = threading.Event()

        def _pause_login_verify(password: str, stored_hash: str) -> bool:
            ok = real_verify_password(password, stored_hash)
            if ok and password == winning_pw and not login_verified_ev.is_set():
                login_verified_ev.set()
                assert rotation_done_ev.wait(timeout=5.0), "Timed out waiting for concurrent password rotation"
            return ok

        monkeypatch.setattr(auth_service_mod, "verify_password", _pause_login_verify)
        final_pw = "TideTown!FinalRotated2026"

        stale_login_task = asyncio.create_task(
            auth.login("127.0.0.3", winning_pw, device_name="stale-login-device")
        )
        await asyncio.to_thread(login_verified_ev.wait, 5.0)
        assert login_verified_ev.is_set()

        # Rotate password while stale_login_task is paused between verify_password and write_transaction
        await auth.change_password(winning_pw, final_pw, revoke_other_sessions=True)
        rotation_done_ev.set()

        with pytest.raises(AppError) as stale_exc:
            await stale_login_task
        assert stale_exc.value.status_code == 401
        assert stale_exc.value.code == "ERR_INVALID_CREDENTIALS"

        # Confirm zero sessions exist for the rejected stale login
        monkeypatch.setattr(auth_service_mod, "verify_password", real_verify_password)
        remaining_sessions = await db.fetchall("SELECT device_name FROM auth_sessions")
        assert [str(r["device_name"]) for r in remaining_sessions] == []

        # Final rotated password succeeds normally
        raw_final, _ = await auth.login("127.0.0.3", final_pw, device_name="fresh-device")
        assert await auth.verify_token(raw_final) is not None
    finally:
        await db.close()


def test_session_revocation_change_password_and_logout_close_websockets(tmp_path: Path) -> None:
    """P1-04: Kicking a device, rotating password (revoke_other_sessions=True), or logging out closes matching WS sessions."""
    settings = Settings(data_dir=tmp_path / "ws_session_data", admin_password=DEFAULT_DEV_PASSWORD)
    app = create_app(settings)

    with TestClient(app) as client:
        tok_a, hdr_a = _login(client, DEFAULT_DEV_PASSWORD, device_name="Session-A", device_type="web")
        tok_b, hdr_b = _login(client, DEFAULT_DEV_PASSWORD, device_name="Session-B", device_type="android_apk")
        tok_c, hdr_c = _login(client, DEFAULT_DEV_PASSWORD, device_name="Session-C", device_type="web")

        sess_a_id = client.get("/api/auth/me", headers=hdr_a).json()["session_id"]
        sess_b_id = client.get("/api/auth/me", headers=hdr_b).json()["session_id"]
        sess_c_id = client.get("/api/auth/me", headers=hdr_c).json()["session_id"]
        ws_hub: WSHub = app.state.container.ws_hub

        with (
            client.websocket_connect(f"/api/ws?client=web&token={tok_a}") as ws_a,
            client.websocket_connect(f"/api/ws?client=android_apk&token={tok_b}") as ws_b,
        ):
            # Both WS clients are registered with their opaque session_id
            assert ws_hub.active_count() == 2
            assert {c.session_id for c in ws_hub.list_clients()} == {sess_a_id, sess_b_id}

            ws_a.send_json({"type": "ping"})
            assert ws_a.receive_json()["type"] == "pong"
            ws_b.send_json({"type": "ping"})
            assert ws_b.receive_json()["type"] == "pong"

            # 1) Kick Device B via DELETE /api/auth/sessions/{sess_b_id} -> ws_b closed with 4401, ws_a stays open
            kick_resp = client.delete(f"/api/auth/sessions/{sess_b_id}", headers=hdr_a)
            assert kick_resp.status_code == 200
            assert kick_resp.json()["revoked"] is True

            with pytest.raises(WebSocketDisconnect) as disc_b:
                ws_b.receive_text()
            assert disc_b.value.code == 4401
            assert disc_b.value.reason == "session_revoked"

            assert ws_hub.active_count() == 1
            assert [c.session_id for c in ws_hub.list_clients()] == [sess_a_id]
            ws_a.send_json({"type": "ping"})
            assert ws_a.receive_json()["type"] == "pong"

            # 2) Connect Device C WS, then rotate password with revoke_other_sessions=True -> ws_c closed, ws_a kept
            with client.websocket_connect(f"/api/ws?client=web&token={tok_c}") as ws_c:
                assert ws_hub.active_count() == 2
                assert {c.session_id for c in ws_hub.list_clients()} == {sess_a_id, sess_c_id}

                cp_resp = client.post(
                    "/api/auth/change-password",
                    json={
                        "old_password": DEFAULT_DEV_PASSWORD,
                        "new_password": STRONG_PASSWORD,
                        "revoke_other_sessions": True,
                    },
                    headers=hdr_a,
                )
                assert cp_resp.status_code == 200
                assert cp_resp.json()["revoked_sessions_count"] == 1

                with pytest.raises(WebSocketDisconnect) as disc_c:
                    ws_c.receive_text()
                assert disc_c.value.code == 4401
                assert disc_c.value.reason == "session_revoked"

                assert ws_hub.active_count() == 1
                assert [c.session_id for c in ws_hub.list_clients()] == [sess_a_id]
                ws_a.send_json({"type": "ping"})
                assert ws_a.receive_json()["type"] == "pong"

            # 3) Logout Device A -> ws_a closed with 4401
            logout_resp = client.post("/api/auth/logout", headers=hdr_a)
            assert logout_resp.status_code == 200
            with pytest.raises(WebSocketDisconnect) as disc_a:
                ws_a.receive_text()
            assert disc_a.value.code == 4401
            assert ws_hub.active_count() == 0

    # 4) Backward compatibility: WSHub.register(ws, "web") without session_id & disconnect_sessions edge cases
    class _DummyWS:
        def __init__(self) -> None:
            self.closed_args: tuple[int, str] | None = None

        async def close(self, code: int = 1000, reason: str = "") -> None:
            self.closed_args = (code, reason)

    async def _verify_hub_unit() -> None:
        hub = WSHub()
        ws_legacy = _DummyWS()
        ws_keep = _DummyWS()
        c_legacy = hub.register(ws_legacy, "web")
        c_keep = hub.register(ws_keep, "web", session_id="sess_keep_me")
        assert c_legacy.session_id is None
        assert c_keep.session_id == "sess_keep_me"

        # Neither session_ids nor keep_session_id -> safe no-op
        assert await hub.disconnect_sessions() == 0
        assert hub.active_count() == 2

        # keep_session_id disconnects all other clients (including untagged legacy connections)
        closed = await hub.disconnect_sessions(keep_session_id="sess_keep_me")
        assert closed == 1
        assert ws_legacy.closed_args == (4401, "session_revoked")
        assert ws_keep.closed_args is None
        assert hub.active_count() == 1

    asyncio.run(_verify_hub_unit())


def test_deploy_backup_order_and_restore_missing_media_enforcement(tmp_path: Path) -> None:
    """Deploy P2: backup.sh snapshots SQLite before media tar; restore.sh fails closed on missing declared media unless --db-only."""
    repo_root = Path(__file__).resolve().parents[2]
    backup_sh = repo_root / "deploy" / "scripts" / "backup.sh"
    restore_sh = repo_root / "deploy" / "scripts" / "restore.sh"

    backup_raw = backup_sh.read_bytes()
    restore_raw = restore_sh.read_bytes()
    assert b"\r\n" not in backup_raw
    assert b"\r\n" not in restore_raw

    backup_text = backup_raw.decode("utf-8")
    sqlite_backup_pos = backup_text.find("src_conn.backup(dst_conn)")
    media_tar_pos = backup_text.find('tar -czf "$TMP_MEDIA_ARCHIVE"')
    assert sqlite_backup_pos != -1 and media_tar_pos != -1
    assert sqlite_backup_pos < media_tar_pos, "SQLite online backup MUST run before archiving media directories"

    restore_text = restore_raw.decode("utf-8")
    assert "--db-only" in restore_text

    # Execute the ACTUAL embedded staging Python block from restore.sh against a synthetic archive
    py_blocks = re.findall(r"<<'PYEOF'\n(.*?)\nPYEOF", restore_text, flags=re.DOTALL)
    staging_blocks = [b for b in py_blocks if "backup_manifest.json" in b and "declared_media_name" in b]
    assert len(staging_blocks) == 1
    staging_py = staging_blocks[0]

    # Build a valid synthetic rp-town-backup-*.tar.gz whose manifest declares a missing media-*.tar.gz
    build_dir = tmp_path / "build_archive"
    build_dir.mkdir()
    sample_db = build_dir / "rp_town.db"
    conn = sqlite3.connect(str(sample_db))
    try:
        conn.execute("CREATE TABLE demo (id INTEGER PRIMARY KEY)")
        conn.execute("INSERT INTO demo VALUES (1)")
        conn.commit()
    finally:
        conn.close()

    sample_secret = build_dir / "app.secret"
    sample_secret.write_bytes(b"S" * 32)

    missing_media_name = "media-20261217T000000_000000000Z.tar.gz"
    manifest = {
        "format_version": 2,
        "created_at_utc": "2026-12-17T00:00:00Z",
        "integrity_check": "ok",
        "files": {
            "rp_town.db": {
                "bytes": sample_db.stat().st_size,
                "sha256": hashlib.sha256(sample_db.read_bytes()).hexdigest(),
            },
            "app.secret": {
                "bytes": sample_secret.stat().st_size,
                "sha256": hashlib.sha256(sample_secret.read_bytes()).hexdigest(),
            },
        },
        "media_archive": {
            "filename": missing_media_name,
            "bytes": 512,
            "sha256": "a" * 64,
            "dirs": ["uploads", "user-assets"],
        },
    }
    sample_manifest = build_dir / "backup_manifest.json"
    sample_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    archive_path = tmp_path / "rp-town-backup-20261217T000000_000000000Z.tar.gz"
    with tarfile.open(archive_path, "w:gz") as tf:
        tf.add(sample_db, arcname="rp_town.db")
        tf.add(sample_secret, arcname="app.secret")
        tf.add(sample_manifest, arcname="backup_manifest.json")

    # 1) Default (db_only=0): missing declared companion media archive MUST abort with clear hint
    stage_fail = tmp_path / "stage_fail"
    stage_fail.mkdir()
    res_fail = subprocess.run(
        [sys.executable, "-c", staging_py, str(archive_path), str(stage_fail), "", "0"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_fail.returncode != 0
    assert missing_media_name in res_fail.stderr
    assert "--db-only" in res_fail.stderr

    # 2) Explicit --db-only (db_only=1): succeeds and stages rp_town.db + app.secret cleanly
    stage_ok = tmp_path / "stage_ok"
    stage_ok.mkdir()
    res_ok = subprocess.run(
        [sys.executable, "-c", staging_py, str(archive_path), str(stage_ok), "", "1"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_ok.returncode == 0, res_ok.stderr
    assert (stage_ok / "rp_town.db").is_file()
    assert (stage_ok / "app.secret").read_bytes() == b"S" * 32
    meta = json.loads((stage_ok / "restore_meta.json").read_text(encoding="utf-8"))
    assert meta["media_archive"] == ""
    assert meta["media_dirs"] == []
