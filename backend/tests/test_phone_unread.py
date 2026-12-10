"""Tests for persistent phone read cursors and unread counts.

Covers:
- Cold-start unread baseline (user's last non-recalled message seq, or 0 if user never spoke)
- Exclusions: recalled messages, user messages, system_event messages, disabled characters
- GET /api/chat/phone-summaries backward compatibility + unread_count / last_read_seq / total_unread
- POST /api/chat/phone-read persistence (including across app restart), partial up_to_seq, monotonic cursor guard
- New character messages re-increment unread after read
- Validation (400 for invalid room_key) & authentication (401 without session)
- Corrupted system_config.phone_read_cursors JSON warning + safe fallback + self-healing
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.db.database import utc_now_iso
from app.main import create_app

TEST_PASSWORD = "PhoneUnreadTestPass!2026"


@pytest.fixture(autouse=True)
def _disable_bg_scheduler(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RP_TOWN_DISABLE_SCHEDULER", "1")


def _make_app(tmp_path: Path):
    settings = Settings(
        data_dir=tmp_path / "data",
        admin_password=TEST_PASSWORD,
    )
    return create_app(settings), settings


def _login(client: TestClient) -> dict[str, str]:
    resp = client.post(
        "/api/auth/login",
        json={"password": TEST_PASSWORD, "device_name": "pytest-phone-unread", "issue_token": True},
    )
    assert resp.status_code == 200
    token = resp.json()["token"]
    assert isinstance(token, str) and token
    return {"Authorization": f"Bearer {token}"}


def _run_on_client_loop(client: TestClient, coro_factory):
    portal = getattr(client, "portal", None)
    assert portal is not None
    return portal.call(coro_factory)


def _create_character(
    client: TestClient,
    headers: dict[str, str],
    char_id: str,
    name: str,
    *,
    enabled: bool = True,
    room_id: str = "home_living",
) -> None:
    resp = client.post(
        "/api/characters",
        json={
            "id": char_id,
            "name": name,
            "persona_text": f"{name}的人设",
            "room_id": room_id,
            "enabled": enabled,
        },
        headers=headers,
    )
    assert resp.status_code == 201, resp.text


def _insert_messages(
    client: TestClient,
    app: Any,
    rows: list[tuple[int, str, str, str, str, list[str], str, str | None]],
) -> list[int]:
    """Insert timeline_messages rows: (seq, channel, room_key, sender_type, sender_id, visible_ids, content, recalled_at)."""
    container = app.state.container

    async def _do_insert() -> list[int]:
        ts = utc_now_iso()
        ids: list[int] = []
        async with container.db.write_transaction() as conn:
            for seq, channel, room_key, sender_type, sender_id, vis, content, recalled_at in rows:
                cur = await conn.execute(
                    """
                    INSERT INTO timeline_messages (
                        seq, channel, room_key, room_id, sender_type, sender_id,
                        visible_char_ids_json, content, is_proactive, recalled_at, created_at
                    )
                    VALUES (?, ?, ?, NULL, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        seq,
                        channel,
                        room_key,
                        sender_type,
                        sender_id,
                        json.dumps(vis),
                        content,
                        1 if sender_type == "character" else 0,
                        recalled_at,
                        ts,
                    ),
                )
                ids.append(int(cur.lastrowid or 0))
        return ids

    return _run_on_client_loop(client, _do_insert)


def test_phone_unread_auth_and_validation(tmp_path: Path) -> None:
    app, _ = _make_app(tmp_path)
    with TestClient(app) as client:
        # Unauthenticated -> 401
        assert client.get("/api/chat/phone-summaries").status_code == 401
        assert client.post("/api/chat/phone-read", json={"room_key": "phone:group"}).status_code == 401

        headers = _login(client)

        # Invalid room_key values -> 400
        invalid_keys = [
            "",
            "   ",
            "room:home_living",
            "backstage:cafe_window",
            "phone:dm",
            "phone:dm:",
            "phone:dm:   ",
            "phone:dm: char_a",
            "phone:other:char_a",
            "group",
        ]
        for bad_key in invalid_keys:
            resp = client.post("/api/chat/phone-read", json={"room_key": bad_key}, headers=headers)
            assert resp.status_code == 400, f"Expected 400 for room_key={bad_key!r}, got {resp.status_code}"


def test_phone_unread_cold_start_formula_and_exclusions(tmp_path: Path) -> None:
    app, _ = _make_app(tmp_path)
    with TestClient(app) as client:
        headers = _login(client)
        _create_character(client, headers, "char_a", "林汐")
        _create_character(client, headers, "char_b", "白桃")
        _create_character(client, headers, "char_empty", "空频道")
        _create_character(client, headers, "char_off", "停用角色", enabled=False)

        ts = utc_now_iso()
        _insert_messages(
            client,
            app,
            [
                # char_a: old character msg before user's last msg (seq=1), user msg (seq=2),
                # recalled user msg (seq=3 -> must NOT move baseline to 3!),
                # proactive character msg (seq=4 -> unread=1),
                # recalled character msg (seq=5 -> excluded),
                # system_event msg (seq=6 -> excluded).
                (1, "phone", "phone:dm:char_a", "character", "char_a", ["char_a"], "早安呀", None),
                (2, "phone", "phone:dm:char_a", "user", "user", ["char_a"], "早安！", None),
                (3, "phone", "phone:dm:char_a", "user", "user", ["char_a"], "撤回的用户消息", ts),
                (4, "phone", "phone:dm:char_a", "character", "char_a", ["char_a"], "中午一起吃什么？", None),
                (5, "phone", "phone:dm:char_a", "character", "char_a", ["char_a"], "撤回的角色消息", ts),
                (6, "phone", "phone:dm:char_a", "system_event", "system", ["char_a"], "系统提示", None),
                # char_b: user NEVER spoke -> baseline=0; character sent 2 proactive msgs -> unread=2
                (7, "phone", "phone:dm:char_b", "character", "char_b", ["char_b"], "在吗？", None),
                (8, "phone", "phone:dm:char_b", "character", "char_b", ["char_b"], "刚烤好小饼干", None),
                # phone:group: user spoke at seq=9, then 2 character msgs at seq=10 & seq=11 -> unread=2
                (9, "phone", "phone:group", "user", "user", ["char_a", "char_b"], "大家晚上好", None),
                (10, "phone", "phone:group", "character", "char_a", ["char_a", "char_b"], "晚上好呀", None),
                (11, "phone", "phone:group", "character", "char_b", ["char_a", "char_b"], "来客厅看电影吗", None),
                # disabled character & in_person room: must NOT enter phone summaries or total_unread
                (12, "phone", "phone:dm:char_off", "character", "char_off", ["char_off"], "停用角色消息", None),
                (13, "in_person", "room:home_living", "character", "char_a", ["char_a"], "客厅当面消息", None),
            ],
        )

        resp = client.get("/api/chat/phone-summaries", headers=headers)
        assert resp.status_code == 200
        data = resp.json()

        # Total unread = char_a(1) + char_b(2) + char_empty(0) + group(2) = 5
        assert data["total_unread"] == 5
        assert [s["room_key"] for s in data["summaries"]] == [
            "phone:dm:char_a",
            "phone:dm:char_b",
            "phone:dm:char_empty",
            "phone:group",
        ]

        by_rk = data["by_room_key"]
        # char_a: baseline = user's last non-recalled seq (2); only seq=4 counts
        assert by_rk["phone:dm:char_a"]["last_read_seq"] == 2
        assert by_rk["phone:dm:char_a"]["unread_count"] == 1
        assert by_rk["phone:dm:char_a"]["has_message"] is True
        assert by_rk["phone:dm:char_a"]["seq"] == 6

        # char_b: never spoken -> baseline 0; 2 unread
        assert by_rk["phone:dm:char_b"]["last_read_seq"] == 0
        assert by_rk["phone:dm:char_b"]["unread_count"] == 2
        assert by_rk["phone:dm:char_b"]["excerpt"] == "刚烤好小饼干"

        # char_empty: empty channel -> 0 unread, 0 last_read_seq
        assert by_rk["phone:dm:char_empty"]["has_message"] is False
        assert by_rk["phone:dm:char_empty"]["last_read_seq"] == 0
        assert by_rk["phone:dm:char_empty"]["unread_count"] == 0

        # phone:group: baseline = 9; 2 unread
        assert by_rk["phone:group"]["last_read_seq"] == 9
        assert by_rk["phone:group"]["unread_count"] == 2


def test_phone_read_persistence_monotonic_and_reincrement(tmp_path: Path) -> None:
    app, _ = _make_app(tmp_path)
    with TestClient(app) as client:
        headers = _login(client)
        _create_character(client, headers, "char_a", "林汐")
        _create_character(client, headers, "char_b", "白桃")

        _insert_messages(
            client,
            app,
            [
                (1, "phone", "phone:dm:char_a", "user", "user", ["char_a"], "你好", None),
                (2, "phone", "phone:dm:char_a", "character", "char_a", ["char_a"], "第一条主动消息", None),
                (3, "phone", "phone:dm:char_a", "character", "char_a", ["char_a"], "第二条主动消息", None),
                (4, "phone", "phone:dm:char_b", "character", "char_b", ["char_b"], "B的消息", None),
                (5, "phone", "phone:group", "character", "char_a", ["char_a", "char_b"], "群里第一条", None),
                (6, "phone", "phone:group", "character", "char_b", ["char_a", "char_b"], "群里第二条", None),
            ],
        )

        # Initial total_unread = 2 + 1 + 2 = 5
        init = client.get("/api/chat/phone-summaries", headers=headers).json()
        assert init["total_unread"] == 5

        # Partial read of char_a up_to_seq=2 -> remaining 1, total 4
        r_partial = client.post(
            "/api/chat/phone-read",
            json={"room_key": "phone:dm:char_a", "up_to_seq": 2},
            headers=headers,
        )
        assert r_partial.status_code == 200
        assert r_partial.json() == {
            "ok": True,
            "room_key": "phone:dm:char_a",
            "last_read_seq": 2,
            "unread_count": 1,
            "total_unread": 4,
        }

        # Monotonic guard: attempt to regress cursor to 0 or 1 -> stays at 2
        r_regress = client.post(
            "/api/chat/phone-read",
            json={"room_key": "phone:dm:char_a", "up_to_seq": 0},
            headers=headers,
        )
        assert r_regress.status_code == 200
        assert r_regress.json() == {
            "ok": True,
            "room_key": "phone:dm:char_a",
            "last_read_seq": 2,
            "unread_count": 1,
            "total_unread": 4,
        }

        # Read char_a completely (up_to_seq omitted -> advances to max_seq=3)
        r_full_a = client.post(
            "/api/chat/phone-read",
            json={"room_key": "phone:dm:char_a"},
            headers=headers,
        )
        assert r_full_a.status_code == 200
        assert r_full_a.json() == {
            "ok": True,
            "room_key": "phone:dm:char_a",
            "last_read_seq": 3,
            "unread_count": 0,
            "total_unread": 3,
        }

        # Mark phone:group read with negative up_to_seq -> falls back to max_seq=6
        r_grp = client.post(
            "/api/chat/phone-read",
            json={"room_key": "phone:group", "up_to_seq": -5},
            headers=headers,
        )
        assert r_grp.status_code == 200
        assert r_grp.json() == {
            "ok": True,
            "room_key": "phone:group",
            "last_read_seq": 6,
            "unread_count": 0,
            "total_unread": 1,
        }

        # Verify persisted in system_config and consistent on re-query
        stored_cursors = _run_on_client_loop(
            client,
            lambda: app.state.container.db.get_config("phone_read_cursors"),
        )
        assert stored_cursors == {"phone:dm:char_a": 3, "phone:group": 6}

        after_read = client.get("/api/chat/phone-summaries", headers=headers).json()
        assert after_read["total_unread"] == 1
        assert after_read["by_room_key"]["phone:dm:char_a"]["unread_count"] == 0
        assert after_read["by_room_key"]["phone:dm:char_a"]["last_read_seq"] == 3
        assert after_read["by_room_key"]["phone:dm:char_b"]["unread_count"] == 1
        assert after_read["by_room_key"]["phone:group"]["unread_count"] == 0
        assert after_read["by_room_key"]["phone:group"]["last_read_seq"] == 6

        # User sends message + character sends new message after read -> unread re-increments by 1
        _insert_messages(
            client,
            app,
            [
                (7, "phone", "phone:dm:char_a", "user", "user", ["char_a"], "我看到了", None),
                (8, "phone", "phone:dm:char_a", "character", "char_a", ["char_a"], "那待会见！", None),
                (9, "phone", "phone:group", "character", "char_b", ["char_a", "char_b"], "群里新消息", None),
            ],
        )

        after_new = client.get("/api/chat/phone-summaries", headers=headers).json()
        assert after_new["by_room_key"]["phone:dm:char_a"]["unread_count"] == 1
        assert after_new["by_room_key"]["phone:dm:char_a"]["last_read_seq"] == 3
        assert after_new["by_room_key"]["phone:dm:char_b"]["unread_count"] == 1
        assert after_new["by_room_key"]["phone:group"]["unread_count"] == 1
        assert after_new["total_unread"] == 3

    # Verify cursors survive a full app restart against the same SQLite database
    app2, _ = _make_app(tmp_path)
    with TestClient(app2) as client2:
        headers2 = _login(client2)
        restarted = client2.get("/api/chat/phone-summaries", headers=headers2).json()
        assert restarted["total_unread"] == 3
        assert restarted["by_room_key"]["phone:dm:char_a"]["last_read_seq"] == 3
        assert restarted["by_room_key"]["phone:dm:char_a"]["unread_count"] == 1
        assert restarted["by_room_key"]["phone:group"]["last_read_seq"] == 6
        assert restarted["by_room_key"]["phone:group"]["unread_count"] == 1


def test_phone_read_cold_start_cannot_regress_below_user_baseline(tmp_path: Path) -> None:
    app, _ = _make_app(tmp_path)
    with TestClient(app) as client:
        headers = _login(client)
        _create_character(client, headers, "char_a", "林汐")

        _insert_messages(
            client,
            app,
            [
                (1, "phone", "phone:dm:char_a", "character", "char_a", ["char_a"], "历史旧消息1", None),
                (2, "phone", "phone:dm:char_a", "character", "char_a", ["char_a"], "历史旧消息2", None),
                (5, "phone", "phone:dm:char_a", "user", "user", ["char_a"], "用户已回复过", None),
                (6, "phone", "phone:dm:char_a", "character", "char_a", ["char_a"], "最新主动消息", None),
            ],
        )

        # Calling phone-read with up_to_seq=1 on a cold-start room must NOT regress below baseline 5
        resp = client.post(
            "/api/chat/phone-read",
            json={"room_key": "phone:dm:char_a", "up_to_seq": 1},
            headers=headers,
        )
        assert resp.status_code == 200
        assert resp.json() == {
            "ok": True,
            "room_key": "phone:dm:char_a",
            "last_read_seq": 5,
            "unread_count": 1,
            "total_unread": 1,
        }


def test_phone_unread_corrupted_json_fallback_and_self_heal(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    app, _ = _make_app(tmp_path)
    with TestClient(app) as client:
        headers = _login(client)
        _create_character(client, headers, "char_a", "林汐")

        _insert_messages(
            client,
            app,
            [
                (1, "phone", "phone:dm:char_a", "character", "char_a", ["char_a"], "第一条", None),
                (2, "phone", "phone:dm:char_a", "character", "char_a", ["char_a"], "第二条", None),
            ],
        )

        # Inject broken JSON into system_config.phone_read_cursors
        async def _corrupt_config(raw_value: str) -> None:
            async with app.state.container.db.write_transaction() as conn:
                await conn.execute(
                    """
                    INSERT INTO system_config (key, value_json, updated_at)
                    VALUES ('phone_read_cursors', ?, ?)
                    ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at
                    """,
                    (raw_value, utc_now_iso()),
                )

        _run_on_client_loop(client, lambda: _corrupt_config("{broken json"))

        with caplog.at_level(logging.WARNING, logger="app.api.chat"):
            resp = client.get("/api/chat/phone-summaries", headers=headers)
        assert resp.status_code == 200
        data = resp.json()
        assert data["total_unread"] == 2
        assert data["by_room_key"]["phone:dm:char_a"]["unread_count"] == 2
        assert data["by_room_key"]["phone:dm:char_a"]["last_read_seq"] == 0
        assert any("phone_read_cursors" in rec.message for rec in caplog.records)

        # Non-dict JSON payload also warns and falls back safely
        caplog.clear()
        _run_on_client_loop(client, lambda: _corrupt_config('["not", "a", "dict"]'))
        with caplog.at_level(logging.WARNING, logger="app.api.chat"):
            resp2 = client.get("/api/chat/phone-summaries", headers=headers)
        assert resp2.status_code == 200
        assert resp2.json()["total_unread"] == 2
        assert any("phone_read_cursors" in rec.message for rec in caplog.records)

        # POST /api/chat/phone-read self-heals corrupted config to valid JSON
        heal = client.post("/api/chat/phone-read", json={"room_key": "phone:dm:char_a"}, headers=headers)
        assert heal.status_code == 200
        assert heal.json() == {
            "ok": True,
            "room_key": "phone:dm:char_a",
            "last_read_seq": 2,
            "unread_count": 0,
            "total_unread": 0,
        }
        healed_map = _run_on_client_loop(
            client,
            lambda: app.state.container.db.get_config("phone_read_cursors"),
        )
        assert healed_map == {"phone:dm:char_a": 2}
