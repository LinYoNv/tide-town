"""Comprehensive tests for Wave 1D product APIs (Packages B & D):
- Zero-number mood_whisper & TownMap/Place exposure
- Lunar/solar anniversaries, holiday_overrides, sleep_gate_enabled & GET /api/town/digest
- Global chat search, phone channel summaries, message bookmarks CRUD
- Polaroid memoir timeline & offline Markdown/HTML export (strict XSS escaping)
- Bidirectional schedule invite (lock + companion_with=['user'] + WS broadcast + opener)
- Per-character tts_config_json & character + wardrobe JSON export/import roundtrip
- Gallery image -> independent map/room background copy (survives gallery cache clear)
"""

from __future__ import annotations

import hashlib
import json
import re
import struct
import zlib
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.db.database import utc_now_iso
from app.main import create_app
from app.world.calendar_context import get_local_now
from app.world.state_service import (
    CARE_WARMTH_LABEL,
    MOOD_BASELINE,
    classify_emotion_target,
    format_mood_whisper,
)

TEST_PASSWORD = "ProductV5TestPass!2026"


@pytest.fixture(autouse=True)
def _disable_bg_scheduler(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RP_TOWN_DISABLE_SCHEDULER", "1")


def _make_png(rgb: tuple[int, int, int] = (120, 180, 210)) -> bytes:
    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", 2, 2, 8, 2, 0, 0, 0)
    row = bytes([0]) + bytes(rgb) * 2
    idat = zlib.compress(row * 2, level=0)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def _make_app(tmp_path: Path):
    settings = Settings(
        data_dir=tmp_path / "data",
        admin_password=TEST_PASSWORD,
    )
    return create_app(settings), settings


def _login(client: TestClient) -> dict[str, str]:
    resp = client.post(
        "/api/auth/login",
        json={"password": TEST_PASSWORD, "device_name": "pytest-v5", "issue_token": True},
    )
    assert resp.status_code == 200
    token = resp.json()["token"]
    assert isinstance(token, str) and token
    return {"Authorization": f"Bearer {token}"}


def _run_on_client_loop(client: TestClient, coro_factory):
    portal = getattr(client, "portal", None)
    assert portal is not None
    return portal.call(coro_factory)


# ---------------------------------------------------------------------------
# 1. Mood Whisper (Zero-Number Invariant) & Map Exposure
# ---------------------------------------------------------------------------


def test_mood_whisper_zero_digits_and_map_exposure(tmp_path: Path) -> None:
    # Enriched positive & care triggers
    assert classify_emotion_target("快披件衣服别淋雨了，给你泡杯热茶").category == "user_care"
    assert classify_emotion_target("贴贴，遇见你真好").category == "direct_to_char_positive"
    assert classify_emotion_target("今天中午吃什么呀").category == "neutral"

    # Baseline -> None (quiet restraint)
    base_state = {
        "mood_joy": MOOD_BASELINE,
        "mood_anger": MOOD_BASELINE,
        "mood_sorrow": MOOD_BASELINE,
        "mood_fear": MOOD_BASELINE,
        "conditions_json": "[]",
    }
    assert format_mood_whisper(base_state) is None
    assert format_mood_whisper(None) is None

    now = datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc)
    future_iso = (now + timedelta(hours=3)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    past_iso = (now - timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")

    # Priority 1: Active conditions mapped or returned cleanly
    care_state = {
        **base_state,
        "conditions_json": json.dumps([{"label": CARE_WARMTH_LABEL, "expires_at": future_iso}], ensure_ascii=False),
    }
    whisper_care = format_mood_whisper(care_state, now=now)
    assert whisper_care == "被你照顾后暖暖的"
    assert not re.search(r"\d", whisper_care)

    rainy_state = {
        **base_state,
        "mood_joy": 8.5,
        "conditions_json": json.dumps([{"label": "窗外下雨有点犯懒", "expires_at": future_iso}], ensure_ascii=False),
    }
    assert format_mood_whisper(rainy_state, now=now) == "窗外下雨有点犯懒"

    # Expired condition & digit-bearing condition must never leak numbers
    expired_and_numeric = {
        **base_state,
        "mood_joy": 7.9,
        "conditions_json": json.dumps(
            [
                {"label": "已过期的旧心境", "expires_at": past_iso},
                {"label": "心情指数88分", "expires_at": future_iso},
            ],
            ensure_ascii=False,
        ),
    }
    whisper_fallback = format_mood_whisper(expired_and_numeric, now=now)
    assert whisper_fallback is not None
    assert not re.search(r"\d", whisper_fallback)

    # All clear deviation branches are non-empty and strictly digit-free
    deviation_cases = [
        {**base_state, "mood_joy": 8.0},
        {**base_state, "mood_joy": 7.0},
        {**base_state, "mood_joy": 4.5},
        {**base_state, "mood_joy": 3.8},
        {**base_state, "mood_anger": 7.9},
        {**base_state, "mood_anger": 7.0},
        {**base_state, "mood_sorrow": 8.1},
        {**base_state, "mood_fear": 7.8},
    ]
    for st in deviation_cases:
        w = format_mood_whisper(st, now=now)
        assert isinstance(w, str) and w.strip()
        assert not re.search(r"\d", w), f"mood_whisper leaked digits: {w!r}"

    # Verify /api/map/town and /api/map/places/{place_id} expose mood_whisper
    app, _ = _make_app(tmp_path)
    with TestClient(app) as client:
        headers = _login(client)
        r = client.post(
            "/api/characters",
            json={
                "id": "char_lily",
                "name": "林汐",
                "persona_text": "温柔喜欢泡茶的室友",
                "room_id": "home_living",
                "activity_text": "在沙发上看窗外",
            },
            headers=headers,
        )
        assert r.status_code == 201

        # Near baseline -> mood_whisper is None on map
        town1 = client.get("/api/map/town", headers=headers).json()
        home_chars = next(p for p in town1["places"] if p["id"] == "home")["characters"]
        assert home_chars[0]["mood_whisper"] is None

        # Trigger user_care -> mood_whisper appears on both L1 town map and L2 place detail
        container = app.state.container
        _run_on_client_loop(
            client,
            lambda: container.state_service.settle_interaction("char_lily", "快披件衣服别淋雨了，多喝热水"),
        )
        town2 = client.get("/api/map/town", headers=headers).json()
        home_chars2 = next(p for p in town2["places"] if p["id"] == "home")["characters"]
        assert home_chars2[0]["mood_whisper"] == "被你照顾后暖暖的"
        assert not re.search(r"\d", home_chars2[0]["mood_whisper"])

        place_detail = client.get("/api/map/places/home", headers=headers).json()
        living = next(rm for rm in place_detail["rooms"] if rm["id"] == "home_living")
        assert living["characters"][0]["mood_whisper"] == "被你照顾后暖暖的"


# ---------------------------------------------------------------------------
# 2. Lunar/Solar Anniversaries Config & GET /api/town/digest
# ---------------------------------------------------------------------------


def test_system_config_anniversaries_and_town_digest(tmp_path: Path) -> None:
    app, _ = _make_app(tmp_path)
    with TestClient(app) as client:
        # Unauthenticated digest -> 401
        assert client.get("/api/town/digest").status_code == 401

        headers = _login(client)

        # Reject invalid important_dates & holiday_overrides
        bad_date = client.put(
            "/api/system/config",
            json={"important_dates": [{"title": "非法月", "month": 13, "day": 1, "is_lunar": False}]},
            headers=headers,
        )
        assert bad_date.status_code == 400
        bad_hol = client.put(
            "/api/system/config",
            json={"holiday_overrides": {"2026-02-12": "party_day"}},
            headers=headers,
        )
        assert bad_hol.status_code == 400

        # Save valid lunar & solar anniversaries + holiday override + sleep gate
        # Note: 2026-02-17 is Lunar 正月初一 (Spring Festival), 5 days after 2026-02-12.
        cfg_resp = client.put(
            "/api/system/config",
            json={
                "sleep_gate_enabled": True,
                "important_dates": [
                    {"id": "ann_valentine", "title": "情人节约会", "month": 2, "day": 14, "is_lunar": False, "note": "一起吃甜品"},
                    {"id": "ann_cny", "title": "农历新年守岁", "month": 1, "day": 1, "is_lunar": True, "note": "贴春联"},
                    {"id": "ann_far", "title": "盛夏海边日", "month": 7, "day": 20, "is_lunar": False, "note": "超30天外"},
                ],
                "holiday_overrides": {"2026-02-12": {"day_type": "holiday", "name": "小镇团圆日"}},
            },
            headers=headers,
        )
        assert cfg_resp.status_code == 200
        cfg = cfg_resp.json()
        assert cfg["sleep_gate_enabled"] is True
        assert len(cfg["important_dates"]) == 3
        assert cfg["holiday_overrides"]["2026-02-12"]["name"] == "小镇团圆日"

        # Seed enabled & disabled characters, weather, diary, backstage, outfit, and mood
        c1 = client.post(
            "/api/characters",
            json={"id": "char_a", "name": "林汐", "persona_text": "温柔", "room_id": "cafe_window", "activity_text": "看书喝茶"},
            headers=headers,
        )
        assert c1.status_code == 201
        c2 = client.post(
            "/api/characters",
            json={"id": "char_off", "name": "停用角色", "persona_text": "停用", "room_id": "home_living", "enabled": False},
            headers=headers,
        )
        assert c2.status_code == 201

        container = app.state.container

        async def _seed_digest_data() -> None:
            db = container.db
            await db.set_config("town_weather_by_date", {"2026-02-12": "微风晴冷"})
            outfit_json = json.dumps(
                {
                    "local_date": "2026-02-12",
                    "name": "冬日绒毛大衣",
                    "description": "米白羊绒大衣配格纹围巾",
                    "source": "daily_gen",
                },
                ensure_ascii=False,
            )
            conds_json = json.dumps(
                [{"label": "窗外放晴心情很好", "expires_at": "2099-01-01T00:00:00.000000Z"}],
                ensure_ascii=False,
            )
            async with db.write_transaction() as conn:
                await conn.execute(
                    "UPDATE character_states SET current_outfit_json = ?, conditions_json = ? WHERE character_id = 'char_a'",
                    (outfit_json, conds_json),
                )
                # Diary on 2026-02-12
                await conn.execute(
                    """
                    INSERT INTO memories (
                      character_id, tier, diary_date, content, tokenized_content, status, created_at, updated_at
                    )
                    VALUES ('char_a', 'diary', '2026-02-12', '今天阳光洒在窗边，很暖和。', '今天 阳光', 'active',
                            '2026-02-12T10:00:00.000000Z', '2026-02-12T10:00:00.000000Z')
                    """
                )
                # Backstage episode (2 messages sharing same trace_id) on 2026-02-12 CST (04:00 UTC = 12:00 CST)
                for seq_idx, text in ((1, "窗边位置真舒服"), (2, "要不要再点块可颂")):
                    await conn.execute(
                        """
                        INSERT INTO timeline_messages (
                          seq, channel, room_key, room_id, sender_type, sender_id,
                          visible_char_ids_json, content, trace_id, created_at
                        )
                        VALUES (?, 'backstage', 'backstage:cafe_window', 'cafe_window', 'character', 'char_a',
                                '["char_a"]', ?, 'bs_trace_01', ?)
                        """,
                        (seq_idx, text, f"2026-02-12T04:0{seq_idx}:00.000000Z"),
                    )

        _run_on_client_loop(client, _seed_digest_data)

        digest_resp = client.get("/api/town/digest", params={"date": "2026-02-12"}, headers=headers)
        assert digest_resp.status_code == 200
        digest = digest_resp.json()

        assert digest["local_date"] == "2026-02-12"
        assert digest["lunar_text"] == "腊月廿五"
        assert digest["festival"] == "小镇团圆日"
        assert digest["weather"] == "微风晴冷"
        assert digest["diary_count_today"] == 1
        assert digest["latest_diary_at"] == "2026-02-12T10:00:00.000000Z"
        assert digest["backstage_count_today"] == 1
        assert digest["backstage_message_count_today"] == 2
        assert digest["latest_backstage_at"] == "2026-02-12T04:02:00.000000Z"

        # Upcoming dates within 30 days: Valentine (2d) + Lunar CNY (5d); far July date excluded
        upcoming = digest["upcoming_dates"]
        assert [(u["id"], u["days_until"], u["is_lunar"]) for u in upcoming] == [
            ("ann_valentine", 2, False),
            ("ann_cny", 5, True),
        ]
        assert upcoming[1]["target_date"] == "2026-02-17"

        # Characters list contains only enabled char_a with outfit summary & digit-free mood_whisper
        assert [c["id"] for c in digest["characters"]] == ["char_a"]
        char_card = digest["characters"][0]
        assert char_card["place_name"] == "街角咖啡馆"
        assert char_card["room_name"] == "窗边卡座"
        assert "冬日绒毛大衣" in char_card["outfit_summary"] or "羊绒大衣" in char_card["outfit_summary"]
        assert char_card["mood_whisper"] == "窗外放晴心情很好"
        assert not re.search(r"\d", char_card["mood_whisper"])


# ---------------------------------------------------------------------------
# 3. Chat Search, Phone Summaries, and Bookmarks CRUD
# ---------------------------------------------------------------------------


def test_chat_search_phone_summaries_and_bookmarks_crud(tmp_path: Path) -> None:
    app, _ = _make_app(tmp_path)
    with TestClient(app) as client:
        for path in ("/api/chat/search?q=hi", "/api/chat/phone-summaries", "/api/chat/bookmarks"):
            assert client.get(path).status_code == 401

        headers = _login(client)
        assert client.post(
            "/api/characters",
            json={"id": "char_a", "name": "林汐", "persona_text": "人设A", "room_id": "home_living"},
            headers=headers,
        ).status_code == 201
        assert client.post(
            "/api/characters",
            json={"id": "char_b", "name": "白桃", "persona_text": "人设B", "room_id": "cafe_window"},
            headers=headers,
        ).status_code == 201
        assert client.post(
            "/api/characters",
            json={"id": "char_off", "name": "停用", "persona_text": "停用", "enabled": False},
            headers=headers,
        ).status_code == 201

        container = app.state.container

        async def _seed_messages() -> dict[str, int]:
            db = container.db
            ts = utc_now_iso()
            ids: dict[str, int] = {}
            rows = [
                ("dm_a1", 1, "phone", "phone:dm:char_a", None, "user", "user", ["char_a"], "晚风吹过海面很温柔", None),
                ("dm_a2", 2, "phone", "phone:dm:char_a", None, "character", "char_a", ["char_a"], "星光落在你肩上啦", None),
                ("dm_a_rec", 3, "phone", "phone:dm:char_a", None, "character", "char_a", ["char_a"], "撤回的星光测试", ts),
                ("dm_b1", 4, "phone", "phone:dm:char_b", None, "character", "char_b", ["char_b"], "热可可刚煮好", None),
                ("grp1", 5, "phone", "phone:group", None, "character", "char_b", ["char_a", "char_b"], "今晚一起看星光电影吧", None),
                ("room1", 6, "in_person", "room:home_living", "home_living", "character", "char_a", ["char_a"], "客厅的星光投影灯打开了", None),
            ]
            async with db.write_transaction() as conn:
                for key, seq, ch, rk, rid, st, sid, vis, content, rec in rows:
                    cur = await conn.execute(
                        """
                        INSERT INTO timeline_messages (
                          seq, channel, room_key, room_id, sender_type, sender_id,
                          visible_char_ids_json, content, recalled_at, created_at
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (seq, ch, rk, rid, st, sid, json.dumps(vis), content, rec, ts),
                    )
                    ids[key] = int(cur.lastrowid or 0)
            return ids

        msg_ids = _run_on_client_loop(client, _seed_messages)

        # Search: blank q rejected
        assert client.get("/api/chat/search", params={"q": "   "}, headers=headers).status_code == 400

        # Global search finds 3 non-recalled matches for "星光" (excludes recalled dm_a_rec)
        search_all = client.get("/api/chat/search", params={"q": "星光"}, headers=headers)
        assert search_all.status_code == 200
        found = search_all.json()["messages"]
        assert [m["id"] for m in found] == [msg_ids["room1"], msg_ids["grp1"], msg_ids["dm_a2"]]
        for m in found:
            for req_key in ("id", "seq", "room_key", "channel", "sender_type", "sender_id", "sender_name", "content", "created_at"):
                assert req_key in m
        assert found[0]["sender_name"] == "林汐"

        # Filtered search by room_key & character_id
        search_room = client.get(
            "/api/chat/search",
            params={"q": "星光", "room_key": "phone:group"},
            headers=headers,
        ).json()["messages"]
        assert [m["id"] for m in search_room] == [msg_ids["grp1"]]

        search_char_b = client.get(
            "/api/chat/search",
            params={"q": "星光", "character_id": "char_b"},
            headers=headers,
        ).json()["messages"]
        assert [m["id"] for m in search_char_b] == [msg_ids["grp1"]]

        # Phone summaries: enabled DMs + phone:group, ignoring recalled dm_a_rec
        ps_resp = client.get("/api/chat/phone-summaries", headers=headers)
        assert ps_resp.status_code == 200
        ps = ps_resp.json()
        keys = [item["room_key"] for item in ps["summaries"]]
        assert keys == ["phone:dm:char_a", "phone:dm:char_b", "phone:group"]
        by_rk = ps["by_room_key"]
        assert by_rk["phone:dm:char_a"]["seq"] == 2
        assert by_rk["phone:dm:char_a"]["sender_name"] == "林汐"
        assert "星光落在你肩上啦" in by_rk["phone:dm:char_a"]["excerpt"]
        assert by_rk["phone:dm:char_b"]["seq"] == 4
        assert by_rk["phone:group"]["seq"] == 5
        assert by_rk["phone:group"]["sender_name"] == "白桃"

        # Bookmarks CRUD
        # Recalled -> 409, missing -> 404
        assert client.post(f"/api/chat/messages/{msg_ids['dm_a_rec']}/bookmark", headers=headers).status_code == 409
        assert client.post("/api/chat/messages/999999/bookmark", headers=headers).status_code == 404

        bm1 = client.post(
            f"/api/chat/messages/{msg_ids['dm_a2']}/bookmark",
            json={"note": "  心动瞬间  "},
            headers=headers,
        )
        assert bm1.status_code == 200
        assert bm1.json()["note"] == "  心动瞬间  "
        assert bm1.json()["bookmarked"] is True

        # Idempotent re-POST without body preserves note
        bm1_idem = client.post(f"/api/chat/messages/{msg_ids['dm_a2']}/bookmark", headers=headers)
        assert bm1_idem.status_code == 200
        assert bm1_idem.json()["note"] == "  心动瞬间  "

        # Update note & add second bookmark for pagination
        bm1_upd = client.post(
            f"/api/chat/messages/{msg_ids['dm_a2']}/bookmark",
            json={"note": "最喜欢的一句"},
            headers=headers,
        )
        assert bm1_upd.status_code == 200
        assert bm1_upd.json()["note"] == "最喜欢的一句"

        assert client.post(
            f"/api/chat/messages/{msg_ids['room1']}/bookmark",
            json={"note": "客厅氛围"},
            headers=headers,
        ).status_code == 200

        page1 = client.get("/api/chat/bookmarks", params={"limit": 1, "offset": 0}, headers=headers).json()
        assert page1["total"] == 2
        assert page1["has_more"] is True
        assert len(page1["bookmarks"]) == 1
        assert page1["bookmarks"][0]["room_name"] == "客厅"
        assert page1["bookmarks"][0]["sender_name"] == "林汐"

        page2 = client.get("/api/chat/bookmarks", params={"limit": 1, "offset": 1}, headers=headers).json()
        assert page2["total"] == 2
        assert page2["has_more"] is False
        assert page2["bookmarks"][0]["note"] == "最喜欢的一句"

        # Delete bookmark (idempotent)
        del1 = client.delete(f"/api/chat/messages/{msg_ids['dm_a2']}/bookmark", headers=headers)
        assert del1.status_code == 200 and del1.json()["deleted"] is True
        del2 = client.delete(f"/api/chat/messages/{msg_ids['dm_a2']}/bookmark", headers=headers)
        assert del2.status_code == 200 and del2.json()["deleted"] is False

        after_del = client.get("/api/chat/bookmarks", headers=headers).json()
        assert after_del["total"] == 1


# ---------------------------------------------------------------------------
# 4. Polaroid Memoir & Markdown / XSS-Safe HTML Export
# ---------------------------------------------------------------------------


def test_chat_memoir_and_export_md_html_xss_escape(tmp_path: Path) -> None:
    app, _ = _make_app(tmp_path)
    with TestClient(app) as client:
        headers = _login(client)
        assert client.post(
            "/api/characters",
            json={"id": "char_a", "name": "林汐<script>bad</script>", "persona_text": "人设"},
            headers=headers,
        ).status_code == 201

        container = app.state.container

        async def _seed_memoir() -> int:
            db = container.db
            await db.set_config("town_weather_by_date", {"2026-11-20": "秋雨微凉"})
            async with db.write_transaction() as conn:
                # 1. Diary with XSS payload on 2026-11-20
                await conn.execute(
                    """
                    INSERT INTO memories (
                      character_id, tier, diary_date, content, tokenized_content, status, created_at, updated_at
                    )
                    VALUES ('char_a', 'diary', '2026-11-20',
                            '雨滴敲窗<script>alert("diary")</script>', '雨滴', 'active',
                            '2026-11-20T14:00:00.000000Z', '2026-11-20T14:00:00.000000Z')
                    """
                )
                # 2. Message + bookmark with XSS on 2026-11-20
                cur = await conn.execute(
                    """
                    INSERT INTO timeline_messages (
                      seq, channel, room_key, room_id, sender_type, sender_id,
                      visible_char_ids_json, content, created_at
                    )
                    VALUES (10, 'phone', 'phone:dm:char_a', NULL, 'character', 'char_a',
                            '["char_a"]', '金句正文 <img src=x onerror=alert(1)>', '2026-11-20T05:00:00.000000Z')
                    """
                )
                msg_id = int(cur.lastrowid or 0)
                # 3. Outfit log on 2026-11-20
                await conn.execute(
                    """
                    INSERT INTO character_outfit_logs (
                      id, character_id, local_date, hour, outfit_name, outfit_description, source, created_at
                    )
                    VALUES ('olog_1', 'char_a', '2026-11-20', 9, '米色风衣', '长款风衣配短靴', 'daily_gen',
                            '2026-11-20T01:00:00.000000Z')
                    """
                )
                # 4. Gallery generated image on 2026-11-20
                await conn.execute(
                    """
                    INSERT INTO generated_images (
                      id, character_id, kind, backend_type, prompt, created_at
                    )
                    VALUES ('gen_memoir0001', 'char_a', 'chat_selfie', 'sta1n',
                            'cozy cafe <script>img()</script>', '2026-11-20T06:00:00.000000Z')
                    """
                )
                # 5. Backstage on earlier day 2026-11-18
                await conn.execute(
                    """
                    INSERT INTO timeline_messages (
                      seq, channel, room_key, room_id, sender_type, sender_id,
                      visible_char_ids_json, content, trace_id, created_at
                    )
                    VALUES (11, 'backstage', 'backstage:home_living', 'home_living', 'character', 'char_a',
                            '["char_a"]', '在客厅泡了一壶桂花乌龙', 'tr_bs_1118', '2026-11-18T03:00:00.000000Z')
                    """
                )
            return msg_id

        bm_msg_id = _run_on_client_loop(client, _seed_memoir)
        assert client.post(
            f"/api/chat/messages/{bm_msg_id}/bookmark",
            json={"note": '<script>alert("note")</script>'},
            headers=headers,
        ).status_code == 200

        memoir_resp = client.get("/api/chat/memoir", params={"month": "2026-11", "limit_days": 30}, headers=headers)
        assert memoir_resp.status_code == 200
        memoir = memoir_resp.json()
        assert memoir["month"] == "2026-11"
        assert [d["local_date"] for d in memoir["days"]] == ["2026-11-20", "2026-11-18"]
        assert memoir["summary"] == {
            "diaries": 1,
            "bookmarks": 1,
            "outfits": 1,
            "images": 1,
            "backstage": 1,
        }
        day20 = memoir["days"][0]
        assert day20["weather"] == "秋雨微凉"
        assert len(day20["diaries"]) == 1
        assert len(day20["bookmarks"]) == 1
        assert len(day20["outfits"]) == 1
        assert len(day20["images"]) == 1

        # Markdown export
        md_resp = client.get(
            "/api/chat/memoir/export",
            params={"month": "2026-11", "format": "md"},
            headers=headers,
        )
        assert md_resp.status_code == 200
        assert "text/markdown" in md_resp.headers["content-type"]
        assert "tide-town-memoir-2026-11.md" in md_resp.headers["content-disposition"]
        assert "# 潮汐小镇 · 2026-11 回忆录" in md_resp.text
        assert "米色风衣" in md_resp.text
        assert "桂花乌龙" in md_resp.text

        # HTML export with strict XSS escaping
        html_resp = client.get(
            "/api/chat/memoir/export",
            params={"month": "2026-11", "format": "html"},
            headers=headers,
        )
        assert html_resp.status_code == 200
        assert "text/html" in html_resp.headers["content-type"]
        assert "tide-town-memoir-2026-11.html" in html_resp.headers["content-disposition"]
        html_body = html_resp.text
        assert "<script" not in html_body.lower()
        assert "<img " not in html_body.lower()
        assert "&lt;script&gt;alert(&quot;diary&quot;)&lt;/script&gt;" in html_body
        assert "&lt;script&gt;alert(&quot;note&quot;)&lt;/script&gt;" in html_body
        assert "&lt;img src=x onerror=alert(1)&gt;" in html_body
        assert "Content-Security-Policy" in html_body

        # Invalid format rejected cleanly
        assert client.get(
            "/api/chat/memoir/export",
            params={"month": "2026-11", "format": "pdf"},
            headers=headers,
        ).status_code == 400


# ---------------------------------------------------------------------------
# 5. Bidirectional Schedule Invite & Companion Patch
# ---------------------------------------------------------------------------


def test_schedule_companion_patch_and_invite(tmp_path: Path) -> None:
    app, _ = _make_app(tmp_path)
    with TestClient(app) as client:
        headers = _login(client)
        assert client.post(
            "/api/characters",
            json={"id": "char_a", "name": "林汐", "persona_text": "温柔", "room_id": "home_living"},
            headers=headers,
        ).status_code == 201

        local_today = get_local_now("Asia/Shanghai").date()
        tomorrow = (local_today + timedelta(days=1)).isoformat()
        day_after = (local_today + timedelta(days=2)).isoformat()
        container = app.state.container

        # Capture WS broadcasts
        broadcasts: list[tuple[str, dict[str, Any]]] = []
        orig_broadcast = container.ws_hub.broadcast

        async def _spy_broadcast(event_type: str, payload: dict[str, Any]):
            broadcasts.append((event_type, dict(payload)))
            return await orig_broadcast(event_type, payload)

        container.ws_hub.broadcast = _spy_broadcast  # type: ignore[method-assign]

        async def _seed_tomorrow_slot() -> int:
            now_iso = utc_now_iso()
            async with container.db.write_transaction() as conn:
                cur = await conn.execute(
                    """
                    INSERT INTO schedule_slots (
                      character_id, local_date, hour, room_id, activity, detail_note,
                      companion_with_json, status, source, locked_by_user, updated_at
                    )
                    VALUES ('char_a', ?, 15, 'bookstore_reading', '安静翻画册', '',
                            '["char_b"]', 'planned', 'daily_gen', 0, ?)
                    """,
                    (tomorrow, now_iso),
                )
                return int(cur.lastrowid or 0)

        slot_id = _run_on_client_loop(client, _seed_tomorrow_slot)

        # PATCH slot supports companion_with deduplication
        patch_resp = client.patch(
            f"/api/schedules/slots/{slot_id}",
            json={"companion_with": ["char_b", "char_b", "  "]},
            headers=headers,
        )
        assert patch_resp.status_code == 200
        assert patch_resp.json()["slot"]["companion_with"] == ["char_b"]

        # POST /api/schedule/invite in SAME room locks existing future slot & preserves existing peer + 'user'
        broadcasts.clear()
        inv_same = client.post(
            "/api/schedule/invite",
            json={
                "character_id": "char_a",
                "date": tomorrow,
                "hour": 15,
                "activity": "一起翻画册聊天",
                "room_id": "bookstore_reading",
            },
            headers=headers,
        )
        assert inv_same.status_code == 200
        slot_same = inv_same.json()["slot"]
        assert slot_same["locked_by_user"] is True
        assert slot_same["room_id"] == "bookstore_reading"
        assert "user" in slot_same["companion_with"]
        assert "char_b" in slot_same["companion_with"]

        # POST /api/schedule/invite to a DIFFERENT room strips stale peer 'char_b' (leaving ['user'])
        broadcasts.clear()
        inv1 = client.post(
            "/api/schedule/invite",
            json={
                "character_id": "char_a",
                "date": tomorrow,
                "hour": 15,
                "activity": "一起挑书喝下午茶",
                "room_id": "cafe_window",
            },
            headers=headers,
        )
        assert inv1.status_code == 200
        inv1_data = inv1.json()
        assert inv1_data["ok"] is True
        slot1 = inv1_data["slot"]
        assert slot1["locked_by_user"] is True
        assert slot1["companion_with"] == ["user"]
        assert slot1["room_id"] == "cafe_window"
        assert slot1["activity"] == "一起挑书喝下午茶"
        assert "一起挑书喝下午茶" in inv1_data["suggested_opener"]
        assert inv1_data["invite_context"]["character_id"] == "char_a"
        assert any(evt == "schedule.updated" for evt, _ in broadcasts)

        # Verify persisted in DB
        async def _read_slot_row():
            return await container.db.fetchone("SELECT locked_by_user, companion_with_json FROM schedule_slots WHERE id = ?", (slot_id,))

        row1 = _run_on_client_loop(client, _read_slot_row)
        assert int(row1["locked_by_user"]) == 1
        assert "user" in json.loads(row1["companion_with_json"])

        # POST /api/schedule/invite on an ungenerated future slot creates locked slot with companion_with=['user']
        broadcasts.clear()
        inv2 = client.post(
            "/api/schedule/invite",
            json={
                "character_id": "char_a",
                "date": day_after,
                "hour": 19,
                "activity": "湖边散步看晚霞",
                "room_id": "park_lake",
            },
            headers=headers,
        )
        assert inv2.status_code == 200
        slot2 = inv2.json()["slot"]
        assert slot2["locked_by_user"] is True
        assert slot2["companion_with"] == ["user"]
        assert slot2["room_id"] == "park_lake"
        assert any(evt == "schedule.updated" for evt, _ in broadcasts)

        # Past date rejected cleanly
        past_inv = client.post(
            "/api/schedule/invite",
            json={"character_id": "char_a", "date": "2020-01-01", "hour": 10},
            headers=headers,
        )
        assert past_inv.status_code == 400
        assert past_inv.json()["error"]["code"] == "ERR_PAST_SCHEDULE_SLOT"


# ---------------------------------------------------------------------------
# 6. Per-Character TTS Config & Character Card + Wardrobe Export/Import
# ---------------------------------------------------------------------------


def test_character_tts_config_and_export_import_roundtrip(tmp_path: Path) -> None:
    app, _ = _make_app(tmp_path)
    with TestClient(app) as client:
        headers = _login(client)
        raw_persona = "\n  你是林汐，保留前后空白与换行！\n  喜欢在雨天听黑胶。  "
        created = client.post(
            "/api/characters",
            json={
                "id": "char_export_src",
                "name": "林汐",
                "aliases": ["小莉", "Lily"],
                "short_bio": "爱泡茶的银发室友",
                "appearance_tags": "silver hair, violet eyes, soft smile",
                "persona_text": raw_persona,
                "default_routine": {
                    "bedroom_room_id": "home_char_a_bedroom",
                    "favorite_rooms": ["cafe_window", "bookstore_reading"],
                    "wake_hour": 8,
                    "sleep_hour": 23,
                    "default_outfit": "浅杏色针织开衫",
                },
                "tts_voice_id": "voice_lily_01",
                "tts_config": {"speed": 1.15, "volume": 1.5},
            },
            headers=headers,
        )
        assert created.status_code == 201
        assert created.json()["tts_config"] == {"speed": 1.15, "volume": 1.5}

        # PUT /api/characters/{id} supports tts_config and tts_config_json + rejects invalid speed/secrets
        upd1 = client.put(
            "/api/characters/char_export_src",
            json={"tts_config_json": {"speed": 0.95, "volume": -1.5}},
            headers=headers,
        )
        assert upd1.status_code == 200
        assert upd1.json()["tts_config"] == {"speed": 0.95, "volume": -1.5}

        bad_speed = client.put(
            "/api/characters/char_export_src",
            json={"tts_config": {"speed": 3.5}},
            headers=headers,
        )
        assert bad_speed.status_code == 400

        bad_secret = client.put(
            "/api/characters/char_export_src",
            json={"tts_config": {"api_key": "sk-must-reject"}},
            headers=headers,
        )
        assert bad_secret.status_code == 400

        # Add 2 wardrobe items to source character
        w1 = client.post(
            "/api/wardrobe/items",
            json={
                "character_id": "char_export_src",
                "name": "月光针织衫",
                "category": "outdoor",
                "description": "  奶白色宽松毛衣配百褶裙  ",
                "visual_tags": "white knit sweater, pleated skirt",
                "seasons": ["autumn", "winter"],
                "weather_tags": ["晴冷"],
                "is_favorite": True,
            },
            headers=headers,
        )
        assert w1.status_code == 201
        w2 = client.post(
            "/api/wardrobe/items",
            json={
                "character_id": "char_export_src",
                "name": "软绒家居服",
                "category": "homewear",
                "description": "淡粉色棉质家居两件套",
                "seasons": ["spring", "autumn"],
            },
            headers=headers,
        )
        assert w2.status_code == 201

        # Export card
        exp_resp = client.get("/api/characters/char_export_src/export", headers=headers)
        assert exp_resp.status_code == 200
        exported = exp_resp.json()
        assert exported["format"] == "tide-town-character-card"
        assert exported["character"]["persona_text"] == raw_persona
        assert exported["character"]["tts_config"] == {"speed": 0.95, "volume": -1.5}
        assert len(exported["wardrobe"]) == 2
        dumped = json.dumps(exported, ensure_ascii=False)
        for sensitive in ("api_key", "secret", "ref_image_asset_id", "image_asset_id"):
            assert sensitive not in dumped

        # Import exported card into a brand-new character (also test graceful foreign room drop)
        import_payload = {
            **exported,
            "character": {
                **exported["character"],
                "name": "林汐·副本",
                "default_routine": {
                    **exported["character"]["default_routine"],
                    "bedroom_room_id": "foreign_room_not_in_db",
                },
            },
        }
        imp_resp = client.post("/api/characters/import", json=import_payload, headers=headers)
        assert imp_resp.status_code == 201
        imp = imp_resp.json()
        new_char = imp["character"]
        assert new_char["id"] != "char_export_src"
        assert new_char["name"] == "林汐·副本"
        assert new_char["persona_text"] == raw_persona  # verbatim!
        assert new_char["aliases"] == ["小莉", "Lily"]
        assert new_char["appearance_tags"] == "silver hair, violet eyes, soft smile"
        assert new_char["tts_config"] == {"speed": 0.95, "volume": -1.5}
        assert new_char["default_routine"]["bedroom_room_id"] is None
        assert new_char["default_routine"]["wake_hour"] == 8
        assert imp["imported_wardrobe_count"] == 2
        imported_names = {i["name"] for i in imp["wardrobe_items"]}
        assert imported_names == {"月光针织衫", "软绒家居服"}
        knit = next(i for i in imp["wardrobe_items"] if i["name"] == "月光针织衫")
        assert knit["description"] == "  奶白色宽松毛衣配百褶裙  "

        # Import rejecting per-character model override
        bad_imp = client.post(
            "/api/characters/import",
            json={"character": {"name": "非法", "persona_text": "x", "model_id": "gpt-4o"}},
            headers=headers,
        )
        assert bad_imp.status_code == 400
        assert bad_imp.json()["error"]["code"] == "ERR_NO_PER_CHAR_MODEL_OVERRIDE"


# ---------------------------------------------------------------------------
# 7. Gallery Image -> Independent Map / Room Asset Copy
# ---------------------------------------------------------------------------


def test_map_asset_from_gallery_independent_copy(tmp_path: Path) -> None:
    app, settings = _make_app(tmp_path)
    with TestClient(app) as client:
        headers = _login(client)
        png_bytes = _make_png((92, 164, 198))
        gen_id = "gen_gallerymap01"

        container = app.state.container

        async def _seed_gallery_image() -> None:
            settings.generated_images_dir.mkdir(parents=True, exist_ok=True)
            img_path = settings.generated_images_dir / f"{gen_id}.png"
            img_path.write_bytes(png_bytes)
            etag = f'W/"{hashlib.sha256(png_bytes).hexdigest()[:32]}"'
            async with container.db.write_transaction() as conn:
                await conn.execute(
                    """
                    INSERT INTO generated_images (
                      id, kind, backend_type, model_id, prompt, file_ext, mime,
                      byte_size, etag, width, height, pinned, created_at
                    )
                    VALUES (?, 'chat_scene', 'sta1n', 'nai-v4', 'watercolor coastal town',
                            'png', 'image/png', ?, ?, 2, 2, 0, ?)
                    """,
                    (gen_id, len(png_bytes), etag, utc_now_iso()),
                )

        _run_on_client_loop(client, _seed_gallery_image)

        # 1. Copy gallery image -> town_bg
        res_town = client.post(
            "/api/map/assets/from-gallery",
            json={"generated_image_id": gen_id, "role": "town_bg"},
            headers=headers,
        )
        assert res_town.status_code == 200
        town_data = res_town.json()
        town_asset_id = town_data["asset_id"]
        assert town_asset_id.startswith("map_")
        assert town_data["bg_mode"] == "custom"
        assert town_data["source_generated_image_id"] == gen_id
        assert (settings.map_assets_dir / f"{town_asset_id}.png").is_file()

        # 2. Copy gallery image -> room_bg
        res_room = client.post(
            "/api/map/assets/from-gallery",
            json={"generated_image_id": gen_id, "role": "room_bg", "target_id": "cafe_window"},
            headers=headers,
        )
        assert res_room.status_code == 200
        room_asset_id = res_room.json()["asset_id"]
        assert room_asset_id.startswith("map_")
        assert room_asset_id != town_asset_id
        assert (settings.map_assets_dir / f"{room_asset_id}.png").is_file()

        # 3. Clear ALL generated-images cache -> map & room assets MUST survive intact!
        clear_resp = client.delete("/api/image-gen/assets", params={"include_pinned": "true"}, headers=headers)
        assert clear_resp.status_code == 200
        assert not (settings.generated_images_dir / f"{gen_id}.png").exists()

        served_town = client.get(f"/api/map/assets/{town_asset_id}", headers=headers)
        assert served_town.status_code == 200
        assert served_town.content == png_bytes

        served_room = client.get(f"/api/map/assets/{room_asset_id}", headers=headers)
        assert served_room.status_code == 200
        assert served_room.content == png_bytes

        # 4. Error handling: invalid role -> 400 (before cache clear would also 400), missing gallery image -> 404
        assert client.post(
            "/api/map/assets/from-gallery",
            json={"generated_image_id": gen_id, "role": "town_bg"},
            headers=headers,
        ).status_code == 404
        assert client.post(
            "/api/map/assets/from-gallery",
            json={"generated_image_id": "gen_missing9999", "role": "town_bg"},
            headers=headers,
        ).status_code == 404
        # Re-seed one image to test invalid role -> 400 cleanly
        _run_on_client_loop(client, _seed_gallery_image)
        bad_role = client.post(
            "/api/map/assets/from-gallery",
            json={"generated_image_id": gen_id, "role": "invalid_role"},
            headers=headers,
        )
        assert bad_role.status_code == 400
        assert bad_role.json()["error"]["code"] == "ERR_INVALID_ASSET_ROLE"
