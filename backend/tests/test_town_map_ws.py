"""Tests for M2-Step1: Two-level town map, CRUD, map assets, and realtime WS hub."""

from __future__ import annotations

import asyncio
import json
import re
import struct
import zlib
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app.api import auth as auth_api
from app.api import characters as characters_api
from app.api import map as map_api
from app.auth.service import AuthService
from app.config import AppError, Settings
from app.db.crypto import SecretManager
from app.db.database import Database
from app.db.migrations import run_migrations
from app.realtime.ws_hub import WSHub
from app.runtime import AppContainer
from app.world.map_service import MapService
from app.world.state_service import StateService
from app.world.transit_service import CharacterTransitService


def _make_png(rgb: tuple[int, int, int] = (255, 0, 0)) -> bytes:
    """Build a valid 1x1 PNG with the specified RGB pixel."""

    def _chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes([0, rgb[0], rgb[1], rgb[2]]))
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def _build_map_test_app(tmp_path: Path) -> FastAPI:
    """Create an isolated FastAPI test app mounting auth, characters, and map/WS routers."""
    cfg = Settings(
        data_dir=tmp_path / "data",
        admin_password="MapTestPassword!2026",
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        cfg.ensure_data_dirs()
        db = Database(cfg.db_path)
        await db.connect()
        await run_migrations(db)

        secrets = SecretManager(cfg.secret_path)
        auth_service = AuthService(db=db, settings=cfg)
        await auth_service.ensure_password_initialized()

        ws_hub = WSHub()
        map_service = MapService(db=db, settings=cfg, ws_hub=ws_hub)

        app.state.container = AppContainer(
            settings=cfg,
            db=db,
            secrets=secrets,
            auth_service=auth_service,
            ws_hub=ws_hub,
            map_service=map_service,
        )
        try:
            yield
        finally:
            await db.close()

    app = FastAPI(lifespan=lifespan)

    @app.exception_handler(AppError)
    async def _handle_app_error(_request: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content=exc.to_dict())

    app.include_router(auth_api.router)
    app.include_router(characters_api.router)
    app.include_router(map_api.router)
    return app


def _login(client: TestClient) -> str:
    resp = client.post(
        "/api/auth/login",
        json={"password": "MapTestPassword!2026", "device_name": "pytest", "issue_token": True},
    )
    assert resp.status_code == 200
    token = resp.json()["token"]
    assert isinstance(token, str) and token
    return token


def test_map_routes_require_auth(tmp_path: Path) -> None:
    app = _build_map_test_app(tmp_path)
    with TestClient(app) as client:
        for method, path in [
            ("GET", "/api/map/town"),
            ("GET", "/api/map/places/home"),
            ("GET", "/api/places"),
            ("POST", "/api/places"),
            ("GET", "/api/rooms"),
            ("POST", "/api/rooms"),
            ("POST", "/api/map/move-user"),
            ("DELETE", "/api/map/assets/town-bg"),
        ]:
            resp = client.request(method, path)
            assert resp.status_code == 401, f"Expected 401 for unauth {method} {path}, got {resp.status_code}"


def test_town_map_character_aggregation_and_home_six_rooms(tmp_path: Path) -> None:
    app = _build_map_test_app(tmp_path)
    with TestClient(app) as client:
        _login(client)

        # Create 2 enabled characters in different places/rooms, plus 1 disabled character.
        r_a = client.post(
            "/api/characters",
            json={
                "id": "char_a",
                "name": "小晴",
                "persona_text": "温和爱看书的室友",
                "room_id": "home_char_a_bedroom",
                "activity_text": "在窗边整理书架",
                "enabled": True,
            },
        )
        assert r_a.status_code == 201

        r_b = client.post(
            "/api/characters",
            json={
                "id": "char_b",
                "name": "晚星",
                "persona_text": "喜欢手冲咖啡的室友",
                "room_id": "cafe_window",
                "activity_text": "喝冰美式画速写",
                "enabled": True,
            },
        )
        assert r_b.status_code == 201

        r_c = client.post(
            "/api/characters",
            json={
                "id": "char_disabled",
                "name": "隐身角色",
                "persona_text": "未启用",
                "room_id": "home_living",
                "activity_text": "不应出现",
                "enabled": False,
            },
        )
        assert r_c.status_code == 201

        # L1: GET /api/map/town aggregates characters to the right town_place
        # Bug #7 three-state contract: defaults to built-in watercolor preset; DELETE -> svg; restore-preset -> preset
        town_resp = client.get("/api/map/town")
        assert town_resp.status_code == 200
        town = town_resp.json()
        assert town["user_room_id"] == "home_living"
        assert town["map_config"]["bg_mode"] == "preset"
        assert town["map_config"]["has_preset_bg"] is True
        assert town["map_config"]["bg_cleared"] is False
        assert town["map_config"]["bg_asset_id"] == "town-overview-afternoon"
        assert town["map_config"]["bg_image_url"] == "/api/map/assets/town-overview-afternoon"

        clr_resp = client.delete("/api/map/assets/town-bg")
        assert clr_resp.status_code == 200
        clr_data = clr_resp.json()
        assert clr_data["cleared"] is True
        assert clr_data["map_config"]["bg_asset_id"] is None
        assert clr_data["map_config"]["bg_image_url"] is None
        assert clr_data["map_config"]["bg_mode"] == "svg"
        assert clr_data["map_config"]["bg_cleared"] is True

        rest_resp = client.post("/api/map/assets/town-bg/restore-preset")
        assert rest_resp.status_code == 200
        rest_data = rest_resp.json()
        assert rest_data["restored"] is True
        assert rest_data["map_config"]["bg_mode"] == "preset"
        assert rest_data["map_config"]["bg_cleared"] is False
        assert rest_data["map_config"]["bg_asset_id"] == "town-overview-afternoon"
        assert rest_data["map_config"]["bg_image_url"] == "/api/map/assets/town-overview-afternoon"

        places_by_id = {p["id"]: p for p in town["places"]}
        assert set(places_by_id.keys()) == {"home", "cafe", "park", "bookstore"}
        assert places_by_id["home"]["room_count"] == 6
        assert [c["id"] for c in places_by_id["home"]["characters"]] == ["char_a"]
        assert places_by_id["home"]["characters"][0]["room_id"] == "home_char_a_bedroom"
        assert places_by_id["home"]["characters"][0]["room_name"] == "角色A的卧室"
        assert places_by_id["home"]["characters"][0]["activity_text"] == "在窗边整理书架"
        assert places_by_id["home"]["characters"][0]["sleep_state"] == "awake"

        assert [c["id"] for c in places_by_id["cafe"]["characters"]] == ["char_b"]
        assert places_by_id["cafe"]["characters"][0]["room_id"] == "cafe_window"
        assert places_by_id["park"]["characters"] == []
        assert places_by_id["bookstore"]["characters"] == []

        # L2: GET /api/map/places/home returns 6 rooms including 3 independent bedrooms
        home_resp = client.get("/api/map/places/home")
        assert home_resp.status_code == 200
        home = home_resp.json()
        assert home["place"]["id"] == "home"
        assert home["user_room_id"] == "home_living"

        room_ids = {r["id"] for r in home["rooms"]}
        expected_home_rooms = {
            "home_living",
            "home_kitchen",
            "home_bath",
            "home_my_bedroom",
            "home_char_a_bedroom",
            "home_char_b_bedroom",
        }
        assert room_ids == expected_home_rooms, f"diff={room_ids ^ expected_home_rooms}"

        rooms_by_id = {r["id"]: r for r in home["rooms"]}
        assert [c["id"] for c in rooms_by_id["home_char_a_bedroom"]["characters"]] == ["char_a"]
        char_a_detail = rooms_by_id["home_char_a_bedroom"]["characters"][0]
        assert char_a_detail["energy"] == 80
        assert char_a_detail["activity_basis"] == "planned"
        assert char_a_detail["conditions"] == []
        assert rooms_by_id["home_living"]["characters"] == []

        # M1-compatible GET /api/places still works identically
        places_compat = client.get("/api/places")
        assert places_compat.status_code == 200
        compat_data = places_compat.json()
        assert compat_data["user_room_id"] == "home_living"
        assert len(compat_data["places"]) == 4


def test_place_and_room_crud_and_coordinate_persistence(tmp_path: Path) -> None:
    app = _build_map_test_app(tmp_path)
    with TestClient(app) as client:
        _login(client)

        # Create a new place
        create_p = client.post(
            "/api/places",
            json={
                "id": "bakery",
                "name": "晨光面包房",
                "description": "  飘着可颂香气的转角小店  ",
                "category": "commercial",
                "map_x": 42.5,
                "map_y": 63.0,
                "icon": "croissant",
            },
        )
        assert create_p.status_code == 201
        place_data = create_p.json()
        assert place_data["id"] == "bakery"
        assert place_data["description"] == "  飘着可颂香气的转角小店  "  # no strip()
        assert place_data["map_x"] == 42.5
        assert place_data["map_y"] == 63.0

        # Update coordinates (map_x, map_y) and verify persistence
        upd_p = client.put(
            "/api/places/bakery",
            json={"map_x": 81.25, "map_y": 19.75, "name": "晨光手作面包房"},
        )
        assert upd_p.status_code == 200
        assert upd_p.json()["map_x"] == 81.25
        assert upd_p.json()["map_y"] == 19.75
        assert upd_p.json()["name"] == "晨光手作面包房"

        # Invalid coordinates rejected
        bad_coord = client.put("/api/places/bakery", json={"map_x": 120.0})
        assert bad_coord.status_code == 400

        # Create a room under the new place
        create_r = client.post(
            "/api/rooms",
            json={
                "id": "bakery_counter",
                "place_id": "bakery",
                "name": "木质柜台",
                "description": "刚出炉的法棍整整齐齐排在玻璃柜里。",
                "room_x": 30.0,
                "room_y": 40.0,
            },
        )
        assert create_r.status_code == 201
        assert create_r.json()["id"] == "bakery_counter"

        # Update room coordinates
        upd_r = client.put(
            "/api/rooms/bakery_counter",
            json={"room_x": 64.5, "room_y": 55.5, "name": "试吃吧台"},
        )
        assert upd_r.status_code == 200
        assert upd_r.json()["room_x"] == 64.5
        assert upd_r.json()["room_y"] == 55.5

        # Move user into the new room
        move_res = client.post("/api/map/move-user", json={"room_id": "bakery_counter"})
        assert move_res.status_code == 200
        assert move_res.json()["user_room_id"] == "bakery_counter"
        assert move_res.json()["place"]["id"] == "bakery"

        # Verify persisted via GET /api/map/town & GET /api/rooms
        town_after = client.get("/api/map/town").json()
        bakery = next(p for p in town_after["places"] if p["id"] == "bakery")
        assert bakery["map_x"] == 81.25
        assert bakery["map_y"] == 19.75
        assert bakery["room_count"] == 1
        assert town_after["user_room_id"] == "bakery_counter"

        rooms_res = client.get("/api/rooms", params={"place_id": "bakery"})
        assert rooms_res.status_code == 200
        assert [r["id"] for r in rooms_res.json()["rooms"]] == ["bakery_counter"]

        # Delete place cascades to room and repairs user_room_id to a valid room
        del_p = client.delete("/api/places/bakery")
        assert del_p.status_code == 200
        assert del_p.json()["deleted"] is True

        assert client.get("/api/map/places/bakery").status_code == 404
        town_final = client.get("/api/map/town").json()
        assert town_final["user_room_id"] != "bakery_counter"
        assert town_final["user_room_id"] is not None


def test_map_assets_magic_validation_etag_cache_and_clear_town_bg(tmp_path: Path) -> None:
    app = _build_map_test_app(tmp_path)
    with TestClient(app) as client:
        _login(client)

        # 1. Fake PNG (text disguised with .png extension) must be rejected
        fake_res = client.post(
            "/api/map/assets",
            files={"file": ("evil.png", b"NOT_A_REAL_PNG_FILE", "image/png")},
            data={"role": "town_bg"},
        )
        assert fake_res.status_code == 400
        assert fake_res.json()["error"]["code"] == "ERR_INVALID_IMAGE"

        # 2. Path traversal asset_id must be rejected cleanly
        traversal_res = client.get("/api/map/assets/..%2F..%2Fetc%2Fpasswd")
        assert traversal_res.status_code == 404

        # 3. Upload valid PNG #1 as town_bg
        png1 = _make_png((255, 10, 20))
        up1 = client.post(
            "/api/map/assets",
            files={"file": ("town_v1.png", png1, "image/png")},
            data={"role": "town_bg"},
        )
        assert up1.status_code == 200
        meta1 = up1.json()
        asset_id_1 = meta1["asset_id"]
        assert meta1["url"] == f"/api/map/assets/{asset_id_1}"
        assert meta1["mime"] == "image/png"
        assert meta1["bytes"] == len(png1)

        # GET /api/map/assets/{id} enforces Cache-Control: private, no-cache + ETag
        get1 = client.get(meta1["url"])
        assert get1.status_code == 200
        assert get1.content == png1
        assert get1.headers["cache-control"] == "private, no-cache"
        etag1 = get1.headers.get("etag")
        assert etag1 and etag1 == meta1["etag"]

        # If-None-Match returns 304 Not Modified with same Cache-Control + ETag
        get1_304 = client.get(meta1["url"], headers={"If-None-Match": etag1})
        assert get1_304.status_code == 304
        assert get1_304.headers["cache-control"] == "private, no-cache"
        assert get1_304.headers["etag"] == etag1

        # 4. Replace town_bg with valid PNG #2 -> new asset_id & new ETag
        png2 = _make_png((10, 200, 90))
        up2 = client.post(
            "/api/map/assets",
            files={"file": ("town_v2.png", png2, "image/png")},
            data={"role": "town_bg"},
        )
        assert up2.status_code == 200
        meta2 = up2.json()
        assert meta2["asset_id"] != asset_id_1

        get2 = client.get(meta2["url"], headers={"If-None-Match": etag1})
        assert get2.status_code == 200
        assert get2.content == png2
        etag2 = get2.headers["etag"]
        assert etag2 != etag1
        assert get2.headers["cache-control"] == "private, no-cache"

        # Town map config reflects latest custom bg
        town_with_bg = client.get("/api/map/town").json()
        assert town_with_bg["map_config"]["bg_asset_id"] == meta2["asset_id"]
        assert town_with_bg["map_config"]["bg_image_url"] == meta2["url"]

        # Also test place_cover & room_bg binding
        cover_res = client.post(
            "/api/map/assets",
            files={"file": ("home_cover.png", png1, "image/png")},
            data={"role": "place_cover", "target_id": "home"},
        )
        assert cover_res.status_code == 200
        room_bg_res = client.post(
            "/api/map/assets",
            files={"file": ("living_bg.png", png2, "image/png")},
            data={"role": "room_bg", "target_id": "home_living"},
        )
        assert room_bg_res.status_code == 200
        home_detail = client.get("/api/map/places/home").json()
        assert home_detail["place"]["cover_image_url"] == cover_res.json()["url"]
        living = next(r for r in home_detail["rooms"] if r["id"] == "home_living")
        assert living["bg_image_url"] == room_bg_res.json()["url"]

        # 5. DELETE /api/map/assets/town-bg restores default SVG fallback and removes unreferenced file
        clr = client.delete("/api/map/assets/town-bg")
        assert clr.status_code == 200
        assert clr.json()["cleared"] is True
        assert clr.json()["map_config"]["bg_asset_id"] is None
        assert clr.json()["map_config"]["bg_image_url"] is None

        # Cleared custom town_bg asset is removed from disk (404, never serves stale asset)
        assert client.get(meta2["url"]).status_code == 404

        town_restored = client.get("/api/map/town").json()
        assert town_restored["map_config"]["bg_asset_id"] is None
        assert town_restored["map_config"]["bg_image_url"] is None

        # 6. Oversized upload (> 15 MB) rejected
        oversized = b"\x89PNG\r\n\x1a\n" + (b"\x00" * (15 * 1024 * 1024))
        over_res = client.post(
            "/api/map/assets",
            files={"file": ("huge.png", oversized, "image/png")},
            data={"role": "town_bg"},
        )
        assert over_res.status_code == 400
        assert over_res.json()["error"]["code"] == "ERR_INVALID_IMAGE"


def test_ws_unauthenticated_rejected_4401_and_authenticated_ping_ack_broadcast(tmp_path: Path) -> None:
    app = _build_map_test_app(tmp_path)
    with TestClient(app) as client:
        # 1. Unauthenticated WS rejected with close code 4401
        with pytest.raises(WebSocketDisconnect) as exc_unauth:
            with client.websocket_connect("/api/ws?client=web"):
                pass
        assert exc_unauth.value.code == 4401

        # Invalid token also rejected with 4401
        with pytest.raises(WebSocketDisconnect) as exc_bad:
            with client.websocket_connect("/api/ws?client=web&token=invalid-token-xyz"):
                pass
        assert exc_bad.value.code == 4401

        # 2. Authenticate and connect via Bearer/query token and Cookie
        token = _login(client)
        container = app.state.container
        ws_hub: WSHub = container.ws_hub

        acked_ids: list[Any] = []
        ws_hub.add_ack_listener(lambda msg_id: acked_ids.append(msg_id))

        with client.websocket_connect(f"/api/ws?client=android_apk&token={token}") as ws:
            assert ws_hub.active_count() == 1
            assert ws_hub.active_count("android_apk") == 1

            # ping -> pong
            ws.send_json({"type": "ping"})
            pong = ws.receive_json()
            assert pong["type"] == "pong"
            assert isinstance(pong["ts"], str) and pong["ts"].endswith("Z")

            # ack -> recorded & hook fired
            ws.send_json({"type": "ack", "msg_id": "proactive-msg-42"})
            # Send a ping right after to synchronize the receive loop before checking hook
            ws.send_json({"type": "ping"})
            assert ws.receive_json()["type"] == "pong"
            assert "proactive-msg-42" in acked_ids
            assert ws_hub.get_ack_timestamp("proactive-msg-42") is not None

            # Real-time broadcast: schedule.updated
            delivered_sched = client.portal.call(
                ws_hub.broadcast,
                "schedule.updated",
                {"character_id": "char_a", "local_date": "2026-12-01", "hours": [14]},
            )
            assert delivered_sched == 1
            sched_evt = ws.receive_json()
            assert sched_evt["type"] == "schedule.updated"
            assert sched_evt["payload"]["character_id"] == "char_a"
            assert sched_evt["character_id"] == "char_a"  # top-level convenience key
            assert sched_evt["hours"] == [14]
            assert "ts" in sched_evt

            # Real-time broadcast: character.moved
            delivered_move = client.portal.call(
                ws_hub.broadcast,
                "character.moved",
                {
                    "character_id": "char_a",
                    "from_room_id": "home_living",
                    "to_room_id": "cafe_window",
                    "to_place_name": "街角咖啡馆",
                    "to_room_name": "窗边卡座",
                },
            )
            assert delivered_move == 1
            move_evt = ws.receive_json()
            assert move_evt["type"] == "character.moved"
            assert move_evt["payload"]["to_room_id"] == "cafe_window"
            assert move_evt["to_room_id"] == "cafe_window"
            assert move_evt["to_place_name"] == "街角咖啡馆"

            # Move user via HTTP API triggers user.moved WS event
            move_http = client.post("/api/map/move-user", json={"room_id": "cafe_bar"})
            assert move_http.status_code == 200
            user_evt = ws.receive_json()
            assert user_evt["type"] == "user.moved"
            assert user_evt["user_room_id"] == "cafe_bar"
            assert user_evt["payload"]["to_room_id"] == "cafe_bar"

        # Disconnected cleanly -> active_count back to 0
        assert ws_hub.active_count() == 0

        # 3. Also verify WS auth via HttpOnly Cookie (set by _login) and Authorization: Bearer header
        with client.websocket_connect("/api/ws?client=web") as ws_cookie:
            assert ws_hub.active_count("web") == 1
            ws_cookie.send_text("not-valid-json")
            err_evt = ws_cookie.receive_json()
            assert err_evt["type"] == "error"
            assert err_evt["code"] == "ERR_INVALID_WS_MESSAGE"
            # Connection remains healthy after malformed JSON
            ws_cookie.send_json({"type": "ping"})
            assert ws_cookie.receive_json()["type"] == "pong"

        with client.websocket_connect(
            "/api/ws?client=web",
            headers={"Authorization": f"Bearer {token}"},
        ) as ws_bearer:
            assert ws_hub.active_count("web") == 1
            ws_bearer.send_json({"type": "ping"})
            assert ws_bearer.receive_json()["type"] == "pong"

        assert ws_hub.active_count() == 0


@pytest.mark.asyncio
async def test_ws_hub_prunes_broken_connection_without_affecting_healthy_clients() -> None:
    hub = WSHub()
    received: list[dict[str, Any]] = []

    class HealthyWS:
        async def send_json(self, data: dict[str, Any]) -> None:
            received.append(data)

    class BrokenWS:
        async def send_json(self, _data: dict[str, Any]) -> None:
            raise RuntimeError("broken pipe")

    healthy = HealthyWS()
    broken = BrokenWS()
    hub.register(healthy, client_type="web")
    hub.register(broken, client_type="android_apk")
    assert hub.active_count() == 2

    delivered = await hub.broadcast("character.moved", {"character_id": "char_b", "to_room_id": "park_lake"})
    assert delivered == 1
    assert hub.active_count() == 1
    assert hub.active_count("android_apk") == 0
    assert len(received) == 1
    assert received[0]["type"] == "character.moved"
    assert received[0]["to_room_id"] == "park_lake"
    assert received[0]["payload"]["to_room_id"] == "park_lake"


def test_characters_api_exposes_digit_free_mood_whisper(tmp_path: Path) -> None:
    """GET /api/characters & GET /api/characters/{id} expose mood_whisper aligned with map APIs and leak zero digits."""
    app = _build_map_test_app(tmp_path)
    with TestClient(app) as client:
        _login(client)

        for cid, name, room_id in [
            ("char_calm", "清风", "home_living"),
            ("char_warm", "林汐", "home_kitchen"),
            ("char_happy", "晚星", "cafe_window"),
        ]:
            resp = client.post(
                "/api/characters",
                json={
                    "id": cid,
                    "name": name,
                    "persona_text": f"{name}的角色设定",
                    "room_id": room_id,
                    "activity_text": "安静待着",
                    "enabled": True,
                },
            )
            assert resp.status_code == 201
            assert resp.json()["mood_whisper"] is None

        # 1. Baseline: all three return mood_whisper=None on both list & detail, with zero numeric mood keys leaked
        forbidden_mood_keys = {"mood_joy", "mood_anger", "mood_sorrow", "mood_fear", "conditions_json"}
        list_base = client.get("/api/characters")
        assert list_base.status_code == 200
        by_id_base = {c["id"]: c for c in list_base.json()["characters"]}
        assert set(by_id_base.keys()) == {"char_calm", "char_warm", "char_happy"}
        for cid in ("char_calm", "char_warm", "char_happy"):
            assert by_id_base[cid]["mood_whisper"] is None
            assert forbidden_mood_keys.isdisjoint(by_id_base[cid].keys())
            detail = client.get(f"/api/characters/{cid}")
            assert detail.status_code == 200
            detail_data = detail.json()
            assert detail_data["mood_whisper"] is None
            assert forbidden_mood_keys.isdisjoint(detail_data.keys())

        # 2. Apply real StateService interactions:
        #    - char_warm: user_care -> active care warmth condition ("被你照顾后暖暖的")
        #    - char_happy: direct_to_char_positive -> mood_joy deviation without condition ("唇角带着轻轻扬起的暖意")
        #    - char_calm: untouched baseline -> remains None
        container = app.state.container
        state_svc = StateService(db=container.db, settings=container.settings)
        client.portal.call(state_svc.settle_interaction, "char_warm", "快披件衣服别淋雨了，多喝热水")
        client.portal.call(state_svc.settle_interaction, "char_happy", "你好可爱，和你聊天真开心")

        list_after = client.get("/api/characters")
        assert list_after.status_code == 200
        by_id_after = {c["id"]: c for c in list_after.json()["characters"]}

        assert by_id_after["char_calm"]["mood_whisper"] is None

        warm_whisper = by_id_after["char_warm"]["mood_whisper"]
        assert warm_whisper == "被你照顾后暖暖的"
        assert not re.search(r"\d", warm_whisper)

        happy_whisper = by_id_after["char_happy"]["mood_whisper"]
        assert happy_whisper == "唇角带着轻轻扬起的暖意"
        assert not re.search(r"\d", happy_whisper)

        # Detail endpoint matches list endpoint verbatim and leaks no numeric mood fields
        for cid, expected in (
            ("char_calm", None),
            ("char_warm", warm_whisper),
            ("char_happy", happy_whisper),
        ):
            detail = client.get(f"/api/characters/{cid}")
            assert detail.status_code == 200
            detail_data = detail.json()
            assert detail_data["mood_whisper"] == expected
            assert forbidden_mood_keys.isdisjoint(detail_data.keys())

        # Verify strict consistency with GET /api/map/town
        town = client.get("/api/map/town").json()
        map_whispers = {
            c["id"]: c["mood_whisper"]
            for p in town["places"]
            for c in p["characters"]
        }
        assert map_whispers["char_calm"] is None
        assert map_whispers["char_warm"] == warm_whisper
        assert map_whispers["char_happy"] == happy_whisper


def test_lazy_get_map_service_injects_container_transit_service(tmp_path: Path) -> None:
    """Lazy _get_map_service initialization wires container.transit_service into MapService."""
    app = _build_map_test_app(tmp_path)
    with TestClient(app) as client:
        _login(client)

        created = client.post(
            "/api/characters",
            json={
                "id": "char_walker",
                "name": "小晴",
                "persona_text": "爱散步的室友",
                "room_id": "home_living",
                "activity_text": "准备出门",
                "enabled": True,
            },
        )
        assert created.status_code == 201

        container = app.state.container
        transit_service = CharacterTransitService(
            db=container.db,
            ws_hub=container.ws_hub,
            seconds_per_hop=5.0,
        )
        container.transit_service = transit_service
        container.map_service = None

        try:
            walk = client.portal.call(
                transit_service.start_walk,
                "char_walker",
                "home_living",
                "cafe_window",
            )
            assert walk is not None

            # Trigger lazy initialization via GET /api/map/town
            town_resp = client.get("/api/map/town")
            assert town_resp.status_code == 200
            assert container.map_service is not None
            assert container.map_service.transit_service is transit_service

            home_place = next(p for p in town_resp.json()["places"] if p["id"] == "home")
            walker_l1 = next(c for c in home_place["characters"] if c["id"] == "char_walker")
            assert walker_l1["transit"] is not None
            assert walker_l1["transit"]["from_room_id"] == "home_living"
            assert walker_l1["transit"]["to_room_id"] == "cafe_window"

            # L2 place detail also exposes active transit via the same lazily-initialized MapService
            place_resp = client.get("/api/map/places/home")
            assert place_resp.status_code == 200
            living = next(r for r in place_resp.json()["rooms"] if r["id"] == "home_living")
            walker_l2 = next(c for c in living["characters"] if c["id"] == "char_walker")
            assert walker_l2["transit"] is not None
            assert walker_l2["transit"]["to_room_id"] == "cafe_window"
        finally:
            client.portal.call(transit_service.stop)
