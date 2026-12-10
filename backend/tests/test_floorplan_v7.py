"""Tests for DB v7 multi-floor top-down indoor floorplans, preset assets, and floor CRUD.

Coverage:
- T1: DB v6 -> v7 idempotent migration, PRAGMA table_info parity between fresh and upgraded DBs,
      12 built-in room floor_id + centered coordinates, and non-destructive re-run idempotency.
- T2: 5 built-in watercolor preset floorplan JPEGs exist and validate cleanly, full three-state
      lifecycle (preset <-> custom <-> svg) via MapService and FastAPI TestClient, HTTP 404
      guard on restore-preset for floors without a preset (preserving custom uploads), and
      gallery image adoption (`POST /api/map/assets/from-gallery` with `role="place_floorplan"`).
- T3: Floor management CRUD (`PUT /api/places/{place_id}/floors`), room creation/update with
      `floor_id`/`room_x`/`room_y` persistence, automatic anti-orphan room migration on floor
      deletion, HTTP 400 validation guards, and HTTP 401 auth enforcement.

All tests execute against real SQLite, real MapService, real on-disk preset assets, and real
FastAPI TestClient (with zero mocked core logic).
"""

from __future__ import annotations

import hashlib
import io
import json
import sqlite3
import struct
import zlib
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

import pytest
from PIL import Image

from app.config import AppError, Settings
from app.db.database import Database, utc_now_iso
from app.db.migrations import SCHEMA_VERSION, run_migrations
from app.realtime.ws_hub import WSHub
from app.world.map_service import DEFAULT_MAP_ASSETS_PRESET_DIR, MapService

try:
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse
    from fastapi.testclient import TestClient

    from app.api import auth as auth_api
    from app.api import map as map_api
    from app.auth.service import AuthService
    from app.db.crypto import SecretManager
    from app.runtime import AppContainer

    _HAS_FASTAPI = True
except ImportError:  # pragma: no cover - allows SQLite/MapService tests on minimal local Python
    _HAS_FASTAPI = False

_SKIP_WITHOUT_FASTAPI = pytest.mark.skipif(
    not _HAS_FASTAPI,
    reason="fastapi not installed in local environment",
)

TEST_PASSWORD = "FloorplanV7!2026"

# Independent authoritative contract for the 5 built-in watercolor top-down floorplan presets
EXPECTED_PRESET_FLOORPLANS: dict[tuple[str, str], str] = {
    ("home", "1f"): "floorplan_home_1f.jpg",
    ("home", "2f"): "floorplan_home_2f.jpg",
    ("cafe", "1f"): "floorplan_cafe_1f.jpg",
    ("park", "1f"): "floorplan_park_1f.jpg",
    ("bookstore", "1f"): "floorplan_bookstore_1f.jpg",
}

EXPECTED_DEFAULT_PLACE_FLOORS: dict[str, list[tuple[str, str, int]]] = {
    "home": [
        ("1f", "一楼 · 公共区", 1),
        ("2f", "二楼 · 卧室区", 2),
    ],
    "cafe": [
        ("1f", "一楼 · 咖啡馆", 1),
    ],
    "park": [
        ("1f", "公园全景", 1),
    ],
    "bookstore": [
        ("1f", "书店平面图", 1),
    ],
}

# Independent authoritative v7 floorplan coordinates for all 12 built-in rooms
EXPECTED_DEFAULT_ROOMS_V7: dict[str, tuple[str, str, float, float]] = {
    "home_living": ("home", "1f", 27.0, 52.0),
    "home_kitchen": ("home", "1f", 73.0, 30.0),
    "home_bath": ("home", "1f", 73.0, 74.0),
    "home_my_bedroom": ("home", "2f", 34.0, 28.0),
    "home_char_a_bedroom": ("home", "2f", 73.0, 28.0),
    "home_char_b_bedroom": ("home", "2f", 74.0, 70.0),
    "cafe_bar": ("cafe", "1f", 31.0, 54.0),
    "cafe_window": ("cafe", "1f", 71.0, 52.0),
    "park_path": ("park", "1f", 25.0, 50.0),
    "park_lake": ("park", "1f", 73.0, 52.0),
    "bookstore_reading": ("bookstore", "1f", 29.0, 50.0),
    "bookstore_terrace": ("bookstore", "1f", 72.0, 50.0),
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_png(rgb: tuple[int, int, int] = (72, 148, 212)) -> bytes:
    """Build a minimal valid 1x1 RGB PNG image."""

    def _chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes([0, rgb[0], rgb[1], rgb[2]]))
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def _make_jpeg(rgb: tuple[int, int, int] = (210, 140, 80)) -> bytes:
    """Build a minimal valid 4x4 RGB JPEG image via Pillow."""
    buf = io.BytesIO()
    Image.new("RGB", (4, 4), color=rgb).save(buf, format="JPEG", quality=90)
    raw = buf.getvalue()
    assert raw.startswith(b"\xff\xd8\xff")
    return raw


async def _table_info(db: Database, table_name: str) -> list[tuple[int, str, str, int, Any, int]]:
    rows = await db.fetchall(f"PRAGMA table_info({table_name})")
    return [
        (
            int(r["cid"]),
            str(r["name"]),
            str(r["type"]),
            int(r["notnull"]),
            r["dflt_value"],
            int(r["pk"]),
        )
        for r in rows
    ]


async def _init_service_env(tmp_path: Path) -> tuple[Database, Settings, WSHub, MapService]:
    settings = Settings(data_dir=tmp_path / "data", admin_password=TEST_PASSWORD)
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    await run_migrations(db)
    ws_hub = WSHub()
    svc = MapService(db=db, settings=settings, ws_hub=ws_hub)
    return db, settings, ws_hub, svc


def _build_floorplan_test_app(tmp_path: Path) -> tuple["FastAPI", Settings]:
    """Create an isolated FastAPI test app with auth + map routers and empty map_assets_dir."""
    cfg = Settings(
        data_dir=tmp_path / "data",
        admin_password=TEST_PASSWORD,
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
    app.include_router(map_api.router)
    return app, cfg


def _login(client: "TestClient") -> dict[str, str]:
    resp = client.post(
        "/api/auth/login",
        json={"password": TEST_PASSWORD, "device_name": "pytest-v7", "issue_token": True},
    )
    assert resp.status_code == 200
    token = resp.json()["token"]
    assert isinstance(token, str) and token
    return {"Authorization": f"Bearer {token}"}


def _assert_preset_files_valid() -> None:
    """Assert all 5 built-in floorplan preset JPEGs exist, are valid JPEGs, and have sensible dimensions/sizes."""
    assert DEFAULT_MAP_ASSETS_PRESET_DIR.is_dir(), (
        f"Missing preset directory: {DEFAULT_MAP_ASSETS_PRESET_DIR}"
    )
    actual_floorplan_files = {
        p.name for p in DEFAULT_MAP_ASSETS_PRESET_DIR.glob("floorplan_*") if p.is_file()
    }
    expected_filenames = set(EXPECTED_PRESET_FLOORPLANS.values())
    assert expected_filenames.issubset(actual_floorplan_files), (
        f"Missing preset floorplan files: {sorted(expected_filenames - actual_floorplan_files)}"
    )

    for (place_id, floor_id), filename in EXPECTED_PRESET_FLOORPLANS.items():
        fpath = DEFAULT_MAP_ASSETS_PRESET_DIR / filename
        assert fpath.is_file(), f"Missing preset file for {place_id}/{floor_id}: {fpath}"
        raw = fpath.read_bytes()
        assert 10_000 <= len(raw) <= 1_500_000, (
            f"Unexpected preset size for {filename}: {len(raw)} bytes"
        )
        assert raw.startswith(b"\xff\xd8\xff"), f"{filename} does not start with JPEG SOI header"
        with Image.open(io.BytesIO(raw)) as img:
            img.load()
            assert img.format == "JPEG", f"{filename} decoded as {img.format}, expected JPEG"
            w, h = img.size
            assert 800 <= w <= 1408, f"{filename} width out of expected range: {w}x{h}"
            assert h > 0 and w > h, f"{filename} should be landscape 16:9, got {w}x{h}"
            aspect = w / h
            assert 1.65 <= aspect <= 1.90, f"{filename} aspect ratio {aspect:.3f} not ~16:9 ({w}x{h})"


# ---------------------------------------------------------------------------
# T1: DB v6 -> v7 Migration Parity & Non-Destructive Idempotency
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_t1_db_v6_to_v7_migration_parity_and_idempotency(tmp_path: Path) -> None:
    assert SCHEMA_VERSION >= 7

    # 1. Fresh empty DB initialization + double-run idempotency
    fresh_db = Database(tmp_path / "fresh_v7.db")
    await fresh_db.connect()
    try:
        await run_migrations(fresh_db)
        await run_migrations(fresh_db)

        fresh_versions = {
            int(r["version"])
            for r in await fresh_db.fetchall("SELECT version FROM schema_migrations")
        }
        assert {1, 2, 3, 4, 5, 6, 7}.issubset(fresh_versions)
        assert fresh_versions == set(range(1, SCHEMA_VERSION + 1))

        fresh_tp_info = await _table_info(fresh_db, "town_places")
        fresh_rm_info = await _table_info(fresh_db, "rooms")

        tp_col_names = [col[1] for col in fresh_tp_info]
        rm_col_names = [col[1] for col in fresh_rm_info]
        assert "floors_json" in tp_col_names
        assert "floor_id" in rm_col_names

        # Verify default places' floors_json
        place_rows = await fresh_db.fetchall("SELECT id, floors_json FROM town_places")
        places_by_id = {str(r["id"]): json.loads(str(r["floors_json"])) for r in place_rows}
        assert set(places_by_id.keys()) == set(EXPECTED_DEFAULT_PLACE_FLOORS.keys()), (
            f"Place IDs diff: {set(places_by_id.keys()) ^ set(EXPECTED_DEFAULT_PLACE_FLOORS.keys())}"
        )
        for pid, expected_floors in EXPECTED_DEFAULT_PLACE_FLOORS.items():
            actual_floors = [
                (str(f["id"]), str(f["name"]), int(f["sort_order"])) for f in places_by_id[pid]
            ]
            assert actual_floors == expected_floors, f"Mismatch floors for {pid}: {actual_floors}"
            assert all(f.get("bg_cleared") is False for f in places_by_id[pid])

        # Verify all 12 default rooms have exact floor_id and centered floorplan coordinates
        room_rows = await fresh_db.fetchall(
            "SELECT id, place_id, floor_id, room_x, room_y FROM rooms"
        )
        fresh_rooms = {
            str(r["id"]): (
                str(r["place_id"]),
                str(r["floor_id"]),
                float(r["room_x"]),
                float(r["room_y"]),
            )
            for r in room_rows
        }
        assert set(fresh_rooms.keys()) == set(EXPECTED_DEFAULT_ROOMS_V7.keys()), (
            f"Room IDs diff: {set(fresh_rooms.keys()) ^ set(EXPECTED_DEFAULT_ROOMS_V7.keys())}"
        )
        assert fresh_rooms == EXPECTED_DEFAULT_ROOMS_V7
    finally:
        await fresh_db.close()

    # 2. Genuine legacy v6 DB (without town_places.floors_json or rooms.floor_id) -> v7 upgrade
    legacy_path = tmp_path / "legacy_v6.db"
    now = utc_now_iso()
    raw = sqlite3.connect(legacy_path)
    try:
        raw.executescript(
            f"""
            PRAGMA foreign_keys=ON;
            CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL);
            INSERT INTO schema_migrations VALUES
              (1, '{now}'), (2, '{now}'), (3, '{now}'),
              (4, '{now}'), (5, '{now}'), (6, '{now}');

            CREATE TABLE town_places (
              id              TEXT PRIMARY KEY,
              name            TEXT NOT NULL,
              description     TEXT NOT NULL DEFAULT '',
              category        TEXT NOT NULL DEFAULT 'residential',
              map_x           REAL NOT NULL DEFAULT 50.0,
              map_y           REAL NOT NULL DEFAULT 50.0,
              cover_image_url TEXT,
              icon            TEXT,
              sort_order      INTEGER NOT NULL DEFAULT 0,
              enabled         INTEGER NOT NULL DEFAULT 1,
              created_at      TEXT NOT NULL
            );

            CREATE TABLE rooms (
              id              TEXT PRIMARY KEY,
              place_id        TEXT NOT NULL REFERENCES town_places(id) ON DELETE CASCADE,
              name            TEXT NOT NULL,
              description     TEXT NOT NULL DEFAULT '',
              room_x          REAL NOT NULL DEFAULT 50.0,
              room_y          REAL NOT NULL DEFAULT 50.0,
              bg_image_url    TEXT,
              icon            TEXT,
              sort_order      INTEGER NOT NULL DEFAULT 0,
              enabled         INTEGER NOT NULL DEFAULT 1,
              created_at      TEXT NOT NULL
            );
            CREATE INDEX idx_rooms_place ON rooms(place_id, sort_order);

            INSERT INTO town_places (id, name, description, category, map_x, map_y, icon, sort_order, enabled, created_at)
            VALUES
              ('home', '主角的家', '两层住宅', 'residential', 10.5, 22.0, 'home', 1, 1, '{now}'),
              ('cafe', '街角咖啡馆', '咖啡馆', 'commercial', 89.5, 21.0, 'coffee', 2, 1, '{now}'),
              ('park', '中心公园', '环湖公园', 'outdoor', 83.5, 52.0, 'trees', 3, 1, '{now}'),
              ('bookstore', '小镇书店', '独立书店', 'public', 44.5, 80.0, 'book-open', 4, 1, '{now}'),
              ('atelier', '河畔画室', '用户自定义场所', 'public', 55.0, 66.0, 'palette', 5, 1, '{now}');

            INSERT INTO rooms (id, place_id, name, description, room_x, room_y, bg_image_url, icon, sort_order, enabled, created_at)
            VALUES
              ('home_living', 'home', '用户改名客厅', '用户自定义客厅描述', 11.0, 12.0, '/api/map/assets/map_custom_living', 'sofa', 1, 1, '{now}'),
              ('home_kitchen', 'home', '厨房', '厨房描述', 13.0, 14.0, NULL, 'utensils', 2, 1, '{now}'),
              ('home_bath', 'home', '浴室', '浴室描述', 15.0, 16.0, NULL, 'bath', 3, 1, '{now}'),
              ('home_my_bedroom', 'home', '用户改名主卧', '用户自定义主卧描述', 17.0, 18.0, '/api/map/assets/map_custom_bed', 'bed', 4, 1, '{now}'),
              ('home_char_a_bedroom', 'home', '角色A的卧室', 'A卧室', 19.0, 20.0, NULL, 'bed-double', 5, 1, '{now}'),
              ('home_char_b_bedroom', 'home', '角色B的卧室', 'B卧室', 21.0, 22.0, NULL, 'bed-double', 6, 1, '{now}'),
              ('home_sunroom', 'home', '用户新增阳光房', '绝不应被覆盖坐标', 18.5, 82.5, NULL, 'sun', 7, 1, '{now}'),
              ('cafe_bar', 'cafe', '吧台座位', '吧台', 23.0, 24.0, NULL, 'cup-soda', 1, 1, '{now}'),
              ('cafe_window', 'cafe', '窗边卡座', '卡座', 25.0, 26.0, NULL, 'armchair', 2, 1, '{now}'),
              ('park_lake', 'park', '湖边长椅', '湖边', 27.0, 28.0, NULL, 'waves', 1, 1, '{now}'),
              ('park_path', 'park', '树荫步道', '步道', 29.0, 30.0, NULL, 'footprints', 2, 1, '{now}'),
              ('bookstore_reading', 'bookstore', '静读区', '静读区', 31.0, 32.0, NULL, 'book-open', 1, 1, '{now}'),
              ('bookstore_terrace', 'bookstore', '二楼露台', '露台', 33.0, 34.0, NULL, 'sun', 2, 1, '{now}'),
              ('atelier_main', 'atelier', '画室主厅', '自定义画室', 42.5, 63.0, NULL, 'brush', 1, 1, '{now}');
            """
        )
        raw.commit()
    finally:
        raw.close()

    legacy_db = Database(legacy_path)
    await legacy_db.connect()
    try:
        # First upgrade: v6 -> v7
        await run_migrations(legacy_db)

        legacy_versions = {
            int(r["version"])
            for r in await legacy_db.fetchall("SELECT version FROM schema_migrations")
        }
        assert legacy_versions == set(range(1, SCHEMA_VERSION + 1))

        # 100% PRAGMA table_info parity (cid, name, type, notnull, default, pk)
        upgraded_tp_info = await _table_info(legacy_db, "town_places")
        upgraded_rm_info = await _table_info(legacy_db, "rooms")
        assert upgraded_tp_info == fresh_tp_info
        assert upgraded_rm_info == fresh_rm_info

        # All 12 built-in rooms received exact v7 floor_id and floorplan coordinates
        upgraded_builtin_rows = await legacy_db.fetchall(
            "SELECT id, place_id, floor_id, room_x, room_y, name, description, bg_image_url "
            "FROM rooms WHERE id NOT IN ('home_sunroom', 'atelier_main')"
        )
        upgraded_builtin = {
            str(r["id"]): (
                str(r["place_id"]),
                str(r["floor_id"]),
                float(r["room_x"]),
                float(r["room_y"]),
            )
            for r in upgraded_builtin_rows
        }
        assert set(upgraded_builtin.keys()) == set(EXPECTED_DEFAULT_ROOMS_V7.keys())
        assert upgraded_builtin == EXPECTED_DEFAULT_ROOMS_V7

        # User-edited names, descriptions, and custom bg_image_url survived v6 -> v7 upgrade
        by_id = {str(r["id"]): r for r in upgraded_builtin_rows}
        assert by_id["home_living"]["name"] == "用户改名客厅"
        assert by_id["home_living"]["description"] == "用户自定义客厅描述"
        assert by_id["home_living"]["bg_image_url"] == "/api/map/assets/map_custom_living"
        assert by_id["home_my_bedroom"]["name"] == "用户改名主卧"
        assert by_id["home_my_bedroom"]["bg_image_url"] == "/api/map/assets/map_custom_bed"

        # Custom place & custom rooms preserved + fallback floors_json/floor_id backfilled
        atelier_row = await legacy_db.fetchone("SELECT floors_json FROM town_places WHERE id = 'atelier'")
        assert atelier_row is not None
        assert json.loads(str(atelier_row["floors_json"])) == [
            {"id": "1f", "name": "一楼", "sort_order": 1, "bg_cleared": False}
        ]
        sunroom = await legacy_db.fetchone(
            "SELECT name, floor_id, room_x, room_y FROM rooms WHERE id = 'home_sunroom'"
        )
        assert sunroom is not None
        assert (sunroom["name"], sunroom["floor_id"], float(sunroom["room_x"]), float(sunroom["room_y"])) == (
            "用户新增阳光房",
            "1f",
            18.5,
            82.5,
        )
        atelier_room = await legacy_db.fetchone(
            "SELECT name, floor_id, room_x, room_y FROM rooms WHERE id = 'atelier_main'"
        )
        assert atelier_room is not None
        assert (
            atelier_room["name"],
            atelier_room["floor_id"],
            float(atelier_room["room_x"]),
            float(atelier_room["room_y"]),
        ) == ("画室主厅", "1f", 42.5, 63.0)

        # 3. Post-upgrade user edits: rename rooms, drag coordinates, customize floors_json
        custom_home_floors = [
            {"id": "1f", "name": "一楼 · 暖阳区", "sort_order": 1, "bg_cleared": False},
            {"id": "2f", "name": "二楼 · 休憩区", "sort_order": 2, "bg_cleared": True},
            {"id": "3f", "name": "三楼 · 阁楼", "sort_order": 3, "bg_cleared": False},
        ]
        await legacy_db.execute_write(
            "UPDATE rooms SET name = ?, room_x = ?, room_y = ?, floor_id = ? WHERE id = 'home_living'",
            ("拖拽后的暖阳客厅", 41.5, 66.5, "1f"),
        )
        await legacy_db.execute_write(
            "UPDATE rooms SET name = ?, room_x = ?, room_y = ?, floor_id = ? WHERE id = 'home_my_bedroom'",
            ("阁楼观星卧", 51.0, 44.5, "3f"),
        )
        await legacy_db.execute_write(
            "UPDATE town_places SET floors_json = ? WHERE id = 'home'",
            (json.dumps(custom_home_floors, ensure_ascii=False),),
        )

        # Second run of run_migrations() MUST NOT overwrite user's edited names, coords, floor_id, or floors_json
        await run_migrations(legacy_db)

        living_after = await legacy_db.fetchone(
            "SELECT name, room_x, room_y, floor_id FROM rooms WHERE id = 'home_living'"
        )
        assert living_after is not None
        assert (
            living_after["name"],
            float(living_after["room_x"]),
            float(living_after["room_y"]),
            living_after["floor_id"],
        ) == ("拖拽后的暖阳客厅", 41.5, 66.5, "1f")

        bed_after = await legacy_db.fetchone(
            "SELECT name, room_x, room_y, floor_id FROM rooms WHERE id = 'home_my_bedroom'"
        )
        assert bed_after is not None
        assert (
            bed_after["name"],
            float(bed_after["room_x"]),
            float(bed_after["room_y"]),
            bed_after["floor_id"],
        ) == ("阁楼观星卧", 51.0, 44.5, "3f")

        home_floors_after = await legacy_db.fetchone(
            "SELECT floors_json FROM town_places WHERE id = 'home'"
        )
        assert home_floors_after is not None
        assert json.loads(str(home_floors_after["floors_json"])) == custom_home_floors
    finally:
        await legacy_db.close()


# ---------------------------------------------------------------------------
# T2: 5 Built-in Preset Floorplans & Three-State Lifecycle (Service + HTTP)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_t2_service_five_presets_and_three_state_lifecycle(tmp_path: Path) -> None:
    _assert_preset_files_valid()

    db, settings, _ws_hub, svc = await _init_service_env(tmp_path)
    try:
        assert list(settings.map_assets_dir.iterdir()) == []

        # Default preset discovery across all 4 built-in places (5 floors total)
        town = await svc.get_town_map()
        places_by_id = {p["id"]: p for p in town["places"]}
        assert [f["id"] for f in places_by_id["home"]["floors"]] == ["1f", "2f"]

        for (place_id, floor_id), filename in EXPECTED_PRESET_FLOORPLANS.items():
            floors = places_by_id[place_id]["floors"]
            fl = next(f for f in floors if f["id"] == floor_id)
            assert fl["bg_mode"] == "preset"
            assert fl["has_preset"] is True
            assert fl["bg_cleared"] is False
            assert fl["image_url"] == f"/api/map/assets/{filename}"

            raw, mime, etag = svc.load_map_asset(filename)
            assert mime == "image/jpeg"
            assert raw == (DEFAULT_MAP_ASSETS_PRESET_DIR / filename).read_bytes()
            assert etag.startswith('"') and etag.endswith('"')

        # Upload custom PNG on home/2f -> custom with ?v=
        custom_png = _make_png((55, 130, 195))
        up_png = await svc.save_map_asset(
            filename="custom_2f.png",
            content_bytes=custom_png,
            role="place_floorplan",
            target_id="home",
            floor_id="2f",
        )
        assert up_png["bg_mode"] == "custom"
        assert up_png["bg_cleared"] is False
        assert up_png["has_preset"] is True
        assert up_png["image_url"].startswith("/api/map/assets/floorplan_home_2f.png?v=")
        assert (settings.map_assets_dir / "floorplan_home_2f.png").is_file()

        # Upload custom JPEG replacing PNG -> cleans stale .png and overrides preset .jpg bytes
        custom_jpg = _make_jpeg((190, 110, 60))
        up_jpg = await svc.save_map_asset(
            filename="custom_2f.jpg",
            content_bytes=custom_jpg,
            role="place_floorplan",
            target_id="home",
            floor_id="2f",
        )
        assert up_jpg["bg_mode"] == "custom"
        assert up_jpg["image_url"].startswith("/api/map/assets/floorplan_home_2f.jpg?v=")
        assert not (settings.map_assets_dir / "floorplan_home_2f.png").exists()
        assert (settings.map_assets_dir / "floorplan_home_2f.jpg").is_file()
        served_custom, served_mime, _ = svc.load_map_asset("floorplan_home_2f.jpg")
        assert served_mime == "image/jpeg"
        assert served_custom == custom_jpg

        # Clear floorplan -> svg, custom file deleted, built-in preset preserved
        cleared = await svc.clear_floorplan_asset("home", "2f")
        assert cleared["cleared"] is True
        assert cleared["bg_mode"] == "svg"
        assert cleared["bg_cleared"] is True
        assert cleared["has_preset"] is True
        assert cleared["image_url"] is None
        assert not (settings.map_assets_dir / "floorplan_home_2f.jpg").exists()
        assert (DEFAULT_MAP_ASSETS_PRESET_DIR / "floorplan_home_2f.jpg").is_file()

        # Restore preset -> back to preset serving built-in JPEG bytes
        restored = await svc.restore_preset_floorplan("home", "2f")
        assert restored["restored"] is True
        assert restored["bg_mode"] == "preset"
        assert restored["bg_cleared"] is False
        assert restored["has_preset"] is True
        assert restored["image_url"] == "/api/map/assets/floorplan_home_2f.jpg"
        served_preset, _, _ = svc.load_map_asset("floorplan_home_2f.jpg")
        assert served_preset == (DEFAULT_MAP_ASSETS_PRESET_DIR / "floorplan_home_2f.jpg").read_bytes()

        # Restore-preset on a floor WITHOUT preset -> 404 & MUST NOT delete custom image
        await svc.update_place_floors(
            "home",
            [
                {"id": "1f", "name": "一楼 · 公共区", "sort_order": 1},
                {"id": "2f", "name": "二楼 · 卧室区", "sort_order": 2},
                {"id": "3f", "name": "三楼 · 阁楼", "sort_order": 3},
            ],
        )
        attic_png = _make_png((120, 90, 170))
        up_attic = await svc.save_floorplan_asset("home", "3f", attic_png, "attic.png")
        assert up_attic["bg_mode"] == "custom"
        assert up_attic["has_preset"] is False
        attic_file = settings.map_assets_dir / "floorplan_home_3f.png"
        assert attic_file.is_file()

        with pytest.raises(AppError) as exc_info:
            await svc.restore_preset_floorplan("home", "3f")
        assert exc_info.value.status_code == 404
        assert exc_info.value.code == "ERR_FLOORPLAN_PRESET_NOT_FOUND"
        assert attic_file.is_file(), "404 restore-preset must NOT delete existing custom floorplan"
        detail = await svc.get_place_detail("home")
        fl_3f = next(f for f in detail["place"]["floors"] if f["id"] == "3f")
        assert fl_3f["bg_mode"] == "custom"
        assert fl_3f["bg_cleared"] is False
    finally:
        await db.close()


@_SKIP_WITHOUT_FASTAPI
def test_t2_http_five_presets_three_state_and_gallery_adoption(tmp_path: Path) -> None:
    _assert_preset_files_valid()

    app, settings = _build_floorplan_test_app(tmp_path)
    with TestClient(app) as client:
        headers = _login(client)
        assert list(settings.map_assets_dir.iterdir()) == []

        # 1. GET /api/map/town exposes home 1f/2f and all 5 presets as bg_mode="preset", has_preset=True
        town_resp = client.get("/api/map/town", headers=headers)
        assert town_resp.status_code == 200
        places_by_id = {p["id"]: p for p in town_resp.json()["places"]}

        home_floors = places_by_id["home"]["floors"]
        assert [f["id"] for f in home_floors] == ["1f", "2f"]
        for fl in home_floors:
            assert fl["bg_mode"] == "preset"
            assert fl["has_preset"] is True
            assert fl["bg_cleared"] is False

        for (place_id, floor_id), filename in EXPECTED_PRESET_FLOORPLANS.items():
            fl = next(f for f in places_by_id[place_id]["floors"] if f["id"] == floor_id)
            assert fl["bg_mode"] == "preset"
            assert fl["has_preset"] is True
            assert fl["image_url"] == f"/api/map/assets/{filename}"

        # 2. GET /api/map/assets/floorplan_home_1f.jpg returns HTTP 200 image/jpeg + ETag/304
        asset_resp = client.get("/api/map/assets/floorplan_home_1f.jpg", headers=headers)
        assert asset_resp.status_code == 200
        assert asset_resp.headers["content-type"] == "image/jpeg"
        assert asset_resp.headers["cache-control"] == "private, no-cache"
        assert asset_resp.content.startswith(b"\xff\xd8\xff")
        assert asset_resp.content == (DEFAULT_MAP_ASSETS_PRESET_DIR / "floorplan_home_1f.jpg").read_bytes()
        etag = asset_resp.headers.get("etag")
        assert etag
        not_mod = client.get(
            "/api/map/assets/floorplan_home_1f.jpg",
            headers={**headers, "If-None-Match": etag},
        )
        assert not_mod.status_code == 304

        # 3. Upload custom floorplan on home/2f -> bg_mode="custom" with ?v=
        custom_png = _make_png((48, 162, 198))
        up_resp = client.post(
            "/api/map/assets",
            files={"file": ("home_2f_custom.png", custom_png, "image/png")},
            data={"role": "place_floorplan", "target_id": "home", "floor_id": "2f"},
            headers=headers,
        )
        assert up_resp.status_code == 200
        up_body = up_resp.json()
        assert up_body["bg_mode"] == "custom"
        assert up_body["bg_cleared"] is False
        assert up_body["has_preset"] is True
        assert up_body["place_id"] == "home"
        assert up_body["floor_id"] == "2f"
        assert "?v=" in up_body["image_url"]
        assert up_body["image_url"].startswith("/api/map/assets/floorplan_home_2f.png?v=")

        served_custom = client.get(up_body["image_url"], headers=headers)
        assert served_custom.status_code == 200
        assert served_custom.headers["content-type"] == "image/png"
        assert served_custom.content == custom_png

        # Confirm town view reflects 1f=preset, 2f=custom
        town_after_up = client.get("/api/map/town", headers=headers).json()
        home_after_up = {
            f["id"]: f for f in next(p for p in town_after_up["places"] if p["id"] == "home")["floors"]
        }
        assert home_after_up["1f"]["bg_mode"] == "preset"
        assert home_after_up["2f"]["bg_mode"] == "custom"
        assert home_after_up["2f"]["image_url"] == up_body["image_url"]

        # 4. Clear floorplan -> bg_mode="svg", bg_cleared=True, image_url=None
        clr_resp = client.delete("/api/map/assets/floorplan/home/2f", headers=headers)
        assert clr_resp.status_code == 200
        clr_body = clr_resp.json()
        assert clr_body["cleared"] is True
        assert clr_body["bg_mode"] == "svg"
        assert clr_body["bg_cleared"] is True
        assert clr_body["has_preset"] is True
        assert clr_body["image_url"] is None
        assert not (settings.map_assets_dir / "floorplan_home_2f.png").exists()

        town_after_clr = client.get("/api/map/town", headers=headers).json()
        fl_2f_clr = next(
            f
            for f in next(p for p in town_after_clr["places"] if p["id"] == "home")["floors"]
            if f["id"] == "2f"
        )
        assert fl_2f_clr["bg_mode"] == "svg"
        assert fl_2f_clr["bg_cleared"] is True
        assert fl_2f_clr["image_url"] is None

        # 5. Restore preset -> back to bg_mode="preset"
        rest_resp = client.post("/api/map/assets/floorplan/home/2f/restore-preset", headers=headers)
        assert rest_resp.status_code == 200
        rest_body = rest_resp.json()
        assert rest_body["restored"] is True
        assert rest_body["bg_mode"] == "preset"
        assert rest_body["bg_cleared"] is False
        assert rest_body["has_preset"] is True
        assert rest_body["image_url"] == "/api/map/assets/floorplan_home_2f.jpg"

        restored_img = client.get(rest_body["image_url"], headers=headers)
        assert restored_img.status_code == 200
        assert restored_img.headers["content-type"] == "image/jpeg"
        assert restored_img.content == (DEFAULT_MAP_ASSETS_PRESET_DIR / "floorplan_home_2f.jpg").read_bytes()

        # 6. No-preset floor: restore-preset returns HTTP 404 and MUST NOT delete custom image
        add_3f = client.put(
            "/api/places/home/floors",
            json={
                "floors": [
                    {"id": "1f", "name": "一楼 · 公共区", "sort_order": 1},
                    {"id": "2f", "name": "二楼 · 卧室区", "sort_order": 2},
                    {"id": "3f", "name": "三楼 · 阁楼", "sort_order": 3},
                ]
            },
            headers=headers,
        )
        assert add_3f.status_code == 200

        attic_jpg = _make_jpeg((160, 120, 200))
        up_3f = client.post(
            "/api/map/assets",
            files={"file": ("attic.jpg", attic_jpg, "image/jpeg")},
            data={"role": "place_floorplan", "target_id": "home", "floor_id": "3f"},
            headers=headers,
        )
        assert up_3f.status_code == 200
        attic_url = up_3f.json()["image_url"]
        assert up_3f.json()["bg_mode"] == "custom"
        assert up_3f.json()["has_preset"] is False
        attic_file = settings.map_assets_dir / "floorplan_home_3f.jpg"
        assert attic_file.is_file()

        no_preset_resp = client.post("/api/map/assets/floorplan/home/3f/restore-preset", headers=headers)
        assert no_preset_resp.status_code == 404
        assert no_preset_resp.json()["error"]["code"] == "ERR_FLOORPLAN_PRESET_NOT_FOUND"
        assert attic_file.is_file(), "restore-preset 404 must preserve existing custom floorplan"
        still_served = client.get(attic_url, headers=headers)
        assert still_served.status_code == 200
        assert still_served.content == attic_jpg

        # 7. Gallery adoption (`POST /api/map/assets/from-gallery` with `role="place_floorplan"`)
        gen_id = "gen_floorplan01"
        gallery_png = _make_png((88, 176, 132))
        container: AppContainer = app.state.container

        async def _seed_gallery() -> None:
            settings.generated_images_dir.mkdir(parents=True, exist_ok=True)
            (settings.generated_images_dir / f"{gen_id}.png").write_bytes(gallery_png)
            g_etag = f'W/"{hashlib.sha256(gallery_png).hexdigest()[:32]}"'
            async with container.db.write_transaction() as conn:
                await conn.execute(
                    """
                    INSERT INTO generated_images (
                      id, kind, backend_type, model_id, prompt, file_ext, mime,
                      byte_size, etag, width, height, pinned, created_at
                    )
                    VALUES (?, 'chat_scene', 'sta1n', 'nai-v4', 'cozy cafe top-down floorplan',
                            'png', 'image/png', ?, ?, 1, 1, 0, ?)
                    """,
                    (gen_id, len(gallery_png), g_etag, utc_now_iso()),
                )

        assert client.portal is not None
        client.portal.call(_seed_gallery)

        adopt_resp = client.post(
            "/api/map/assets/from-gallery",
            json={
                "generated_image_id": gen_id,
                "role": "place_floorplan",
                "target_id": "cafe",
                "floor_id": "1f",
            },
            headers=headers,
        )
        assert adopt_resp.status_code == 200
        adopt_body = adopt_resp.json()
        assert adopt_body["bg_mode"] == "custom"
        assert adopt_body["bg_cleared"] is False
        assert adopt_body["place_id"] == "cafe"
        assert adopt_body["floor_id"] == "1f"
        assert adopt_body["source_generated_image_id"] == gen_id
        assert "?v=" in adopt_body["image_url"]

        # Remove source gallery file to prove independent copy survival
        (settings.generated_images_dir / f"{gen_id}.png").unlink()
        served_adopted = client.get(adopt_body["image_url"], headers=headers)
        assert served_adopted.status_code == 200
        assert served_adopted.content == gallery_png

        cafe_detail = client.get("/api/map/places/cafe", headers=headers).json()
        assert cafe_detail["place"]["floors"][0]["bg_mode"] == "custom"
        assert cafe_detail["place"]["floors"][0]["image_url"] == adopt_body["image_url"]


# ---------------------------------------------------------------------------
# T3: Floor CRUD, Anti-Orphan Migration, Validation & Auth (Service + HTTP)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_t3_service_floor_crud_anti_orphan_and_validation(tmp_path: Path) -> None:
    db, settings, _ws_hub, svc = await _init_service_env(tmp_path)
    try:
        # 1. Add 3f (阁楼)
        floors_3 = await svc.update_place_floors(
            "home",
            [
                {"id": "1f", "name": "一楼 · 公共区", "sort_order": 1},
                {"id": "2f", "name": "二楼 · 卧室区", "sort_order": 2},
                {"id": "3f", "name": "三楼 · 阁楼", "sort_order": 3},
            ],
        )
        assert [f["id"] for f in floors_3] == ["1f", "2f", "3f"]
        assert floors_3[2]["name"] == "三楼 · 阁楼"
        assert floors_3[2]["has_preset"] is False
        assert floors_3[2]["bg_mode"] == "svg"

        # 2. Create room on 3f + update room_x/room_y/floor_id persistence
        created = await svc.create_room(
            room_id="home_attic_study",
            place_id="home",
            floor_id="3f",
            name="阁楼书房",
            room_x=45.0,
            room_y=55.0,
        )
        assert created["floor_id"] == "3f"
        assert (created["room_x"], created["room_y"]) == (45.0, 55.0)

        moved_2f = await svc.update_room(
            "home_attic_study",
            {"room_x": 62.5, "room_y": 38.5, "floor_id": "2f"},
        )
        assert moved_2f["floor_id"] == "2f"
        assert (moved_2f["room_x"], moved_2f["room_y"]) == (62.5, 38.5)

        back_3f = await svc.update_room(
            "home_attic_study",
            {"room_x": 68.0, "room_y": 42.0, "floor_id": "3f"},
        )
        assert back_3f["floor_id"] == "3f"

        # Upload custom floorplan on 3f to verify GC when 3f is deleted
        await svc.save_floorplan_asset("home", "3f", _make_png((99, 88, 77)), "attic.png")
        assert (settings.map_assets_dir / "floorplan_home_3f.png").is_file()

        # 3. Delete 3f -> room automatically migrates to 1f (0 orphan rooms) & custom 3f file cleaned
        floors_2 = await svc.update_place_floors(
            "home",
            [
                {"id": "1f", "name": "一楼 · 公共区", "sort_order": 1},
                {"id": "2f", "name": "二楼 · 卧室区", "sort_order": 2},
            ],
        )
        assert [f["id"] for f in floors_2] == ["1f", "2f"]
        assert not (settings.map_assets_dir / "floorplan_home_3f.png").exists()

        row = await db.fetchone(
            "SELECT floor_id, room_x, room_y, name FROM rooms WHERE id = 'home_attic_study'"
        )
        assert row is not None
        assert (row["floor_id"], float(row["room_x"]), float(row["room_y"]), row["name"]) == (
            "1f",
            68.0,
            42.0,
            "阁楼书房",
        )
        orphan_rows = await db.fetchall(
            "SELECT id, floor_id FROM rooms WHERE place_id = 'home' AND floor_id NOT IN ('1f', '2f')"
        )
        assert orphan_rows == [], f"Unexpected orphan rooms: {[dict(r) for r in orphan_rows]}"

        # 4. Reverse validation guards -> all status_code == 400
        for bad_floors, expected_code in [
            ([], "ERR_INVALID_FLOORS"),
            ([{"id": "../evil!", "name": "非法层"}], "ERR_INVALID_FLOOR"),
            ([{"id": "1f", "name": "一楼"}, {"id": "1F", "name": "重复层"}], "ERR_INVALID_FLOORS"),
        ]:
            with pytest.raises(AppError) as err:
                await svc.update_place_floors("home", bad_floors)
            assert err.value.status_code == 400
            assert err.value.code == expected_code

        for bad_fid in ("9f", "bad floor!", "../1f"):
            with pytest.raises(AppError) as err_create:
                await svc.create_room(place_id="home", floor_id=bad_fid, name="非法楼层房")
            assert err_create.value.status_code == 400
            assert err_create.value.code == "ERR_INVALID_FLOOR"

            with pytest.raises(AppError) as err_update:
                await svc.update_room("home_living", {"floor_id": bad_fid})
            assert err_update.value.status_code == 400
            assert err_update.value.code == "ERR_INVALID_FLOOR"
    finally:
        await db.close()


@_SKIP_WITHOUT_FASTAPI
def test_t3_http_floor_crud_anti_orphan_validation_and_auth(tmp_path: Path) -> None:
    app, settings = _build_floorplan_test_app(tmp_path)
    with TestClient(app) as client:
        # 1. Unauthenticated write & asset calls MUST return HTTP 401
        unauth_checks = [
            client.put(
                "/api/places/home/floors",
                json={"floors": [{"id": "1f", "name": "一楼"}]},
            ),
            client.post(
                "/api/rooms",
                json={"place_id": "home", "floor_id": "1f", "name": "未登录房"},
            ),
            client.put(
                "/api/rooms/home_living",
                json={"room_x": 30.0, "room_y": 40.0, "floor_id": "1f"},
            ),
            client.post(
                "/api/map/assets",
                files={"file": ("unauth.png", _make_png(), "image/png")},
                data={"role": "place_floorplan", "target_id": "home", "floor_id": "1f"},
            ),
            client.post(
                "/api/map/assets/from-gallery",
                json={
                    "generated_image_id": "gen_unauth01",
                    "role": "place_floorplan",
                    "target_id": "home",
                    "floor_id": "1f",
                },
            ),
            client.delete("/api/map/assets/floorplan/home/2f"),
            client.post("/api/map/assets/floorplan/home/2f/restore-preset"),
            client.get("/api/map/assets/floorplan_home_1f.jpg"),
        ]
        for resp in unauth_checks:
            assert resp.status_code == 401, (
                f"Expected 401 for unauthenticated {resp.request.method} {resp.request.url.path}, "
                f"got {resp.status_code}"
            )

        headers = _login(client)

        # 2. PUT /api/places/home/floors adds 3f (阁楼)
        add_resp = client.put(
            "/api/places/home/floors",
            json={
                "floors": [
                    {"id": "1f", "name": "一楼 · 公共区", "sort_order": 1},
                    {"id": "2f", "name": "二楼 · 卧室区", "sort_order": 2},
                    {"id": "3f", "name": "阁楼", "sort_order": 3},
                ]
            },
            headers=headers,
        )
        assert add_resp.status_code == 200
        add_body = add_resp.json()
        assert add_body["place_id"] == "home"
        assert [f["id"] for f in add_body["floors"]] == ["1f", "2f", "3f"]
        assert add_body["floors"][2]["name"] == "阁楼"

        # 3. POST /api/rooms creates room on 3f
        create_resp = client.post(
            "/api/rooms",
            json={
                "id": "home_attic",
                "place_id": "home",
                "floor_id": "3f",
                "name": "阁楼画室",
                "room_x": 44.0,
                "room_y": 56.0,
            },
            headers=headers,
        )
        assert create_resp.status_code == 201
        created = create_resp.json()
        assert created["id"] == "home_attic"
        assert created["floor_id"] == "3f"
        assert (created["room_x"], created["room_y"]) == (44.0, 56.0)

        # 4. PUT /api/rooms/{id} updates room_x, room_y, floor_id and persists
        upd_1 = client.put(
            "/api/rooms/home_attic",
            json={"room_x": 61.5, "room_y": 39.5, "floor_id": "2f"},
            headers=headers,
        )
        assert upd_1.status_code == 200
        assert upd_1.json()["floor_id"] == "2f"
        assert (upd_1.json()["room_x"], upd_1.json()["room_y"]) == (61.5, 39.5)

        detail_1 = client.get("/api/map/places/home", headers=headers).json()
        attic_1 = next(r for r in detail_1["rooms"] if r["id"] == "home_attic")
        assert (attic_1["floor_id"], attic_1["room_x"], attic_1["room_y"]) == ("2f", 61.5, 39.5)

        # Move back to 3f & attach custom 3f floorplan before deleting 3f
        upd_2 = client.put(
            "/api/rooms/home_attic",
            json={"room_x": 67.0, "room_y": 43.0, "floor_id": "3f"},
            headers=headers,
        )
        assert upd_2.status_code == 200
        assert upd_2.json()["floor_id"] == "3f"

        up_3f = client.post(
            "/api/map/assets",
            files={"file": ("attic.png", _make_png((111, 122, 133)), "image/png")},
            data={"role": "place_floorplan", "target_id": "home", "floor_id": "3f"},
            headers=headers,
        )
        assert up_3f.status_code == 200
        assert (settings.map_assets_dir / "floorplan_home_3f.png").is_file()

        # 5. Delete 3f -> home_attic auto-migrates to 1f (0 orphan rooms) & 3f custom asset cleaned
        del_3f = client.put(
            "/api/places/home/floors",
            json={
                "floors": [
                    {"id": "1f", "name": "一楼 · 公共区", "sort_order": 1},
                    {"id": "2f", "name": "二楼 · 卧室区", "sort_order": 2},
                ]
            },
            headers=headers,
        )
        assert del_3f.status_code == 200
        assert [f["id"] for f in del_3f.json()["floors"]] == ["1f", "2f"]
        assert not (settings.map_assets_dir / "floorplan_home_3f.png").exists()

        detail_after = client.get("/api/map/places/home", headers=headers).json()
        valid_fids = {f["id"] for f in detail_after["place"]["floors"]}
        assert valid_fids == {"1f", "2f"}
        for r in detail_after["rooms"]:
            assert r["floor_id"] in valid_fids, f"Orphan room detected: {r}"
        attic_after = next(r for r in detail_after["rooms"] if r["id"] == "home_attic")
        assert (attic_after["floor_id"], attic_after["room_x"], attic_after["room_y"]) == (
            "1f",
            67.0,
            43.0,
        )

        # Double-check persisted DB rows directly (not only API fallback) -> 0 orphan rows in SQLite
        container: AppContainer = app.state.container

        async def _count_orphans() -> int:
            rows = await container.db.fetchall(
                "SELECT id FROM rooms WHERE place_id = 'home' AND floor_id NOT IN ('1f', '2f')"
            )
            return len(rows)

        assert client.portal is not None
        assert client.portal.call(_count_orphans) == 0

        # 6. Validation guards -> HTTP 400 for empty floors, invalid floor_id, nonexistent floor_id
        empty_floors = client.put(
            "/api/places/home/floors",
            json={"floors": []},
            headers=headers,
        )
        assert empty_floors.status_code == 400

        invalid_fid_floors = client.put(
            "/api/places/home/floors",
            json={"floors": [{"id": "../bad!", "name": "非法楼层"}]},
            headers=headers,
        )
        assert invalid_fid_floors.status_code == 400

        dup_fid_floors = client.put(
            "/api/places/home/floors",
            json={
                "floors": [
                    {"id": "1f", "name": "一楼"},
                    {"id": "1F", "name": "重复一楼"},
                ]
            },
            headers=headers,
        )
        assert dup_fid_floors.status_code == 400

        bad_create_nonexistent = client.post(
            "/api/rooms",
            json={"place_id": "home", "floor_id": "9f", "name": "不存在层房"},
            headers=headers,
        )
        assert bad_create_nonexistent.status_code == 400

        bad_create_format = client.post(
            "/api/rooms",
            json={"place_id": "home", "floor_id": "bad/floor!", "name": "非法格式层房"},
            headers=headers,
        )
        assert bad_create_format.status_code == 400

        bad_update_nonexistent = client.put(
            "/api/rooms/home_living",
            json={"floor_id": "9f"},
            headers=headers,
        )
        assert bad_update_nonexistent.status_code == 400

        bad_update_format = client.put(
            "/api/rooms/home_living",
            json={"floor_id": "../1f"},
            headers=headers,
        )
        assert bad_update_format.status_code == 400
