from __future__ import annotations

import asyncio
import struct
import zlib
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

import pytest

from app.config import AppError, Settings
from app.db.crypto import SecretManager
from app.db.database import Database, utc_now_iso
from app.db.migrations import run_migrations
from app.world.wardrobe_store import (
    build_compact_wardrobe_catalog,
    build_planner_wardrobe_brief,
    create_wardrobe_item,
    wear_outfit,
)

try:
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse
    from fastapi.testclient import TestClient

    from app.api import auth as auth_api
    from app.api import characters as characters_api
    from app.api import wardrobe as wardrobe_api
    from app.auth.service import AuthService
    from app.runtime import AppContainer
    from app.world.character_assets import character_assets_dir
    from app.world.wardrobe_service import WardrobeService

    _HAS_FASTAPI = True
except ImportError:  # pragma: no cover
    _HAS_FASTAPI = False

_SKIP_WITHOUT_FASTAPI = pytest.mark.skipif(not _HAS_FASTAPI, reason="fastapi not installed")
_TEST_PASSWORD = "wardrobe-avatar-regression-test-password"


def _make_png(rgb: tuple[int, int, int]) -> bytes:
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", 4, 4, 8, 2, 0, 0, 0)
    row = bytes([0]) + bytes(rgb) * 4
    raw = row * 4
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


class _ImageGenStub:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings


def _build_app(tmp_path: Path) -> tuple[Any, Settings]:
    cfg = Settings(data_dir=tmp_path / "data", admin_password=_TEST_PASSWORD)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        cfg.ensure_data_dirs()
        db = Database(cfg.db_path)
        await db.connect()
        await run_migrations(db)
        secrets = SecretManager(cfg.secret_path)
        auth_service = AuthService(db=db, settings=cfg)
        await auth_service.ensure_password_initialized()
        image_gen = _ImageGenStub(cfg)
        wardrobe_service = WardrobeService(db=db, settings=cfg, llm_client=None, ws_hub=None, image_gen_service=image_gen)
        app.state.image_gen_service = image_gen
        app.state.container = AppContainer(
            settings=cfg,
            db=db,
            secrets=secrets,
            auth_service=auth_service,
            llm_client=None,
            ws_hub=None,
            wardrobe_service=wardrobe_service,
            image_gen_service=image_gen,
        )
        try:
            yield
        finally:
            await db.close()

    app = FastAPI(lifespan=lifespan)

    @app.exception_handler(AppError)
    async def handle_app_error(_request: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content=exc.to_dict())

    app.include_router(auth_api.router)
    app.include_router(characters_api.router)
    app.include_router(wardrobe_api.router)
    return app, cfg


def _auth_headers(client: Any) -> dict[str, str]:
    response = client.post("/api/auth/login", json={"password": _TEST_PASSWORD, "device_name": "regression-test", "issue_token": True})
    assert response.status_code == 200, response.text
    client.cookies.clear()
    return {"Authorization": f"Bearer {response.json()['token']}"}


def test_wardrobe_catalog_rotates_beyond_first_sixteen(tmp_path: Path) -> None:
    async def scenario() -> None:
        cfg = Settings(data_dir=tmp_path / "wardrobe-data", admin_password=_TEST_PASSWORD)
        cfg.ensure_data_dirs()
        db = Database(cfg.db_path)
        await db.connect()
        try:
            await run_migrations(db)
            now = utc_now_iso()
            await db.execute_write(
                "INSERT INTO characters (id, name, persona_text, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                ("test_character", "Test Character", "", now, now),
            )
            items = []
            for index in range(1, 37):
                items.append(await create_wardrobe_item(
                    db,
                    "test_character",
                    name=f"Outfit {index:02d}",
                    description=f"Test outfit {index:02d}",
                    is_favorite=(index == 36),
                ))

            for _ in range(3):
                for item in items[:16]:
                    await wear_outfit(
                        db,
                        "test_character",
                        wardrobe_item_id=item["id"],
                        local_date="2026-12-12",
                    )

            _brief, planner_items = await build_planner_wardrobe_brief(
                db, "test_character", "2026-12-12", limit=32
            )
            planner_ids = [item["id"] for item in planner_items]
            assert len(planner_ids) == 32
            assert all(item["id"] in planner_ids for item in items[16:])
            assert planner_ids[0] == items[35]["id"]  # favorites remain protected

            catalog = await build_compact_wardrobe_catalog(db, "test_character", limit=24)
            catalog_ids = [line.split("]", 1)[0][3:] for line in catalog.splitlines() if line.startswith("- [")]
            assert len(catalog_ids) == 24
            assert catalog_ids[0] == items[15]["id"]  # the currently worn outfit leads
            assert items[35]["id"] in catalog_ids  # favorites remain in the compact pool
            assert all(item["id"] in catalog_ids for item in items[16:36])
        finally:
            await db.close()

    asyncio.run(scenario())


@_SKIP_WITHOUT_FASTAPI
def test_reference_replacement_preserves_avatar_asset_until_avatar_changes(tmp_path: Path) -> None:
    app, cfg = _build_app(tmp_path)
    pngs = [_make_png((130 + i * 20, 150, 190)) for i in range(3)]

    with TestClient(app) as client:
        headers = _auth_headers(client)
        created = client.post(
            "/api/characters",
            headers=headers,
            json={"id": "test_character", "name": "Test Character", "persona_text": "Test persona"},
        )
        assert created.status_code == 201, created.text

        first = client.post(
            "/api/characters/test_character/reference-image",
            headers=headers,
            files={"file": ("ref1.png", pngs[0], "image/png")},
            data={"set_as_avatar": "true"},
        )
        assert first.status_code == 200, first.text
        asset_1 = first.json()["ref_image_asset_id"]
        assert first.json()["avatar_url"].startswith(f"/api/characters/assets/{asset_1}")

        second = client.post(
            "/api/characters/test_character/reference-image",
            headers=headers,
            files={"file": ("ref2.png", pngs[1], "image/png")},
            data={"set_as_avatar": "false"},
        )
        assert second.status_code == 200, second.text
        asset_2 = second.json()["ref_image_asset_id"]
        assert asset_2 != asset_1
        assert second.json()["avatar_url"] == first.json()["avatar_url"]
        assert second.json()["ref_image_asset_id"] == asset_2
        assert client.get(f"/api/characters/assets/{asset_1}", headers=headers).status_code == 200
        assert (character_assets_dir(cfg) / f"{asset_1}.png").is_file()

        third = client.post(
            "/api/characters/test_character/reference-image",
            headers=headers,
            files={"file": ("ref3.png", pngs[2], "image/png")},
            data={"set_as_avatar": "true"},
        )
        assert third.status_code == 200, third.text
        asset_3 = third.json()["ref_image_asset_id"]
        assert asset_3 not in {asset_1, asset_2}
        assert third.json()["avatar_url"].startswith(f"/api/characters/assets/{asset_3}")
        assert client.get(f"/api/characters/assets/{asset_1}", headers=headers).status_code == 404
        assert not (character_assets_dir(cfg) / f"{asset_1}.png").exists()
