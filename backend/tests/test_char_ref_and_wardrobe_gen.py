"""Unit & integration tests for Character Reference Images (Item 3), Appearance Tags,
Wardrobe Item AI Reference Image Generation (Item 5A: NAI / GPT-Image), and Daily Outfit Preview.

- Direct async tests exercise real v4 SQLite migrations, real ``character_assets.py``,
  real ``WardrobeService``, and real ``ImageGenService`` (plus ``[STUB]`` providers/LLM).
- Full FastAPI HTTP endpoint E2E tests cover auth, ETag/304, multipart + JSON uploads,
  avatar sync, GC, channel selection, 400 unconfigured errors, and WS broadcasts.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import secrets
import struct
import zipfile
import zlib
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

import httpx
import pytest

from app.config import AppError, Settings
from app.db.crypto import SecretManager
from app.db.database import Database, utc_now_iso
from app.db.migrations import run_migrations
from app.image_gen.service import ImageGenService
from app.llm.client import LLMResult
from app.world.character_assets import (
    build_character_asset_url,
    character_assets_dir,
    etag_matches,
    extract_appearance_tags_from_image,
    format_http_etag,
    gc_unreferenced_character_assets,
    load_character_asset,
    save_character_asset,
)
from app.world.wardrobe_service import WardrobeService
from app.world.wardrobe_store import create_wardrobe_item, get_current_outfit, update_town_weather, wear_outfit

try:
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse
    from fastapi.testclient import TestClient

    from app.api import auth as auth_api
    from app.api import characters as characters_api
    from app.api import wardrobe as wardrobe_api
    from app.auth.service import AuthService
    from app.runtime import AppContainer

    _HAS_FASTAPI = True
except ImportError:  # pragma: no cover - allows non-HTTP tests on minimal local Python
    _HAS_FASTAPI = False

_SKIP_WITHOUT_FASTAPI = pytest.mark.skipif(not _HAS_FASTAPI, reason="fastapi not installed in local environment")

TEST_PASSWORD = "CharRefWardrobe!2026"


# ---------------------------------------------------------------------------
# Deterministic PNG & [STUB] Test Doubles
# ---------------------------------------------------------------------------


def _make_png(width: int = 8, height: int = 8, rgb: tuple[int, int, int] = (140, 175, 210)) -> bytes:
    """Build a valid minimal RGB PNG image."""

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    row = bytes([0]) + bytes(rgb) * width
    idat = zlib.compress(row * height, level=0)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


class RecordingWSHub:
    """In-memory WebSocket hub recording broadcast events in order."""

    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    async def broadcast(self, event_type: str, payload: dict[str, Any]) -> None:
        self.events.append((event_type, dict(payload)))


class StubLLMClient:
    """[STUB] Deterministic async LLM client recording all complete() calls."""

    def __init__(self, responses: list[Any] | None = None) -> None:
        self._responses = list(responses or [])
        self.calls: list[dict[str, Any]] = []

    async def complete(
        self,
        *,
        purpose: str,
        system_prompt: str,
        messages: list[dict[str, Any]],
        manifest: dict[str, Any] | Any = None,
        character_id: str | None = None,
        params: dict[str, Any] | None = None,
    ) -> LLMResult:
        self.calls.append(
            {
                "purpose": purpose,
                "system_prompt": system_prompt,
                "messages": messages,
                "manifest": manifest,
                "character_id": character_id,
                "params": params,
            }
        )
        if not self._responses:
            raise AppError("ERR_MODEL_ROUTE_UNCONFIGURED", "stub route unconfigured", status_code=400)
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        content = nxt if isinstance(nxt, str) else json.dumps(nxt, ensure_ascii=False)
        return LLMResult(
            content=content,
            thought_content="",
            raw_reasoning="",
            trace_id=f"stub_trace_{len(self.calls)}",
            provider_id="stub_provider",
            model_id=f"stub-{purpose}",
            latency_ms=4,
        )


class StubImageGenService:
    """[STUB] Fake ImageGenService recording generate_image() args and writing PNGs to generated-images/."""

    def __init__(
        self,
        settings: Settings,
        *,
        active_backend: str = "sta1n",
        unconfigured_backends: set[str] | None = None,
        png_rgb: tuple[int, int, int] = (204, 152, 118),
    ) -> None:
        self.settings = settings
        self.active_backend = active_backend
        self.unconfigured_backends = set(unconfigured_backends or set())
        self.png_bytes = _make_png(16, 20, rgb=png_rgb)
        self.calls: list[dict[str, Any]] = []
        self._assets: dict[str, tuple[bytes, str]] = {}

    def seed_generated_image(self, asset_id: str, raw_bytes: bytes, mime: str = "image/png") -> str:
        ext = "jpg" if "jpeg" in mime else ("webp" if "webp" in mime else "png")
        gen_dir = self.settings.generated_images_dir
        gen_dir.mkdir(parents=True, exist_ok=True)
        (gen_dir / f"{asset_id}.{ext}").write_bytes(raw_bytes)
        self._assets[asset_id] = (raw_bytes, mime)
        return asset_id

    async def generate_image(
        self,
        prompt: Any = None,
        *,
        request: Any = None,
        backend: str | None = None,
        backend_override: str | None = None,
        negative_prompt: str | None = None,
        overrides: dict[str, Any] | None = None,
        character_id: str | None = None,
        message_id: int | None = None,
        kind: str | None = None,
        reference_images: list[tuple[bytes, str]] | None = None,
        allow_when_disabled: bool = False,
        pinned: bool = False,
        transport: Any = None,
    ) -> dict[str, Any]:
        _ = (request, overrides, message_id, pinned, transport)
        prompt_str = prompt if isinstance(prompt, str) else getattr(prompt, "prompt", "")
        effective = backend_override or backend or self.active_backend
        self.calls.append(
            {
                "prompt": prompt_str,
                "backend_override": backend_override,
                "effective_backend": effective,
                "negative_prompt": negative_prompt,
                "character_id": character_id,
                "kind": kind,
                "reference_images": list(reference_images or []),
                "allow_when_disabled": allow_when_disabled,
            }
        )
        if effective in self.unconfigured_backends:
            label = {"gpt_image": "GPT Image", "nai_native": "NAI 原生", "sta1n": "sta1n"}.get(effective, effective)
            raise AppError(
                "ERR_IMAGE_GEN_NOT_CONFIGURED",
                f"{label} 渠道尚未配置 API Key，请先在「模型与设置 → 生图引擎」配置后再试",
                status_code=400,
                detail={"backend": effective},
            )

        asset_id = f"gen_{secrets.token_hex(8)}"
        self.seed_generated_image(asset_id, self.png_bytes, "image/png")
        return {
            "ok": True,
            "asset_id": asset_id,
            "asset_url": f"/api/image-gen/assets/{asset_id}",
            "file_ext": "png",
            "mime_type": "image/png",
            "kind": kind or "unknown",
            "backend": effective,
            "model": "stub-model",
            "final_prompt": prompt_str,
            "negative_prompt": negative_prompt or "",
            "seed": 42,
            "elapsed_ms": 12,
            "images": [
                {
                    "asset_id": asset_id,
                    "url": f"/api/image-gen/assets/{asset_id}",
                    "etag": 'W/"stubetag"',
                    "width": 16,
                    "height": 20,
                    "mime_type": "image/png",
                    "file_ext": "png",
                    "bytes": len(self.png_bytes),
                }
            ],
        }

    async def read_asset_bytes(self, asset_id: str) -> tuple[bytes, str] | None:
        return self._assets.get(asset_id)


async def _seed_character_in_db(
    db: Database,
    *,
    char_id: str = "char_baitao",
    name: str = "白桃",
    persona_text: str = "银发红瞳的温柔猫娘",
    appearance_tags: str = "",
    ref_image_asset_id: str | None = None,
    ref_image_etag: str | None = None,
) -> None:
    now = utc_now_iso()
    async with db.write_transaction() as conn:
        await conn.execute(
            """
            INSERT INTO characters (
              id, name, aliases_json, avatar_url, ref_image_asset_id, ref_image_etag,
              appearance_tags, short_bio, persona_text, default_routine_json,
              tts_provider, tts_voice_id, tts_config_json, sort_order, enabled, created_at, updated_at
            )
            VALUES (?, ?, '[]', NULL, ?, ?, ?, '', ?, '{}', 'fish_audio', NULL, '{}', 0, 1, ?, ?)
            """,
            (char_id, name, ref_image_asset_id, ref_image_etag, appearance_tags, persona_text, now, now),
        )
        await conn.execute(
            """
            INSERT INTO character_states (character_id, room_id, activity_text, activity_basis, mood_updated_at, updated_at)
            VALUES (?, 'home_living', '', 'planned', ?, ?)
            """,
            (char_id, now, now),
        )


# ---------------------------------------------------------------------------
# 1. Direct Async Service & Storage Tests (Real SQLite v4 + Real ImageGenService)
# ---------------------------------------------------------------------------


def test_character_assets_storage_magic_etag_gc_and_vision_extraction(tmp_path: Path) -> None:
    """Real storage/GC + [STUB] LLM vision extraction (including non-blocking failure fallback)."""

    async def _run() -> None:
        cfg = Settings(data_dir=tmp_path / "data")
        cfg.ensure_data_dirs()
        db = Database(cfg.db_path)
        await db.connect()
        try:
            await run_migrations(db)

            png1 = _make_png(10, 12, rgb=(10, 13, 10))
            png2 = _make_png(10, 12, rgb=(190, 120, 90))
            s1 = save_character_asset(cfg, png1, "ref1.png")
            s2 = save_character_asset(cfg, png2, "ref2.png")
            assert s1["asset_id"].startswith("ca_") and len(s1["asset_id"]) == 19
            assert len(s1["etag"]) == 24
            assert s1["url"] == build_character_asset_url(s1["asset_id"], s1["etag"])
            assert s1["url"] == f"/api/characters/assets/{s1['asset_id']}?v={s1['etag']}"

            raw1, mime1, etag1 = load_character_asset(cfg, s1["asset_id"])
            assert raw1 == png1 and mime1 == "image/png" and etag1 == s1["etag"]
            assert etag_matches(format_http_etag(etag1), format_http_etag(etag1))

            # Reject empty, corrupted, and unsupported GIF magic bytes
            for bad in (b"", b"not-image-bytes", b"GIF89a\x01\x00\x01\x00"):
                with pytest.raises(AppError) as exc_info:
                    save_character_asset(cfg, bad, "bad.bin")
                assert exc_info.value.status_code == 400

            # Path traversal blocked cleanly
            with pytest.raises(AppError) as trav_exc:
                load_character_asset(cfg, "../app.secret")
            assert trav_exc.value.status_code == 404

            # Reference only s1 in DB -> GC deletes s2 and keeps s1
            await _seed_character_in_db(
                db,
                char_id="char_baitao",
                ref_image_asset_id=s1["asset_id"],
                ref_image_etag=s1["etag"],
            )
            deleted = await gc_unreferenced_character_assets(db, cfg)
            assert deleted == [s2["asset_id"]]
            assert (character_assets_dir(cfg) / f"{s1['asset_id']}.png").is_file()
            assert not (character_assets_dir(cfg) / f"{s2['asset_id']}.png").exists()

            # Vision extraction via [STUB] LLM: strips boilerplate/Chinese & never raises on failure
            stub_llm = StubLLMClient(
                responses=[
                    {"appearance_tags": "best quality, 1girl, long silver hair, 红瞳, red eyes, white cat ears"},
                    RuntimeError("schedule_revisor failed"),
                    RuntimeError("chat_main also failed"),
                ]
            )
            tags = await extract_appearance_tags_from_image(
                png1,
                "image/png",
                character_name="白桃",
                persona_text="银发红瞳猫娘",
                llm_client=stub_llm,
                conn=db,
            )
            assert tags == "long silver hair, red eyes, white cat ears"

            failed_tags = await extract_appearance_tags_from_image(
                png1,
                "image/png",
                character_name="白桃",
                persona_text="银发红瞳猫娘",
                llm_client=stub_llm,
                conn=db,
            )
            assert failed_tags == ""
        finally:
            await db.close()

    asyncio.run(_run())


def test_wardrobe_service_item_ref_daily_preview_and_real_unconfigured_400(tmp_path: Path) -> None:
    """[STUB ImageGen + Real ImageGenService] Direct async verification of item_display, daily_outfit, and 400 fail-closed."""

    async def _run() -> None:
        cfg = Settings(data_dir=tmp_path / "data")
        cfg.ensure_data_dirs()
        db = Database(cfg.db_path)
        await db.connect()
        try:
            await run_migrations(db)
            ws_hub = RecordingWSHub()
            stub_img = StubImageGenService(cfg, active_backend="sta1n")
            svc = WardrobeService(db=db, settings=cfg, llm_client=None, ws_hub=ws_hub, image_gen_service=stub_img)

            # Seed character with ref image & permanent appearance tags
            ref_png = _make_png(12, 16, rgb=(230, 210, 225))
            ref_saved = save_character_asset(cfg, ref_png, "baitao_ref.png")
            await _seed_character_in_db(
                db,
                char_id="char_baitao",
                appearance_tags="long silver hair, crimson eyes, white cat ears",
                ref_image_asset_id=ref_saved["asset_id"],
                ref_image_etag=ref_saved["etag"],
            )

            # Create item with empty visual_tags and wear it today
            item = await create_wardrobe_item(
                db,
                "char_baitao",
                name="米白针织开衫配格子百褶裙",
                category="outdoor",
                description="温柔米白针织开衫内搭衬衫，配灰色格子百褶裙与乐福鞋。",
                visual_tags="",
            )
            await wear_outfit(db, "char_baitao", wardrobe_item_id=item["id"])
            await update_town_weather(db, "晴朗微风 22°C")
            ws_hub.events.clear()

            # 1) Generate item_display via gpt_image (explicit style="item_display"; non-accessory defaults to character_tryon)
            res_gpt = await svc.generate_item_reference_image(
                item["id"],
                backend_override="gpt_image",
                style="item_display",
            )
            assert res_gpt["backend_used"] == "gpt_image"
            assert "no humans" in res_gpt["prompt_used"].lower()
            assert "flat lay clothing photography" in res_gpt["prompt_used"].lower()
            assert stub_img.calls[-1]["backend_override"] == "gpt_image"
            assert stub_img.calls[-1]["kind"] == "wardrobe_ref"
            assert "mannequin head" in (stub_img.calls[-1]["negative_prompt"] or "").lower()
            wa_id_1 = res_gpt["item"]["image_asset_id"]
            assert wa_id_1 and wa_id_1.startswith("wa_")
            assert (cfg.wardrobe_assets_dir / f"{wa_id_1}.png").is_file()

            # Verify current_outfit_json was refreshed & WS broadcast both wardrobe.updated & outfit.updated
            cur_after_item = await get_current_outfit(db, "char_baitao")
            assert cur_after_item is not None and cur_after_item["image_asset_id"] == wa_id_1
            ev_names = [e[0] for e in ws_hub.events]
            assert "wardrobe.updated" in ev_names and "outfit.updated" in ev_names

            # 2) Generate daily_outfit preview via nai_native -> passes character reference_images & preserves wardrobe_item_id
            ws_hub.events.clear()
            res_prev = await svc.generate_outfit_preview("char_baitao", backend_override="nai_native")
            assert res_prev["backend_used"] == "nai_native"
            assert res_prev["current_outfit"]["wardrobe_item_id"] == item["id"]
            assert res_prev["current_outfit"]["image_asset_id"].startswith("wa_")
            assert "long silver hair" in res_prev["prompt_used"]
            assert "sunlight" in res_prev["prompt_used"].lower()
            assert stub_img.calls[-1]["kind"] == "daily_outfit"
            assert stub_img.calls[-1]["backend_override"] == "nai_native"
            assert stub_img.calls[-1]["reference_images"] == [(ref_png, "image/png")]
            assert any(e[0] == "outfit.updated" for e in ws_hub.events)

            # 3) Real ImageGenService with unconfigured gpt_image key -> HTTP 400 + clear Chinese message
            real_img = ImageGenService(db=db, settings=cfg, secrets=SecretManager(cfg.secret_path))
            with pytest.raises(AppError) as err_gpt:
                await svc.generate_item_reference_image(
                    item["id"],
                    backend_override="gpt_image",
                    image_gen_service=real_img,
                )
            assert err_gpt.value.status_code == 400
            assert "GPT Image" in err_gpt.value.message
            assert "API Key" in err_gpt.value.message

            with pytest.raises(AppError) as err_nai:
                await svc.generate_outfit_preview(
                    "char_baitao",
                    backend_override="nai_native",
                    image_gen_service=real_img,
                )
            assert err_nai.value.status_code == 400
            assert "NAI" in err_nai.value.message
        finally:
            await db.close()

    asyncio.run(_run())


def test_real_image_gen_service_cross_worker_integration(tmp_path: Path) -> None:
    """[STUB HTTP] End-to-end cross-worker test: real v4 DB + real ImageGenService + real WardrobeService."""

    async def _run() -> None:
        cfg = Settings(data_dir=tmp_path / "data")
        cfg.ensure_data_dirs()
        db = Database(cfg.db_path)
        await db.connect()
        try:
            await run_migrations(db)
            secrets_mgr = SecretManager(cfg.secret_path)
            ws_hub = RecordingWSHub()

            gen_png = _make_png(16, 20, rgb=(110, 160, 220))
            recorded_requests: list[tuple[str, dict[str, Any]]] = []

            def _make_zip_bytes(img_bytes: bytes) -> bytes:
                buf = io.BytesIO()
                with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                    zf.writestr("image_0.png", img_bytes)
                return buf.getvalue()

            def _handler(request: httpx.Request) -> httpx.Response:
                body = json.loads(request.content.decode("utf-8"))
                recorded_requests.append((str(request.url), body))
                if "/images/generations" in request.url.path:
                    return httpx.Response(200, json={"data": [{"b64_json": base64.b64encode(gen_png).decode("ascii")}]})
                if "/ai/generate-image" in request.url.path:
                    return httpx.Response(200, content=_make_zip_bytes(gen_png), headers={"Content-Type": "application/zip"})
                return httpx.Response(404, json={"error": f"unexpected {request.url}"})

            real_img = ImageGenService(
                db=db,
                settings=cfg,
                secrets=secrets_mgr,
                transport=httpx.MockTransport(_handler),
            )
            await real_img.update_config(
                {
                    "enabled": False,  # Manual ref/preview buttons must still work via configured channel!
                    "gpt_image": {"api_key": "sk-stub-gpt-key", "base_url": "https://api.openai.com"},
                    "nai_native": {"api_key": "pst-stub-nai-key", "base_url": "https://image.novelai.net"},
                }
            )

            svc = WardrobeService(db=db, settings=cfg, llm_client=None, ws_hub=ws_hub, image_gen_service=real_img)
            ref_png = _make_png(12, 16, rgb=(240, 210, 215))
            ref_saved = save_character_asset(cfg, ref_png, "ref.png")
            await _seed_character_in_db(
                db,
                char_id="char_baitao",
                appearance_tags="long silver hair, red eyes",
                ref_image_asset_id=ref_saved["asset_id"],
                ref_image_etag=ref_saved["etag"],
            )
            item = await create_wardrobe_item(
                db,
                "char_baitao",
                name="白色连衣裙",
                category="outdoor",
                description="纯白泡泡袖连衣裙。",
                visual_tags="white puff sleeve sundress",
            )
            await wear_outfit(db, "char_baitao", wardrobe_item_id=item["id"])

            # 1) Wardrobe item ref via REAL ImageGenService gpt_image -> stored in generated_images(kind='wardrobe_ref') AND wardrobe-assets/
            res_item = await svc.generate_item_reference_image(item["id"], backend_override="gpt_image")
            assert res_item["backend_used"] == "gpt_image"
            assert res_item["generated_image_id"].startswith("gen_")
            row_item = await db.fetchone("SELECT kind, backend_type FROM generated_images WHERE id = ?", (res_item["generated_image_id"],))
            assert row_item is not None and row_item["kind"] == "wardrobe_ref" and row_item["backend_type"] == "gpt_image"

            # 2) Daily outfit preview via REAL ImageGenService nai_native -> injects director_reference_images!
            res_prev = await svc.generate_outfit_preview("char_baitao", backend_override="nai_native")
            assert res_prev["backend_used"] == "nai_native"
            row_prev = await db.fetchone("SELECT kind, backend_type FROM generated_images WHERE id = ?", (res_prev["generated_image_id"],))
            assert row_prev is not None and row_prev["kind"] == "daily_outfit" and row_prev["backend_type"] == "nai_native"
            nai_payload = recorded_requests[-1][1]
            assert "director_reference_images" in nai_payload.get("parameters", {})
            assert len(nai_payload["parameters"]["director_reference_images"]) == 1
        finally:
            await db.close()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 2. Full FastAPI HTTP Endpoint E2E Tests
# ---------------------------------------------------------------------------


def _build_test_app(
    tmp_path: Path,
    *,
    llm_client: Any = None,
    use_real_image_gen: bool = False,
    stub_image_gen_kwargs: dict[str, Any] | None = None,
) -> tuple[Any, Settings, RecordingWSHub]:
    cfg = Settings(data_dir=tmp_path / "data", admin_password=TEST_PASSWORD)
    ws_hub = RecordingWSHub()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        cfg.ensure_data_dirs()
        db = Database(cfg.db_path)
        await db.connect()
        await run_migrations(db)

        secrets_mgr = SecretManager(cfg.secret_path)
        auth_service = AuthService(db=db, settings=cfg)
        await auth_service.ensure_password_initialized()

        if use_real_image_gen:
            img_svc: Any = ImageGenService(db=db, settings=cfg, secrets=secrets_mgr)
        else:
            img_svc = StubImageGenService(cfg, **(stub_image_gen_kwargs or {}))

        wardrobe_service = WardrobeService(
            db=db,
            settings=cfg,
            llm_client=llm_client,
            ws_hub=ws_hub,
            image_gen_service=img_svc,
        )
        app.state.image_gen_service = img_svc
        app.state.container = AppContainer(
            settings=cfg,
            db=db,
            secrets=secrets_mgr,
            auth_service=auth_service,
            llm_client=llm_client,
            ws_hub=ws_hub,
            wardrobe_service=wardrobe_service,
            image_gen_service=img_svc,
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
    app.include_router(wardrobe_api.router)
    return app, cfg, ws_hub


def _login_headers(client: Any) -> dict[str, str]:
    resp = client.post(
        "/api/auth/login",
        json={"password": TEST_PASSWORD, "device_name": "pytest-char-ref", "issue_token": True},
    )
    assert resp.status_code == 200, resp.text
    client.cookies.clear()
    return {"Authorization": f"Bearer {resp.json()['token']}"}


def _create_character(
    client: Any,
    headers: dict[str, str],
    *,
    char_id: str = "char_baitao",
    name: str = "白桃",
    persona_text: str = "  银发红瞳的温柔猫娘，保留首尾空白与换行\n第二行原文  ",
    appearance_tags: str = "",
) -> dict[str, Any]:
    resp = client.post(
        "/api/characters",
        headers=headers,
        json={"id": char_id, "name": name, "persona_text": persona_text, "appearance_tags": appearance_tags},
    )
    assert resp.status_code == 201, resp.text
    return resp.json()


@_SKIP_WITHOUT_FASTAPI
def test_character_ref_upload_auth_etag_avatar_extract_and_delete_gc(tmp_path: Path) -> None:
    """[STUB LLM] Full HTTP E2E: multipart upload, JSON pick, auth/ETag/304, extract_tags, avatar sync, and GC."""
    stub_llm = StubLLMClient(
        responses=[
            {"appearance_tags": "long silver hair, red eyes, white cat ears, slender build"},
            RuntimeError("vision backend temporarily unavailable"),
        ]
    )
    app, cfg, _ws = _build_test_app(tmp_path, llm_client=stub_llm)
    png_1 = _make_png(12, 16, rgb=(220, 210, 240))
    png_2 = _make_png(12, 16, rgb=(180, 230, 190))

    with TestClient(app) as client:
        headers = _login_headers(client)
        raw_persona = "  \n保留原样的角色人设文本  \n"
        created = _create_character(client, headers, persona_text=raw_persona)
        assert created["ref_image_asset_id"] is None
        assert created["ref_image_url"] is None
        assert created["appearance_tags"] == ""

        put_res = client.put(
            "/api/characters/char_baitao",
            headers=headers,
            json={"appearance_tags": "silver hair, amber eyes", "persona_text": raw_persona},
        )
        assert put_res.status_code == 200, put_res.text
        assert put_res.json()["appearance_tags"] == "silver hair, amber eyes"
        assert put_res.json()["persona_text"] == raw_persona

        up1 = client.post(
            "/api/characters/char_baitao/reference-image",
            headers=headers,
            files={"file": ("ref1.png", png_1, "image/png")},
            data={"set_as_avatar": "false", "extract_tags": "true", "overwrite_tags": "false"},
        )
        assert up1.status_code == 200, up1.text
        body1 = up1.json()
        asset_id_1 = body1["ref_image_asset_id"]
        assert asset_id_1 and asset_id_1.startswith("ca_")
        assert body1["ref_image_etag"] and len(body1["ref_image_etag"]) == 24
        assert body1["ref_image_url"] == f"/api/characters/assets/{asset_id_1}?v={body1['ref_image_etag']}"
        assert body1["avatar_url"] is None
        assert body1["appearance_tags"] == "silver hair, amber eyes"
        assert len(stub_llm.calls) == 0
        assert (character_assets_dir(cfg) / f"{asset_id_1}.png").is_file()

        anon_client = TestClient(app)
        try:
            assert anon_client.get(f"/api/characters/assets/{asset_id_1}").status_code == 401
        finally:
            anon_client.close()

        asset_resp = client.get(f"/api/characters/assets/{asset_id_1}", headers=headers)
        assert asset_resp.status_code == 200
        assert asset_resp.content == png_1
        assert asset_resp.headers["cache-control"] == "private, no-cache"
        etag_hdr = asset_resp.headers["etag"]
        assert etag_hdr.startswith('"') and body1["ref_image_etag"] in etag_hdr

        not_mod = client.get(f"/api/characters/assets/{asset_id_1}", headers={**headers, "If-None-Match": etag_hdr})
        assert not_mod.status_code == 304
        assert client.get("/api/characters/assets/..%2Fapp.secret", headers=headers).status_code in (400, 404)

        set_av = client.post("/api/characters/char_baitao/reference-image/set-avatar", headers=headers)
        assert set_av.status_code == 200, set_av.text
        assert set_av.json()["avatar_url"] == body1["ref_image_url"]

        up2 = client.post(
            "/api/characters/char_baitao/reference-image",
            headers=headers,
            files={"file": ("ref2.png", png_2, "image/png")},
            data={"set_as_avatar": "true", "extract_tags": "true", "overwrite_tags": "true"},
        )
        assert up2.status_code == 200, up2.text
        body2 = up2.json()
        asset_id_2 = body2["ref_image_asset_id"]
        assert asset_id_2 != asset_id_1
        assert body2["avatar_url"] == body2["ref_image_url"]
        assert "long silver hair" in body2["appearance_tags"] and "white cat ears" in body2["appearance_tags"]
        assert not (character_assets_dir(cfg) / f"{asset_id_1}.png").exists()
        assert (character_assets_dir(cfg) / f"{asset_id_2}.png").is_file()

        stub_img: StubImageGenService = app.state.image_gen_service
        seeded_gid = stub_img.seed_generated_image("gen_pickfromgal001", png_1, "image/png")
        pick_res = client.post(
            "/api/characters/char_baitao/reference-image",
            headers=headers,
            json={"generated_image_id": seeded_gid, "set_as_avatar": True, "extract_tags": True, "overwrite_tags": True},
        )
        assert pick_res.status_code == 200, pick_res.text
        asset_id_3 = pick_res.json()["ref_image_asset_id"]
        (cfg.generated_images_dir / f"{seeded_gid}.png").unlink()
        assert client.get(f"/api/characters/assets/{asset_id_3}", headers=headers).status_code == 200

        del_res = client.delete("/api/characters/char_baitao/reference-image", headers=headers)
        assert del_res.status_code == 200, del_res.text
        assert del_res.json()["ref_image_asset_id"] is None
        assert del_res.json()["avatar_url"] is None
        assert not (character_assets_dir(cfg) / f"{asset_id_3}.png").exists()
        assert client.get(f"/api/characters/assets/{asset_id_3}", headers=headers).status_code == 404


@_SKIP_WITHOUT_FASTAPI
def test_character_ref_ai_generate_and_independent_copy(tmp_path: Path) -> None:
    """[STUB ImageGen + LLM] HTTP E2E for POST /api/characters/{id}/reference-image/generate."""
    stub_llm = StubLLMClient(
        responses=["1girl, solo, standing, full body portrait, character reference sheet, clean neutral background, silver hair, red eyes"]
    )
    app, cfg, _ws = _build_test_app(tmp_path, llm_client=stub_llm)

    with TestClient(app) as client:
        headers = _login_headers(client)
        _create_character(client, headers, appearance_tags="long silver hair, red eyes")

        gen_resp = client.post(
            "/api/characters/char_baitao/reference-image/generate",
            headers=headers,
            json={"backend_override": "nai_native", "extra_prompt": "soft smile", "set_as_avatar": True},
        )
        assert gen_resp.status_code == 200, gen_resp.text
        data = gen_resp.json()
        assert data["generated_image_id"].startswith("gen_")
        assert data["backend_used"] == "nai_native"
        assert "character reference sheet" in data["prompt_used"]
        assert "soft smile" in data["prompt_used"]

        ref_aid = data["character"]["ref_image_asset_id"]
        assert ref_aid and ref_aid.startswith("ca_")
        assert data["character"]["avatar_url"] == data["character"]["ref_image_url"]
        assert (character_assets_dir(cfg) / f"{ref_aid}.png").is_file()

        stub_img: StubImageGenService = app.state.image_gen_service
        assert len(stub_img.calls) == 1
        assert stub_img.calls[0]["kind"] == "character_ref"
        assert stub_img.calls[0]["backend_override"] == "nai_native"


@_SKIP_WITHOUT_FASTAPI
def test_wardrobe_item_generate_ref_image_gpt_and_nai_syncs_current_outfit(tmp_path: Path) -> None:
    """[STUB ImageGen] HTTP E2E for item_display generation across gpt_image & nai_native + outfit sync."""
    app, cfg, ws_hub = _build_test_app(tmp_path, llm_client=None)

    with TestClient(app) as client:
        headers = _login_headers(client)
        _create_character(client, headers, appearance_tags="long silver hair, red eyes")

        create_resp = client.post(
            "/api/wardrobe/items",
            headers=headers,
            json={
                "character_id": "char_baitao",
                "name": "米白针织开衫与格子百褶裙",
                "category": "outdoor",
                "description": "温柔的米白色针织开衫内搭白衬衫，配深灰格子百褶裙和乐福鞋。",
                "visual_tags": "",
            },
        )
        assert create_resp.status_code == 201, create_resp.text
        item_id = create_resp.json()["item"]["id"]

        assert client.post(
            "/api/wardrobe/outfit/wear",
            headers=headers,
            json={"character_id": "char_baitao", "wardrobe_item_id": item_id},
        ).status_code == 200
        ws_hub.events.clear()

        r_gpt = client.post(
            f"/api/wardrobe/items/{item_id}/generate-reference-image",
            headers=headers,
            json={"backend_override": "gpt_image", "style": "item_display"},
        )
        assert r_gpt.status_code == 200, r_gpt.text
        d_gpt = r_gpt.json()
        assert d_gpt["backend_used"] == "gpt_image"
        assert "no humans" in d_gpt["prompt_used"].lower()
        assert "flat lay clothing photography" in d_gpt["prompt_used"].lower()

        wa_id_1 = d_gpt["item"]["image_asset_id"]
        assert wa_id_1 and wa_id_1.startswith("wa_")
        assert (cfg.wardrobe_assets_dir / f"{wa_id_1}.png").is_file()

        stub_img: StubImageGenService = app.state.image_gen_service
        call1 = stub_img.calls[-1]
        assert call1["backend_override"] == "gpt_image" and call1["kind"] == "wardrobe_ref"
        for neg_tok in ("1girl", "1boy", "person", "human", "face", "mannequin head"):
            assert neg_tok in (call1["negative_prompt"] or "").lower()

        cur_resp = client.get("/api/wardrobe/outfit/current", params={"character_id": "char_baitao"}, headers=headers)
        assert cur_resp.json()["current_outfit"]["image_asset_id"] == wa_id_1
        ev_names = [ev[0] for ev in ws_hub.events]
        assert "wardrobe.updated" in ev_names and "outfit.updated" in ev_names

        (cfg.generated_images_dir / f"{d_gpt['generated_image_id']}.png").unlink()
        assert client.get(f"/api/wardrobe/assets/{wa_id_1}", headers=headers).status_code == 200

        r_nai = client.post(
            f"/api/wardrobe/items/{item_id}/generate-reference-image",
            headers=headers,
            json={"backend_override": "nai_native", "style": "item_display"},
        )
        assert r_nai.status_code == 200, r_nai.text
        wa_id_2 = r_nai.json()["item"]["image_asset_id"]
        assert r_nai.json()["backend_used"] == "nai_native"
        assert stub_img.calls[-1]["backend_override"] == "nai_native"
        assert (cfg.wardrobe_assets_dir / f"{wa_id_2}.png").is_file()
        assert not (cfg.wardrobe_assets_dir / f"{wa_id_1}.png").exists()


@_SKIP_WITHOUT_FASTAPI
def test_unconfigured_channel_returns_clear_400_no_silent_fallback(tmp_path: Path) -> None:
    """Real ImageGenService (no API keys configured) returns HTTP 400 + clear Chinese message, never 500."""
    stub_llm = StubLLMClient(responses=[])
    app, _cfg, _ws = _build_test_app(tmp_path, llm_client=stub_llm, use_real_image_gen=True)

    with TestClient(app) as client:
        headers = _login_headers(client)
        _create_character(client, headers)
        item_id = client.post(
            "/api/wardrobe/items",
            headers=headers,
            json={
                "character_id": "char_baitao",
                "name": "蓝白水手服",
                "category": "special",
                "description": "夏日蓝白短袖水手服配红色领结。",
                "visual_tags": "white sailor shirt, navy collar, red neckerchief, pleated skirt",
            },
        ).json()["item"]["id"]

        res_gpt = client.post(
            f"/api/wardrobe/items/{item_id}/generate-reference-image",
            headers=headers,
            json={"backend_override": "gpt_image"},
        )
        assert res_gpt.status_code == 400, res_gpt.text
        assert res_gpt.json()["error"]["code"] == "ERR_IMAGE_GEN_NOT_CONFIGURED"
        assert "GPT Image" in res_gpt.json()["error"]["message"]

        res_nai = client.post(
            "/api/characters/char_baitao/reference-image/generate",
            headers=headers,
            json={"backend_override": "nai_native"},
        )
        assert res_nai.status_code == 400, res_nai.text
        assert res_nai.json()["error"]["code"] == "ERR_IMAGE_GEN_NOT_CONFIGURED"
        assert "NAI" in res_nai.json()["error"]["message"]
        assert len(stub_llm.calls) == 0


@_SKIP_WITHOUT_FASTAPI
def test_daily_outfit_generate_preview_passes_char_reference_and_preserves_item_id(tmp_path: Path) -> None:
    """[STUB ImageGen] HTTP E2E for POST /api/wardrobe/outfit/generate-preview."""
    app, cfg, ws_hub = _build_test_app(tmp_path, llm_client=None)
    char_ref_png = _make_png(10, 14, rgb=(245, 220, 210))

    with TestClient(app) as client:
        headers = _login_headers(client)
        _create_character(client, headers, appearance_tags="long silver hair, crimson eyes, white cat ears")

        assert client.post(
            "/api/characters/char_baitao/reference-image",
            headers=headers,
            files={"file": ("baitao_ref.png", char_ref_png, "image/png")},
        ).status_code == 200

        assert client.post(
            "/api/wardrobe/outfit/generate-preview",
            headers=headers,
            json={"character_id": "char_baitao", "backend_override": "nai_native"},
        ).status_code == 404

        assert client.patch("/api/wardrobe/weather", headers=headers, json={"weather": "晴朗微风 22°C"}).status_code == 200
        item_id = client.post(
            "/api/wardrobe/items",
            headers=headers,
            json={
                "character_id": "char_baitao",
                "name": "海风蓝条纹连衣裙",
                "category": "outdoor",
                "description": "浅蓝细条纹收腰连衣裙配草编帽。",
                "visual_tags": "light blue striped sundress, waist ribbon, straw hat",
            },
        ).json()["item"]["id"]
        assert client.post(
            "/api/wardrobe/outfit/wear",
            headers=headers,
            json={"character_id": "char_baitao", "wardrobe_item_id": item_id},
        ).status_code == 200
        ws_hub.events.clear()

        prev_res = client.post(
            "/api/wardrobe/outfit/generate-preview",
            headers=headers,
            json={"character_id": "char_baitao", "backend_override": "nai_native"},
        )
        assert prev_res.status_code == 200, prev_res.text
        body = prev_res.json()
        assert body["backend_used"] == "nai_native"
        assert "long silver hair" in body["prompt_used"]
        assert "light blue striped sundress" in body["prompt_used"]
        assert "sunlight" in body["prompt_used"].lower()

        cur_outfit = body["current_outfit"]
        assert cur_outfit["wardrobe_item_id"] == item_id
        preview_wa_id = cur_outfit["image_asset_id"]
        assert preview_wa_id and preview_wa_id.startswith("wa_")
        assert (cfg.wardrobe_assets_dir / f"{preview_wa_id}.png").is_file()

        stub_img: StubImageGenService = app.state.image_gen_service
        assert stub_img.calls[-1]["kind"] == "daily_outfit"
        assert stub_img.calls[-1]["reference_images"] == [(char_ref_png, "image/png")]
        assert any(ev[0] == "outfit.updated" and ev[1].get("character_id") == "char_baitao" for ev in ws_hub.events)
