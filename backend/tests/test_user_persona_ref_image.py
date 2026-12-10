"""Permanent pytest suite for protagonist (user_persona) reference image storage,
system REST API lifecycle, dual-track chat image generation pipeline, NovelAI V4.5/V5
multi-reference wire protocol & stepped 400/422 fallback, and ImageGenService config.

Authenticity & stubbing boundaries:
- Exercises real ``app.world.user_assets``, real ``Database`` + ``SCHEMA_SQL`` /
  ``run_migrations``, real ``ImageGenService``, real ``NaiNativeProvider``, real
  ``TimelineService``, real ``chat_image`` orchestration, and real FastAPI routers.
- Only external LLM completions and external NovelAI HTTP endpoints use explicit
  ``[STUB]`` test doubles (plus an OS-privilege fallback only when Windows refuses
  ``os.symlink`` creation).
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import sqlite3
import struct
import zipfile
import zlib
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Callable

import httpx
import pytest

from app.auth.service import AuthService
from app.chat.timeline_service import TimelineService
from app.config import AppError, Settings
from app.db.crypto import SecretManager
from app.db.database import Database, utc_now_iso
from app.db.migrations import SCHEMA_SQL, run_migrations
from app.image_gen.base import ImageGenError
from app.image_gen.chat_image import (
    _build_protagonist_caption_tokens,
    _canonical_tag_key,
    _resolve_includes_protagonist,
    _split_top_level_tags,
    _synthesize_fallback_char_captions,
    compose_image_prompt_with_chat_main,
    generate_image_for_message,
)
from app.image_gen.nai_native import NaiNativeProvider
from app.image_gen.service import ImageGenService, default_image_gen_config
from app.image_gen.types import (
    ImageGenRequest,
    NaiNativeConfig,
    extract_image_dimensions,
)
from app.llm.client import LLMResult
from app.runtime import AppContainer
from app.world.user_assets import (
    USER_ASSET_ID_RE,
    USER_ASSET_MAX_BYTES,
    build_user_asset_url,
    extract_user_appearance_tags,
    gc_unreferenced_user_assets,
    gc_unreferenced_user_assets_async,
    load_user_asset,
    load_user_asset_bytes,
    resolve_user_asset_path,
    save_user_asset,
    validate_user_asset_id,
)

try:
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse
    from fastapi.testclient import TestClient

    from app.api import auth as auth_api
    from app.api import image_gen as image_gen_api
    from app.api import system as system_api

    _HAS_FASTAPI = True
except ImportError:  # pragma: no cover - allows pure unit/async tests on minimal local Python
    _HAS_FASTAPI = False

_SKIP_WITHOUT_FASTAPI = pytest.mark.skipif(
    not _HAS_FASTAPI,
    reason="fastapi not installed in this environment",
)

TEST_PASSWORD = "UserRefTest!2026"
_DIRECTOR_REF_KEYS: tuple[str, ...] = (
    "director_reference_images",
    "director_reference_strength_values",
    "director_reference_secondary_strength_values",
    "director_reference_information_extracted",
    "director_reference_descriptions",
)
# Valid 2x2 lossless WebP (decodable by Pillow and matches RIFF....WEBP magic)
_VALID_WEBP_BYTES: bytes = (
    b"RIFF\x1e\x00\x00\x00WEBPVP8L\x11\x00\x00\x00/\x01@\x00\x00\x07P\xda\xca\x14\xaf\xff\x81\x88\xe8\x7f\x00\x00"
)
_VALID_GIF_BYTES: bytes = (
    b"GIF89a\x01\x00\x01\x00\x80\x00\x00\x00\x00\x00\xff\xff\xff!\xf9\x04\x01\x00\x00\x00\x00,"
    b"\x00\x00\x00\x00\x01\x00\x01\x00\x00\x02\x02D\x01\x00;"
)


# ---------------------------------------------------------------------------
# Deterministic Binary Fixtures & Explicit [STUB] LLM / NAI HTTP Helpers
# ---------------------------------------------------------------------------


def _make_png(
    width: int = 24,
    height: int = 36,
    rgb: tuple[int, int, int] = (210, 128, 108),
) -> bytes:
    """Create a valid minimal RGB PNG with controllable dimensions and color."""

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    row = bytes([0]) + bytes(rgb) * width
    idat = zlib.compress(row * height, level=0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", idat)
        + _chunk(b"IEND", b"")
    )


def _make_jpeg() -> bytes:
    """Create valid JPEG bytes (using Pillow when available, minimal JFIF header otherwise)."""
    try:
        from PIL import Image  # type: ignore[import-not-found]

        buf = io.BytesIO()
        Image.new("RGB", (2, 2), (200, 100, 50)).save(buf, format="JPEG", quality=75)
        return buf.getvalue()
    except ImportError:
        return b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00\xff\xd9"


def _make_zip(entries: list[tuple[str, bytes]]) -> bytes:
    """Build a deterministic ZIP archive matching NovelAI ``/ai/generate-image`` output."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries:
            zf.writestr(name, data)
    return buf.getvalue()


def _decode_wire_ref_dimensions(encoded: str) -> tuple[int | None, int | None]:
    """Decode bare base64 or data-URI reference image from wire payload and read PNG dimensions."""
    b64_part = encoded.split(",", 1)[1] if encoded.startswith("data:") and "," in encoded else encoded
    return extract_image_dimensions(base64.b64decode(b64_part))


def _extract_tag_keys(prompt: str) -> list[str]:
    return [_canonical_tag_key(tok) for tok in _split_top_level_tags(prompt)]


class StubLLMClient:
    """[STUB] Async LLM client capturing calls and returning queued strings or raising errors."""

    def __init__(
        self,
        outputs: list[str | Exception] | None = None,
        *,
        always_error: Exception | None = None,
    ) -> None:
        self._outputs: list[str | Exception] = list(outputs or [])
        self.always_error: Exception | None = always_error
        self.complete_calls: list[dict[str, Any]] = []

    def reset_queue(self, outputs: list[str | Exception], *, always_error: Exception | None = None) -> None:
        self._outputs = list(outputs)
        self.always_error = always_error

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
        self.complete_calls.append(
            {
                "purpose": purpose,
                "system_prompt": system_prompt,
                "messages": messages,
                "manifest": manifest,
                "character_id": character_id,
                "params": params,
            }
        )
        if self.always_error is not None:
            raise self.always_error
        if self._outputs:
            nxt = self._outputs.pop(0)
            if isinstance(nxt, Exception):
                raise nxt
            content = nxt
        else:
            content = ""
        return LLMResult(
            content=content,
            thought_content="",
            raw_reasoning="",
            trace_id=f"tr_stub_{len(self.complete_calls)}",
            provider_id="stub_provider",
            model_id="stub-model",
            latency_ms=4,
        )


def _make_nai_stub_transport(
    *,
    png_bytes: bytes | None = None,
    recorded_payloads: list[dict[str, Any]] | None = None,
    recorded_urls: list[str] | None = None,
    responder: Callable[[int, httpx.Request, dict[str, Any]], httpx.Response] | None = None,
) -> httpx.MockTransport:
    """[STUB] NovelAI HTTP transport capturing deserialized wire JSON payloads & supporting fault sequences."""
    zip_body = _make_zip([("image_0.png", png_bytes or _make_png(32, 48, (90, 140, 200)))])
    call_counter = {"count": 0}

    def _handler(request: httpx.Request) -> httpx.Response:
        call_counter["count"] += 1
        idx = call_counter["count"]
        payload = json.loads(request.content.decode("utf-8")) if request.content else {}
        if recorded_payloads is not None:
            recorded_payloads.append(payload)
        if recorded_urls is not None:
            recorded_urls.append(str(request.url))
        if responder is not None:
            return responder(idx, request, payload)
        if request.method == "POST" and request.url.path == "/ai/generate-image":
            return httpx.Response(200, content=zip_body, headers={"Content-Type": "application/zip"})
        return httpx.Response(404, json={"error": f"unexpected path {request.url.path}"})

    return httpx.MockTransport(_handler)


class RecordingWSHub:
    """In-memory WebSocket hub recording broadcast events in order."""

    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    async def broadcast(self, event_type: str, payload: dict[str, Any]) -> None:
        self.events.append((event_type, dict(payload)))


async def _create_migrated_db(db_path: Path) -> Database:
    """Open a real SQLite ``Database`` initialized via ``SCHEMA_SQL`` + ``run_migrations``."""
    assert "CREATE TABLE IF NOT EXISTS system_config" in SCHEMA_SQL
    db = Database(db_path)
    await db.connect()
    await run_migrations(db)
    return db


async def _seed_room_cast(
    db: Database,
    *,
    primary_ref_asset_id: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Seed primary char_a (optional ref), same-room companion char_b, and char_no_ref (no ref image)."""
    now = utc_now_iso()
    chars = [
        (
            "char_a",
            "林晚",
            '["晚晚"]',
            primary_ref_asset_id,
            "silver long hair, amber eyes, cat ears",
            "温柔的手冲咖啡爱好者",
            "<Role_Profile>\n姓名：林晚\n外貌：银白长发，琥珀眼眸，白猫耳。\n</Role_Profile>",
            0,
            1,
            "home_living",
        ),
        (
            "char_b",
            "苏晴",
            '["晴晴"]',
            None,
            "short brown hair, green eyes, hairclip",
            "元气水彩插画师",
            "<Role_Profile>\n姓名：苏晴\n外貌：栗色短发，碧绿眼眸。\n</Role_Profile>",
            1,
            1,
            "home_living",
        ),
        (
            "char_no_ref",
            "星野",
            '["小星"]',
            None,
            "blonde bob hair, blue eyes, ribbon",
            "安静的天文台观察员",
            "<Role_Profile>\n姓名：星野\n外貌：金色齐耳短发，蓝色眼眸。\n</Role_Profile>",
            2,
            1,
            "home_kitchen",
        ),
    ]
    async with db.write_transaction() as conn:
        for cid, name, aliases_json, ref_id, app_tags, bio, persona, sort_order, enabled, room_id in chars:
            await conn.execute(
                """
                INSERT INTO characters (
                  id, name, aliases_json, ref_image_asset_id, appearance_tags,
                  short_bio, persona_text, default_routine_json, sort_order, enabled,
                  created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, '{}', ?, ?, ?, ?)
                """,
                (cid, name, aliases_json, ref_id, app_tags, bio, persona, sort_order, enabled, now, now),
            )
            await conn.execute(
                """
                INSERT INTO character_states (
                  character_id, room_id, activity_text, sleep_state, energy,
                  mood_joy, input_epoch, mood_updated_at, updated_at
                )
                VALUES (?, ?, '在房间里休息', 'awake', 85, 8.0, 1, ?, ?)
                """,
                (cid, room_id, now, now),
            )
    rows = await db.fetchall("SELECT * FROM characters")
    return {str(r["id"]): dict(r) for r in rows}


def _login(client: Any) -> dict[str, str]:
    resp = client.post(
        "/api/auth/login",
        json={"password": TEST_PASSWORD, "device_name": "pytest-user-ref", "issue_token": True},
    )
    assert resp.status_code == 200, resp.text
    return {"Authorization": f"Bearer {resp.json()['token']}"}


def _build_system_fastapi_app(
    tmp_path: Path,
    *,
    llm_client: StubLLMClient | None = None,
    nai_transport: httpx.AsyncBaseTransport | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Assemble a real FastAPI app with auth, system, and image_gen routers on real SQLite."""
    cfg = Settings(data_dir=tmp_path / "data", admin_password=TEST_PASSWORD, cookie_secure=False)
    holder: dict[str, Any] = {"settings": cfg}

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        cfg.ensure_data_dirs()
        db = await _create_migrated_db(cfg.db_path)
        secrets = SecretManager(cfg.secret_path)
        auth_service = AuthService(db=db, settings=cfg)
        await auth_service.ensure_password_initialized()
        image_gen_service = ImageGenService(
            db=db,
            settings=cfg,
            secrets=secrets,
            transport=nai_transport,
        )
        container = AppContainer(
            settings=cfg,
            db=db,
            secrets=secrets,
            auth_service=auth_service,
            llm_client=llm_client,
            image_gen_service=image_gen_service,
        )
        app.state.container = container
        holder["container"] = container
        holder["db"] = db
        holder["image_gen_service"] = image_gen_service
        try:
            yield
        finally:
            await db.close()

    app = FastAPI(lifespan=lifespan)

    @app.exception_handler(AppError)
    async def _handle_app_error(_request: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content=exc.to_dict())

    app.include_router(auth_api.router)
    app.include_router(system_api.router)
    app.include_router(image_gen_api.router)
    return app, holder


# ---------------------------------------------------------------------------
# 1. app.world.user_assets: Magic Bytes, Limits, Traversal, Symlink, GC & Vision
# ---------------------------------------------------------------------------


def test_save_user_asset_accepts_png_jpeg_webp_and_persists_exact_bytes(tmp_path: Path) -> None:
    """PNG, JPEG, and WebP pass magic validation, write exact bytes, and round-trip load/URL helpers."""
    user_dir = tmp_path / "user-assets"
    cases = [
        ("avatar.png", _make_png(16, 16, (10, 20, 30)), "image/png", "png"),
        ("avatar.jpg", _make_jpeg(), "image/jpeg", "jpg"),
        ("avatar.webp", _VALID_WEBP_BYTES, "image/webp", "webp"),
    ]

    for filename, raw_bytes, expected_mime, expected_ext in cases:
        saved = save_user_asset(user_dir, raw_bytes, filename=filename)
        expected_etag = hashlib.sha256(raw_bytes).hexdigest()[:24]

        assert USER_ASSET_ID_RE.fullmatch(saved.asset_id)
        assert saved.mime_type == expected_mime
        assert saved.ext == expected_ext
        assert saved.etag == expected_etag
        assert saved.size_bytes == len(raw_bytes)
        assert saved.path == user_dir / f"{saved.asset_id}.{expected_ext}"
        assert saved.path.is_file()
        assert saved.path.read_bytes() == raw_bytes

        assert resolve_user_asset_path(user_dir, saved.asset_id) == saved.path.resolve()
        assert load_user_asset_bytes(user_dir, saved.asset_id) == raw_bytes
        loaded_bytes, loaded_mime, loaded_etag = load_user_asset(user_dir, saved.asset_id)
        assert loaded_bytes == raw_bytes
        assert loaded_mime == expected_mime
        assert loaded_etag == expected_etag

        assert build_user_asset_url(saved.asset_id, saved.etag) == (
            f"/api/system/user-persona/assets/{saved.asset_id}?v={expected_etag}"
        )

    # URL helper edge cases
    assert build_user_asset_url("ua_0123456789abcdef", 'W/"abc123"') == (
        "/api/system/user-persona/assets/ua_0123456789abcdef?v=abc123"
    )
    assert build_user_asset_url("ua_0123456789abcdef", None) == (
        "/api/system/user-persona/assets/ua_0123456789abcdef"
    )
    assert build_user_asset_url(None, "abc123") is None
    assert build_user_asset_url("   ", "abc123") is None


@pytest.mark.parametrize(
    "label",
    ["gif", "svg", "html", "truncated_png", "empty", "over_10mb"],
)
def test_save_user_asset_rejects_gif_svg_empty_and_oversized_without_disk_residue(
    tmp_path: Path,
    label: str,
) -> None:
    """GIF, SVG, HTML, truncated magic, empty bytes, and >10MB payloads are rejected with zero disk residue."""
    payloads: dict[str, bytes] = {
        "gif": _VALID_GIF_BYTES,
        "svg": b'<svg xmlns="http://www.w3.org/2000/svg"><circle r="5"/></svg>',
        "html": b"<!doctype html><html><body>not an image</body></html>",
        "truncated_png": b"\x89PNG\r\n",
        "empty": b"",
        "over_10mb": b"\x89PNG\r\n\x1a\n" + b"\x00" * (USER_ASSET_MAX_BYTES - 7),
    }
    payload = payloads[label]
    user_dir = tmp_path / "user-assets"
    with pytest.raises(AppError) as exc_info:
        save_user_asset(user_dir, payload, filename=f"bad_{label}.bin")
    assert exc_info.value.status_code == 400
    assert exc_info.value.code == "ERR_INVALID_IMAGE"
    if user_dir.exists():
        assert list(user_dir.iterdir()) == []


@pytest.mark.parametrize(
    "bad_id",
    [
        "",
        "   ",
        "char_0123456789abcdef",
        "gen_0123456789abcdef",
        "ua_short",
        "ua_" + "a" * 49,
        "../ua_0123456789",
        "ua_01234567/../../etc/passwd",
        "ua_01234567\\other",
        "ua_0123456789\n",
        "ua_0123456789\r",
        "ua_0123456789.png",
    ],
)
def test_user_asset_id_validation_and_traversal_rejected(tmp_path: Path, bad_id: str) -> None:
    """Invalid IDs and path traversal attempts are strictly rejected across all lookup helpers."""
    user_dir = tmp_path / "user-assets"
    user_dir.mkdir(parents=True)
    # Seed a valid asset to ensure bad_id can never resolve to anything
    save_user_asset(user_dir, _make_png(8, 8))

    with pytest.raises(AppError) as exc_val:
        validate_user_asset_id(bad_id)
    assert exc_val.value.status_code == 400
    assert exc_val.value.code == "ERR_INVALID_ASSET_ID"

    assert resolve_user_asset_path(user_dir, bad_id) is None
    assert load_user_asset_bytes(user_dir, bad_id) is None

    with pytest.raises(AppError) as exc_load:
        load_user_asset(user_dir, bad_id)
    assert exc_load.value.status_code == 404
    assert exc_load.value.code == "ERR_ASSET_NOT_FOUND"

    # Nonexistent user_assets_dir safely returns None without raising
    missing_dir = tmp_path / "does-not-exist"
    assert resolve_user_asset_path(missing_dir, "ua_0123456789abcdef") is None
    assert load_user_asset_bytes(missing_dir, "ua_0123456789abcdef") is None


def test_user_asset_symlink_rejected_for_resolve_load_and_gc(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Symlinked asset files and symlinked root directories are rejected by resolve/load and untouched by GC."""
    user_dir = tmp_path / "user-assets"
    user_dir.mkdir(parents=True)
    outside_target = tmp_path / "secret_outside.png"
    outside_png = _make_png(12, 12, (255, 0, 0))
    outside_target.write_bytes(outside_png)

    symlink_asset_id = "ua_symlink000001"
    symlink_file = user_dir / f"{symlink_asset_id}.png"
    real_symlink_created = False
    try:
        os.symlink(outside_target, symlink_file)
        real_symlink_created = True
    except OSError:
        # [STUB fallback on Windows without SeCreateSymbolicLinkPrivilege]:
        # Place a regular file and simulate Path.is_symlink() returning True for that target.
        symlink_file.write_bytes(outside_png)
        orig_is_symlink = Path.is_symlink
        target_str = str(symlink_file)

        def _fake_is_symlink(self: Path) -> bool:
            if str(self) == target_str:
                return True
            return orig_is_symlink(self)

        monkeypatch.setattr(Path, "is_symlink", _fake_is_symlink)

    assert resolve_user_asset_path(user_dir, symlink_asset_id) is None
    assert load_user_asset_bytes(user_dir, symlink_asset_id) is None
    with pytest.raises(AppError) as exc_info:
        load_user_asset(user_dir, symlink_asset_id)
    assert exc_info.value.status_code == 404

    # Sync GC with zero DB references must NOT delete the symlink nor the external target
    with sqlite3.connect(":memory:") as conn:
        conn.execute("CREATE TABLE system_config (key TEXT PRIMARY KEY, value_json TEXT NOT NULL)")
        conn.execute(
            "INSERT INTO system_config (key, value_json) VALUES ('user_persona', ?)",
            (json.dumps({"name": "你", "description": ""}),),
        )
        deleted = gc_unreferenced_user_assets(conn, user_dir)
    assert deleted == 0
    assert outside_target.exists()
    assert outside_target.read_bytes() == outside_png
    if real_symlink_created:
        assert symlink_file.is_symlink()
    else:
        assert symlink_file.exists()


@pytest.mark.asyncio
async def test_gc_unreferenced_user_assets_sync_async_fail_closed_and_char_dir_isolation(
    tmp_path: Path,
) -> None:
    """Sync & async GC delete only unreferenced ``ua_*`` files, fail closed on corrupt JSON, and never touch ``character-assets/``."""
    cfg = Settings(data_dir=tmp_path / "data", admin_password=TEST_PASSWORD)
    cfg.ensure_data_dirs()
    db = await _create_migrated_db(cfg.db_path)

    try:
        # Seed character-assets/ files (including one named ua_* to prove directory isolation!)
        char_file_1 = cfg.character_assets_dir / "char_ref_0001.png"
        char_file_2 = cfg.character_assets_dir / "ua_in_char_dir001.png"
        char_file_1.write_bytes(_make_png(8, 8, (10, 10, 10)))
        char_file_2.write_bytes(_make_png(8, 8, (20, 20, 20)))

        # Seed user-assets/ with referenced, unreferenced, non-ua, hidden, and non-image files
        kept_saved = save_user_asset(cfg.user_assets_dir, _make_png(10, 10, (100, 100, 100)))
        orphan_png = save_user_asset(cfg.user_assets_dir, _make_png(10, 10, (110, 110, 110)))
        orphan_webp = save_user_asset(cfg.user_assets_dir, _VALID_WEBP_BYTES, filename="orphan.webp")
        non_ua_file = cfg.user_assets_dir / "manual_backup.png"
        non_ua_file.write_bytes(_make_png(8, 8, (120, 120, 120)))
        hidden_file = cfg.user_assets_dir / ".ua_hidden000001.png"
        hidden_file.write_bytes(_make_png(8, 8, (130, 130, 130)))
        txt_file = cfg.user_assets_dir / "ua_notanimage0001.txt"
        txt_file.write_text("do not delete", encoding="utf-8")

        await db.set_config(
            "user_persona",
            {
                "name": "林阳",
                "description": "测试",
                "ref_image_asset_id": kept_saved.asset_id,
                "ref_image_etag": kept_saved.etag,
            },
        )

        # 1) Sync GC deletes ONLY orphan_png & orphan_webp
        with sqlite3.connect(cfg.db_path) as sconn:
            sync_deleted = gc_unreferenced_user_assets(sconn, cfg.user_assets_dir)
        assert sync_deleted == 2
        remaining_after_sync = {p.name for p in cfg.user_assets_dir.iterdir()}
        expected_after_sync = {
            kept_saved.path.name,
            non_ua_file.name,
            hidden_file.name,
            txt_file.name,
        }
        assert remaining_after_sync == expected_after_sync, (
            f"unexpected user-assets diff: {remaining_after_sync ^ expected_after_sync}"
        )
        assert not orphan_png.path.exists()
        assert not orphan_webp.path.exists()
        assert char_file_1.exists() and char_file_2.exists()

        # 2) Async GC after switching to a new reference deletes old kept_saved + new orphan
        next_saved = save_user_asset(cfg.user_assets_dir, _make_png(12, 12, (140, 140, 140)))
        async_orphan = save_user_asset(cfg.user_assets_dir, _make_jpeg(), filename="orphan.jpg")
        await db.set_config(
            "user_persona",
            {
                "name": "林阳",
                "description": "测试",
                "ref_image_asset_id": next_saved.asset_id,
                "ref_image_etag": next_saved.etag,
            },
        )
        async_deleted = await gc_unreferenced_user_assets_async(db, cfg.user_assets_dir)
        assert async_deleted == 2
        remaining_after_async = {p.name for p in cfg.user_assets_dir.iterdir()}
        expected_after_async = {
            next_saved.path.name,
            non_ua_file.name,
            hidden_file.name,
            txt_file.name,
        }
        assert remaining_after_async == expected_after_async, (
            f"unexpected user-assets diff: {remaining_after_async ^ expected_after_async}"
        )
        assert char_file_1.exists() and char_file_2.exists()

        # 3) Fail-closed on corrupted / non-object user_persona JSON: BOTH sync & async delete ZERO files
        extra_unreferenced = save_user_asset(cfg.user_assets_dir, _make_png(14, 14, (150, 150, 150)))
        for bad_json in ("{not valid json", "[1, 2, 3]"):
            await db.execute_write(
                "UPDATE system_config SET value_json = ? WHERE key = 'user_persona'",
                (bad_json,),
            )
            with sqlite3.connect(cfg.db_path) as sconn:
                assert gc_unreferenced_user_assets(sconn, cfg.user_assets_dir) == 0
            assert await gc_unreferenced_user_assets_async(db, cfg.user_assets_dir) == 0
            assert next_saved.path.exists()
            assert extra_unreferenced.path.exists()
            assert char_file_1.exists() and char_file_2.exists()
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_extract_user_appearance_tags_cleans_boilerplate_and_handles_failures() -> None:
    """[STUB LLM] Vision extraction cleans boilerplate/Chinese while preserving gender/traits, and handles errors."""
    png = _make_png(20, 20, (240, 150, 200))

    # Success: strips boilerplate ("best quality", "solo") and Chinese tokens, preserves 1girl & eyewear
    stub_ok = StubLLMClient(
        outputs=[
            json.dumps(
                {
                    "appearance_tags": (
                        "1girl, short dark hair, rectangular glasses, navy cardigan, "
                        "best quality, amazing quality, solo, 黑色短发, short dark hair"
                    )
                },
                ensure_ascii=False,
            )
        ]
    )
    tags = await extract_user_appearance_tags(
        png,
        mime_type="image/png",
        llm_client=stub_ok,
        user_name="林阳",
        user_description="短发眼镜、藏青色针织开衫",
        raise_on_error=True,
    )
    assert tags == "1girl, short dark hair, rectangular glasses, navy cardigan"
    assert len(stub_ok.complete_calls) == 1
    assert stub_ok.complete_calls[0]["purpose"] == "schedule_revisor"

    # Missing llm_client: non-blocking by default, raises 503 when raise_on_error=True
    assert await extract_user_appearance_tags(png, llm_client=None, raise_on_error=False) == ""
    with pytest.raises(AppError) as exc_none:
        await extract_user_appearance_tags(png, llm_client=None, raise_on_error=True)
    assert exc_none.value.status_code == 503
    assert exc_none.value.code == "ERR_VISION_UNAVAILABLE"

    # Both vision routes fail: non-blocking returns "", raise_on_error=True raises AppError
    stub_fail = StubLLMClient(
        always_error=AppError("ERR_UPSTREAM_TIMEOUT", "视觉模型超时", status_code=504)
    )
    assert await extract_user_appearance_tags(png, llm_client=stub_fail, raise_on_error=False) == ""
    assert [c["purpose"] for c in stub_fail.complete_calls] == ["schedule_revisor", "chat_main"]
    with pytest.raises(AppError):
        await extract_user_appearance_tags(png, llm_client=stub_fail, raise_on_error=True)


# ---------------------------------------------------------------------------
# 2. app.api.system Real FastAPI Route Integration Tests
# ---------------------------------------------------------------------------


@_SKIP_WITHOUT_FASTAPI
def test_system_config_user_persona_legacy_contract_whitespace_and_422_readonly_guards(
    tmp_path: Path,
) -> None:
    """Real FastAPI GET/PUT /api/system/config preserves raw whitespace, legacy 2-key shape, and 422s ref_image_*."""
    app, _holder = _build_system_fastapi_app(tmp_path)

    with TestClient(app) as client:
        headers = _login(client)

        # Default config returns exact 2-key user_persona without ref_image_* or appearance_tags
        init_resp = client.get("/api/system/config", headers=headers)
        assert init_resp.status_code == 200
        assert init_resp.json()["user_persona"] == {"name": "你", "description": ""}

        # PUT without image/tags preserves leading/trailing whitespace verbatim and returns exact 2 keys
        raw_name = "  林阳  "
        raw_desc = "  喜欢傍晚在咖啡馆看书。\n  保留前后空白。  "
        put_resp = client.put(
            "/api/system/config",
            json={"user_persona": {"name": raw_name, "description": raw_desc}},
            headers=headers,
        )
        assert put_resp.status_code == 200, put_resp.text
        assert put_resp.json()["user_persona"] == {"name": raw_name, "description": raw_desc}

        get_resp = client.get("/api/system/config", headers=headers)
        assert get_resp.status_code == 200
        assert get_resp.json()["user_persona"] == {"name": raw_name, "description": raw_desc}

        # Whitespace-only appearance_tags is omitted so response stays exact 2-key dict
        blank_tags_resp = client.put(
            "/api/system/config",
            json={"user_persona": {"name": raw_name, "description": raw_desc, "appearance_tags": "   "}},
            headers=headers,
        )
        assert blank_tags_resp.status_code == 200
        assert blank_tags_resp.json()["user_persona"] == {"name": raw_name, "description": raw_desc}

        # Forged/read-only ref_image_* fields MUST be rejected with HTTP 422
        for bad_field, bad_val in (
            ("ref_image_asset_id", "ua_0123456789abcdef"),
            ("ref_image_etag", "deadbeef0123456789abcdef"),
            ("ref_image_url", "/api/system/user-persona/assets/ua_0123456789abcdef"),
        ):
            reject_resp = client.put(
                "/api/system/config",
                json={
                    "user_persona": {
                        "name": "林阳",
                        "description": "attempt inject",
                        bad_field: bad_val,
                    }
                },
                headers=headers,
            )
            assert reject_resp.status_code == 422, (
                f"Expected 422 for user_persona.{bad_field}, got {reject_resp.status_code}: {reject_resp.text}"
            )
            err = reject_resp.json()["error"]
            assert err["code"] == "ERR_INVALID_CONFIG"
            assert bad_field in err["detail"]["unsupported_fields"]

        # Non-string or >1000-char appearance_tags also rejected with HTTP 422
        assert (
            client.put(
                "/api/system/config",
                json={"user_persona": {"name": "林阳", "description": "x", "appearance_tags": ["short dark hair"]}},
                headers=headers,
            ).status_code
            == 422
        )
        assert (
            client.put(
                "/api/system/config",
                json={"user_persona": {"name": "林阳", "description": "x", "appearance_tags": "a" * 1001}},
                headers=headers,
            ).status_code
            == 422
        )

        # Persisted user_persona remains completely untouched after all rejected requests
        after_resp = client.get("/api/system/config", headers=headers)
        assert after_resp.status_code == 200
        assert after_resp.json()["user_persona"] == {"name": raw_name, "description": raw_desc}


@_SKIP_WITHOUT_FASTAPI
def test_user_persona_reference_image_full_rest_lifecycle(tmp_path: Path) -> None:
    """[STUB LLM & HTTP] Real FastAPI lifecycle: upload, generated_image_id bind, extract-tags, ETag/304, PUT preserve, DELETE+GC."""
    png_upload_1 = _make_png(28, 40, (220, 120, 180))
    png_upload_2 = _make_png(30, 42, (120, 200, 150))
    png_generated = _make_png(32, 48, (90, 150, 235))

    llm_stub = StubLLMClient()
    nai_transport = _make_nai_stub_transport(png_bytes=png_generated)
    app, holder = _build_system_fastapi_app(
        tmp_path,
        llm_client=llm_stub,
        nai_transport=nai_transport,
    )

    with TestClient(app) as client:
        headers = _login(client)
        cfg: Settings = holder["settings"]

        # Seed initial persona with deliberate whitespace
        raw_name = " 林阳 "
        raw_desc = "  短发眼镜、藏青色针织开衫，喜欢海边散步。  "
        assert (
            client.put(
                "/api/system/config",
                json={"user_persona": {"name": raw_name, "description": raw_desc}},
                headers=headers,
            ).status_code
            == 200
        )

        # 1) POST /api/system/user-persona/extract-tags without any reference image -> 400
        no_img_extract = client.post(
            "/api/system/user-persona/extract-tags",
            json={"overwrite_tags": True},
            headers=headers,
        )
        assert no_img_extract.status_code == 400
        assert no_img_extract.json()["error"]["code"] == "ERR_NO_REFERENCE_IMAGE"

        # 2) Multipart upload with successful vision extraction
        llm_stub.reset_queue(
            [json.dumps({"appearance_tags": "1girl, short dark hair, rectangular glasses, navy cardigan, best quality"})]
        )
        up1_resp = client.post(
            "/api/system/user-persona/reference-image",
            files={"file": ("protagonist_1.png", png_upload_1, "image/png")},
            headers=headers,
        )
        assert up1_resp.status_code == 200, up1_resp.text
        up1_body = up1_resp.json()
        p1 = up1_body["user_persona"]
        asset_id_1 = p1["ref_image_asset_id"]
        etag_1 = hashlib.sha256(png_upload_1).hexdigest()[:24]

        assert USER_ASSET_ID_RE.fullmatch(asset_id_1)
        assert p1["ref_image_etag"] == etag_1
        assert p1["ref_image_url"] == f"/api/system/user-persona/assets/{asset_id_1}?v={etag_1}"
        assert p1["appearance_tags"] == "1girl, short dark hair, rectangular glasses, navy cardigan"
        assert up1_body["extracted_tags"] == "1girl, short dark hair, rectangular glasses, navy cardigan"
        assert up1_body["extract_error"] is None
        assert (cfg.user_assets_dir / f"{asset_id_1}.png").read_bytes() == png_upload_1

        # 3) GET & HEAD /api/system/user-persona/assets/{id}, Cache-Control, ETag, 304, 404
        get_asset = client.get(f"/api/system/user-persona/assets/{asset_id_1}", headers=headers)
        assert get_asset.status_code == 200
        assert get_asset.content == png_upload_1
        assert get_asset.headers["content-type"].startswith("image/png")
        assert get_asset.headers["cache-control"] == "private, no-cache"
        assert get_asset.headers["etag"] == f'"{etag_1}"'
        assert get_asset.headers["x-content-type-options"] == "nosniff"

        head_asset = client.head(f"/api/system/user-persona/assets/{asset_id_1}", headers=headers)
        assert head_asset.status_code == 200
        assert head_asset.content == b""
        assert head_asset.headers["cache-control"] == "private, no-cache"
        assert head_asset.headers["etag"] == f'"{etag_1}"'
        assert head_asset.headers["content-length"] == str(len(png_upload_1))

        not_mod_get = client.get(
            f"/api/system/user-persona/assets/{asset_id_1}",
            headers={**headers, "If-None-Match": f'"{etag_1}"'},
        )
        assert not_mod_get.status_code == 304
        assert not_mod_get.content == b""
        assert not_mod_get.headers["cache-control"] == "private, no-cache"
        assert not_mod_get.headers["etag"] == f'"{etag_1}"'

        not_mod_head = client.head(
            f"/api/system/user-persona/assets/{asset_id_1}",
            headers={**headers, "If-None-Match": f'W/"{etag_1}"'},
        )
        assert not_mod_head.status_code == 304

        mismatch_get = client.get(
            f"/api/system/user-persona/assets/{asset_id_1}",
            headers={**headers, "If-None-Match": '"different_etag"'},
        )
        assert mismatch_get.status_code == 200
        assert mismatch_get.content == png_upload_1

        # Illegal or absent asset IDs -> 404
        for missing_id in ("ua_0000000000000000", "bad_id", "char_0123456789abcdef"):
            miss_resp = client.get(f"/api/system/user-persona/assets/{missing_id}", headers=headers)
            assert miss_resp.status_code == 404
            assert miss_resp.json()["error"]["code"] == "ERR_ASSET_NOT_FOUND"

        # 4) Vision extraction failure MUST NOT block upload and must return extract_error
        llm_stub.reset_queue(
            [],
            always_error=AppError("ERR_UPSTREAM_TIMEOUT", "视觉模型超时", status_code=504),
        )
        up2_resp = client.post(
            "/api/system/user-persona/reference-image",
            data={"extract_tags": "true", "overwrite_tags": "true"},
            files={"file": ("protagonist_2.png", png_upload_2, "image/png")},
            headers=headers,
        )
        assert up2_resp.status_code == 200, up2_resp.text
        up2_body = up2_resp.json()
        p2 = up2_body["user_persona"]
        asset_id_2 = p2["ref_image_asset_id"]
        etag_2 = hashlib.sha256(png_upload_2).hexdigest()[:24]

        assert asset_id_2 != asset_id_1
        assert p2["ref_image_etag"] == etag_2
        assert p2["ref_image_url"] == f"/api/system/user-persona/assets/{asset_id_2}?v={etag_2}"
        assert up2_body["extracted_tags"] is None
        assert isinstance(up2_body["extract_error"], str) and up2_body["extract_error"].strip()
        # Previous appearance_tags stays intact rather than being erased on failure
        assert p2["appearance_tags"] == "1girl, short dark hair, rectangular glasses, navy cardigan"
        # Disk GC removed superseded asset_id_1 and kept asset_id_2
        assert (cfg.user_assets_dir / f"{asset_id_2}.png").read_bytes() == png_upload_2
        assert not (cfg.user_assets_dir / f"{asset_id_1}.png").exists()

        # 5) JSON generated_image_id binding (using a real generated image persisted via /api/image-gen/test)
        cfg_img_resp = client.put(
            "/api/image-gen/config",
            json={
                "enabled": True,
                "active_backend": "nai_native",
                "nai_native": {
                    "base_url": "https://image.novelai.net",
                    "api_key": "pst-user-ref-lifecycle-key",
                    "model": "nai-diffusion-5-full",
                    "proxy_url": "",
                },
            },
            headers=headers,
        )
        assert cfg_img_resp.status_code == 200, cfg_img_resp.text

        gen_resp = client.post(
            "/api/image-gen/test",
            json={"prompt": "1girl, silver hair, portrait", "backend": "nai_native"},
            headers=headers,
        )
        assert gen_resp.status_code == 200, gen_resp.text
        gen_id = gen_resp.json()["asset_id"]

        llm_stub.reset_queue([json.dumps({"appearance_tags": "1girl, silver hair, amber eyes, round eyewear"})])
        bind_resp = client.post(
            "/api/system/user-persona/reference-image",
            json={"generated_image_id": gen_id, "extract_tags": True, "overwrite_tags": True},
            headers=headers,
        )
        assert bind_resp.status_code == 200, bind_resp.text
        bind_body = bind_resp.json()
        p3 = bind_body["user_persona"]
        asset_id_3 = p3["ref_image_asset_id"]
        etag_3 = hashlib.sha256(png_generated).hexdigest()[:24]

        assert asset_id_3 != asset_id_2
        assert p3["ref_image_etag"] == etag_3
        assert p3["ref_image_url"] == f"/api/system/user-persona/assets/{asset_id_3}?v={etag_3}"
        assert p3["appearance_tags"] == "1girl, silver hair, amber eyes, round eyewear"
        assert bind_body["extracted_tags"] == "1girl, silver hair, amber eyes, round eyewear"
        assert bind_body["extract_error"] is None
        assert (cfg.user_assets_dir / f"{asset_id_3}.png").read_bytes() == png_generated
        assert not (cfg.user_assets_dir / f"{asset_id_2}.png").exists()

        # Invalid/missing generated_image_id negative checks
        assert (
            client.post(
                "/api/system/user-persona/reference-image",
                json={"generated_image_id": "../evil"},
                headers=headers,
            ).status_code
            == 400
        )
        assert (
            client.post(
                "/api/system/user-persona/reference-image",
                json={"generated_image_id": "gen_missing0001"},
                headers=headers,
            ).status_code
            == 404
        )

        # 6) PUT /api/system/config editing name/description/appearance_tags MUST preserve ref_image_*
        edited_name = " 林阳·改 "
        edited_desc = "  保留空格的新简介。\n第二行。  "
        edited_tags = "1girl, rose hair, long hair, glasses"
        upd_cfg = client.put(
            "/api/system/config",
            json={
                "user_persona": {
                    "name": edited_name,
                    "description": edited_desc,
                    "appearance_tags": edited_tags,
                }
            },
            headers=headers,
        )
        assert upd_cfg.status_code == 200, upd_cfg.text
        p_after_put = upd_cfg.json()["user_persona"]
        assert p_after_put == {
            "name": edited_name,
            "description": edited_desc,
            "appearance_tags": edited_tags,
            "ref_image_asset_id": asset_id_3,
            "ref_image_etag": etag_3,
            "ref_image_url": f"/api/system/user-persona/assets/{asset_id_3}?v={etag_3}",
        }

        # PUT omitting appearance_tags keeps both appearance_tags and ref_image_*
        upd_cfg_partial = client.put(
            "/api/system/config",
            json={"user_persona": {"name": edited_name, "description": edited_desc}},
            headers=headers,
        )
        assert upd_cfg_partial.status_code == 200
        assert upd_cfg_partial.json()["user_persona"] == p_after_put

        # 7) POST /api/system/user-persona/extract-tags re-extracts when bound
        llm_stub.reset_queue([json.dumps({"appearance_tags": "1girl, chestnut short hair, oval glasses"})])
        re_extract = client.post(
            "/api/system/user-persona/extract-tags",
            json={"overwrite_tags": True},
            headers=headers,
        )
        assert re_extract.status_code == 200, re_extract.text
        re_body = re_extract.json()
        assert re_body["extracted_tags"] == "1girl, chestnut short hair, oval glasses"
        assert re_body["extract_error"] is None
        assert re_body["user_persona"]["appearance_tags"] == "1girl, chestnut short hair, oval glasses"
        assert re_body["user_persona"]["ref_image_asset_id"] == asset_id_3
        assert re_body["user_persona"]["name"] == edited_name
        assert re_body["user_persona"]["description"] == edited_desc

        # overwrite_tags=False skips LLM call and preserves existing tags
        calls_before_skip = len(llm_stub.complete_calls)
        skip_extract = client.post(
            "/api/system/user-persona/extract-tags",
            json={"overwrite_tags": False},
            headers=headers,
        )
        assert skip_extract.status_code == 200
        assert len(llm_stub.complete_calls) == calls_before_skip
        assert skip_extract.json()["extracted_tags"] is None
        assert skip_extract.json()["extract_error"] is None
        assert skip_extract.json()["user_persona"]["appearance_tags"] == "1girl, chestnut short hair, oval glasses"

        # 8) DELETE /api/system/user-persona/reference-image clears ref_image_*, triggers GC, keeps name/desc/tags
        del_resp = client.delete("/api/system/user-persona/reference-image", headers=headers)
        assert del_resp.status_code == 200, del_resp.text
        p_after_del = del_resp.json()["user_persona"]
        assert p_after_del == {
            "name": edited_name,
            "description": edited_desc,
            "appearance_tags": "1girl, chestnut short hair, oval glasses",
        }
        assert "ref_image_asset_id" not in p_after_del
        assert "ref_image_etag" not in p_after_del
        assert "ref_image_url" not in p_after_del
        assert not (cfg.user_assets_dir / f"{asset_id_3}.png").exists()
        assert list(cfg.user_assets_dir.glob("ua_*")) == []
        assert client.get(f"/api/system/user-persona/assets/{asset_id_3}", headers=headers).status_code == 404

        # Verify persisted GET /api/system/config agrees
        final_cfg = client.get("/api/system/config", headers=headers)
        assert final_cfg.status_code == 200
        assert final_cfg.json()["user_persona"] == p_after_del


# ---------------------------------------------------------------------------
# 3. chat_image.py Dual-Track Pipeline: Track 1 (appearance_tags) & Track 2 (5-Gate)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_track1_appearance_tags_injected_in_scene_and_fallback_captions_never_in_selfie(
    tmp_path: Path,
) -> None:
    """[STUB LLM] Track 1 injects ``user_persona.appearance_tags`` in scene prompt & fallback captions, never in selfie."""
    db = await _create_migrated_db(tmp_path / "track1.db")
    try:
        user_tags = "1girl, lavender long hair, round eyewear, glasses, beauty mark"
        await db.set_config(
            "user_persona",
            {
                "name": "林阳",
                "description": "温柔的伴侣。",
                "appearance_tags": user_tags,
            },
        )
        chars = await _seed_room_cast(db)
        primary = chars["char_a"]

        llm = StubLLMClient(
            outputs=[
                # 1) Scene two_person omitting char_captions -> triggers _synthesize_fallback_char_captions
                json.dumps(
                    {
                        "framing_mode": "two_person",
                        "includes_protagonist": True,
                        "prompt": "2girls, hugging, smiling, upper body, warm living room",
                        "char_captions": [],
                    },
                    ensure_ascii=False,
                ),
                # 2) Selfie mode -> must NEVER receive protagonist appearance_tags
                "1girl, solo, selfie, looking at viewer, silver long hair, amber eyes, cat ears, warm living room",
            ]
        )

        # (a) Scene mode injects appearance_tags into user prompt AND synthesizes fallback char_captions slot 1
        scene_composed = await compose_image_prompt_with_chat_main(
            db,
            llm,
            mode="scene",
            backend_type="nai_native",
            target_msg={"id": 101, "sender_id": "char_a", "content": "扑进你怀里抱紧不放！"},
            primary_char=primary,
            recent_messages=[{"sender_type": "user", "content": "抱抱"}],
        )
        scene_sys = llm.complete_calls[0]["system_prompt"]
        scene_user = llm.complete_calls[0]["messages"][0]["content"]

        assert "appearance_tags" in scene_sys
        assert "主角永久英文外貌基准（appearance_tags" in scene_user
        assert user_tags in scene_user
        assert scene_composed.framing_mode == "two_person"
        assert scene_composed.includes_protagonist is True
        assert len(scene_composed.char_captions) == 2

        slot0, slot1 = scene_composed.char_captions
        slot1_keys = set(_extract_tag_keys(slot1["char_caption"]))
        assert {"1girl", "lavender long hair", "round eyewear", "glasses", "beauty mark"}.issubset(slot1_keys)
        assert "lavender long hair" in slot0["negative_caption"]
        assert "glasses" in slot0["negative_caption"]
        assert "silver long hair" in slot1["negative_caption"]
        assert "cat ears" in slot1["negative_caption"]

        # (b) Direct _synthesize_fallback_char_captions checks:
        # Subjectless appearance_tags + feminine cue -> prepends 1girl (never 1boy)
        synth_subjectless = _synthesize_fallback_char_captions(
            primary_appearance_tags="silver long hair, amber eyes, cat ears",
            primary_outfit=None,
            user_persona={
                "name": "林阳",
                "description": "女生，温柔体贴，短发戴眼镜",
                "appearance_tags": "mint hair, twin braids, glasses",
            },
            companion_chars=[],
            companion_outfits={},
            target_text="紧紧抱着你。",
            recent_messages=[],
            includes_protagonist=True,
        )
        assert len(synth_subjectless) == 2
        synth_slot1_keys = set(_extract_tag_keys(synth_subjectless[1]["char_caption"]))
        assert {"1girl", "mint hair", "twin braids", "glasses"}.issubset(synth_slot1_keys)
        assert "1boy" not in synth_slot1_keys

        # NPC-only two_person (includes_protagonist=False) -> uses companion char_b, NEVER protagonist tags
        synth_npc = _synthesize_fallback_char_captions(
            primary_appearance_tags="silver long hair, amber eyes, cat ears",
            primary_outfit=None,
            user_persona={"name": "林阳", "description": "女生", "appearance_tags": user_tags},
            companion_chars=[chars["char_b"]],
            companion_outfits={},
            target_text="和苏晴一起泡茶聊天。",
            recent_messages=[],
            includes_protagonist=False,
        )
        assert len(synth_npc) == 2
        npc_slot1_keys = set(_extract_tag_keys(synth_npc[1]["char_caption"]))
        assert {"1girl", "short brown hair", "green eyes", "hairclip"}.issubset(npc_slot1_keys)
        assert "lavender long hair" not in npc_slot1_keys
        assert "round eyewear" not in npc_slot1_keys

        # (c) Selfie mode MUST strictly exclude protagonist section and appearance_tags
        selfie_composed = await compose_image_prompt_with_chat_main(
            db,
            llm,
            mode="selfie",
            backend_type="nai_native",
            target_msg={"id": 102, "sender_id": "char_a", "content": "给你拍张自拍看看～"},
            primary_char=primary,
            recent_messages=[{"sender_type": "user", "content": "发张自拍"}],
        )
        selfie_user = llm.complete_calls[1]["messages"][0]["content"]
        assert "## 主角（对话中的「你」）" not in selfie_user
        assert "主角永久英文外貌基准" not in selfie_user
        assert "lavender long hair" not in selfie_user
        assert "round eyewear" not in selfie_user
        assert "beauty mark" not in selfie_user
        assert selfie_composed.includes_protagonist is False
        assert selfie_composed.char_captions == []
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_track2_gating_blocks_all_five_negative_scenarios_and_allows_positive_order(
    tmp_path: Path,
) -> None:
    """[STUB LLM & HTTP] Verify all 5 negative Track 2 gates strictly exclude user ref, and positive cases preserve exact order."""
    cfg = Settings(data_dir=tmp_path / "data", admin_password=TEST_PASSWORD)
    cfg.ensure_data_dirs()
    db = await _create_migrated_db(cfg.db_path)

    recorded_wire: list[dict[str, Any]] = []
    transport = _make_nai_stub_transport(recorded_payloads=recorded_wire)
    ws_hub = RecordingWSHub()

    # Portrait primary ref (24x36 -> ratio < 0.85 -> w < h) vs Landscape user ref (36x24 -> ratio > 1.18 -> w > h)
    # This makes the two reference images unambiguously distinguishable in the wire payload even after Pillow padding.
    primary_portrait_png = _make_png(24, 36, (215, 90, 100))
    user_landscape_png = _make_png(36, 24, (50, 145, 235))

    try:
        primary_ref_id = "ref_char_a_portrait"
        (cfg.character_assets_dir / f"{primary_ref_id}.png").write_bytes(primary_portrait_png)
        await _seed_room_cast(db, primary_ref_asset_id=primary_ref_id)

        saved_user_ref = save_user_asset(cfg.user_assets_dir, user_landscape_png, filename="user_ref.png")
        await db.set_config(
            "user_persona",
            {
                "name": "林阳",
                "description": "短发眼镜、藏青色针织开衫。",
                "appearance_tags": "1girl, short dark hair, rectangular glasses, navy cardigan",
                "ref_image_asset_id": saved_user_ref.asset_id,
                "ref_image_etag": saved_user_ref.etag,
            },
        )

        secrets = SecretManager(cfg.secret_path)
        image_gen_service = ImageGenService(db=db, settings=cfg, secrets=secrets, transport=transport)
        await image_gen_service.update_config(
            {
                "enabled": True,
                "active_backend": "nai_native",
                "nai_native": {
                    "base_url": "https://relay-b.example.com",
                    "api_key": "pst-track2-gate-key-0001",
                    "model": "nai-diffusion-5-full",
                    "protocol_mode": "native_ai",
                    "proxy_url": "",
                    "enable_char_reference": True,
                    "enable_user_char_reference": True,
                    "char_reference_strength": 0.85,
                    "char_reference_fidelity": 0.6,
                },
            }
        )

        timeline = TimelineService(db=db, settings=cfg)
        msg_char_a = await timeline.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a", "char_b"],
            content="在客厅里互动。",
        )
        msg_char_no_ref = await timeline.append_message(
            channel="in_person",
            room_key="room:home_kitchen",
            room_id="home_kitchen",
            sender_type="character",
            sender_id="char_no_ref",
            visible_char_ids=["char_no_ref"],
            content="扑进你怀里抱紧你！",
        )

        def _assert_single_primary_only(wire_idx: int, res: dict[str, Any], label: str) -> None:
            params = recorded_wire[wire_idx]["parameters"]
            imgs = params["director_reference_images"]
            assert len(imgs) == 1, f"{label}: expected 1 primary ref only, got {len(imgs)}"
            w, h = _decode_wire_ref_dimensions(imgs[0])
            assert w is not None and h is not None and w < h, (
                f"{label}: expected portrait primary char ref (w<h), got {w}x{h}"
            )
            assert res["user_reference_included"] is False, f"{label}: user_reference_included must be False"
            assert res["char_reference_count"] == 1, f"{label}: char_reference_count must be 1"

        # --- Negative Gate 1: selfie mode ---
        llm = StubLLMClient(
            outputs=[
                "1girl, solo, selfie, looking at viewer, silver long hair, amber eyes, cat ears, cozy room"
            ]
        )
        res_selfie = await generate_image_for_message(
            db=db,
            llm_client=llm,
            image_gen_service=image_gen_service,
            timeline_service=timeline,
            ws_hub=ws_hub,
            message_id=int(msg_char_a["id"]),
            mode="selfie",
            companion_char_ids=[],
        )
        _assert_single_primary_only(0, res_selfie, "gate1_selfie")

        # --- Negative Gate 2: solo_scene (even if LLM falsely claims includes_protagonist=True) ---
        llm.reset_queue(
            [
                json.dumps(
                    {
                        "framing_mode": "solo_scene",
                        "includes_protagonist": True,
                        "prompt": "1girl, solo, silver long hair, reading book by window",
                        "char_captions": [],
                    }
                )
            ]
        )
        res_solo = await generate_image_for_message(
            db=db,
            llm_client=llm,
            image_gen_service=image_gen_service,
            timeline_service=timeline,
            ws_hub=ws_hub,
            message_id=int(msg_char_a["id"]),
            mode="scene",
            companion_char_ids=[],
        )
        assert res_solo["includes_protagonist"] is False
        _assert_single_primary_only(1, res_solo, "gate2_solo_scene")

        # --- Negative Gate 3: pov_hands (even if LLM falsely claims includes_protagonist=True) ---
        llm.reset_queue(
            [
                json.dumps(
                    {
                        "framing_mode": "pov_hands",
                        "includes_protagonist": True,
                        "prompt": "pov, pov hands, headpat, 1girl, silver long hair, blushing, looking up",
                        "char_captions": [],
                    }
                )
            ]
        )
        res_pov = await generate_image_for_message(
            db=db,
            llm_client=llm,
            image_gen_service=image_gen_service,
            timeline_service=timeline,
            ws_hub=ws_hub,
            message_id=int(msg_char_a["id"]),
            mode="scene",
            companion_char_ids=[],
        )
        assert res_pov["includes_protagonist"] is False
        _assert_single_primary_only(2, res_pov, "gate3_pov_hands")

        # --- Negative Gate 4: Same-room NPC companion two_person (includes_protagonist=False) ---
        llm.reset_queue(
            [
                json.dumps(
                    {
                        "framing_mode": "two_person",
                        "includes_protagonist": False,
                        "prompt": "2girls, sitting on sofa, drinking tea, warm living room",
                        "char_captions": [
                            {"char_caption": "1girl, silver long hair, cat ears", "centers": [{"x": 0.35, "y": 0.5}]},
                            {"char_caption": "1girl, short brown hair, green eyes", "centers": [{"x": 0.65, "y": 0.5}]},
                        ],
                    }
                )
            ]
        )
        res_npc = await generate_image_for_message(
            db=db,
            llm_client=llm,
            image_gen_service=image_gen_service,
            timeline_service=timeline,
            ws_hub=ws_hub,
            message_id=int(msg_char_a["id"]),
            mode="scene",
            companion_char_ids=["char_b"],
        )
        assert res_npc["includes_protagonist"] is False
        _assert_single_primary_only(3, res_npc, "gate4_npc_two_person")

        # --- Negative Gate 5: enable_user_char_reference=False ---
        await image_gen_service.update_config({"nai_native": {"enable_user_char_reference": False}})
        llm.reset_queue(
            [
                json.dumps(
                    {
                        "framing_mode": "two_person",
                        "includes_protagonist": True,
                        "prompt": "2girls, hugging, smiling, upper body, warm living room",
                        "char_captions": [
                            {"char_caption": "1girl, silver long hair, cat ears", "centers": [{"x": 0.35, "y": 0.5}]},
                            {"char_caption": "1girl, short dark hair, glasses", "centers": [{"x": 0.65, "y": 0.5}]},
                        ],
                    }
                )
            ]
        )
        res_disabled = await generate_image_for_message(
            db=db,
            llm_client=llm,
            image_gen_service=image_gen_service,
            timeline_service=timeline,
            ws_hub=ws_hub,
            message_id=int(msg_char_a["id"]),
            mode="scene",
            companion_char_ids=[],
        )
        assert res_disabled["includes_protagonist"] is True
        _assert_single_primary_only(4, res_disabled, "gate5_switch_off")

        # --- Positive Case A: scene + two_person + includes_protagonist=True + switch ON + primary HAS ref ---
        await image_gen_service.update_config({"nai_native": {"enable_user_char_reference": True}})
        llm.reset_queue(
            [
                json.dumps(
                    {
                        "framing_mode": "two_person",
                        "includes_protagonist": True,
                        "prompt": "2girls, hugging, smiling, upper body, warm living room",
                        "char_captions": [
                            {"char_caption": "1girl, silver long hair, cat ears", "centers": [{"x": 0.35, "y": 0.5}]},
                            {"char_caption": "1girl, short dark hair, glasses", "centers": [{"x": 0.65, "y": 0.5}]},
                        ],
                    }
                )
            ]
        )
        res_pos_dual = await generate_image_for_message(
            db=db,
            llm_client=llm,
            image_gen_service=image_gen_service,
            timeline_service=timeline,
            ws_hub=ws_hub,
            message_id=int(msg_char_a["id"]),
            mode="scene",
            companion_char_ids=[],
        )
        params_dual = recorded_wire[5]["parameters"]
        dual_imgs = params_dual["director_reference_images"]
        assert len(dual_imgs) == 2
        w0, h0 = _decode_wire_ref_dimensions(dual_imgs[0])
        w1, h1 = _decode_wire_ref_dimensions(dual_imgs[1])
        assert w0 is not None and h0 is not None and w0 < h0, "index 0 must be portrait primary_char_ref"
        assert w1 is not None and h1 is not None and w1 > h1, "index 1 must be landscape user_ref"
        assert res_pos_dual["user_reference_included"] is True
        assert res_pos_dual["char_reference_count"] == 2
        assert res_pos_dual["includes_protagonist"] is True

        row_dual = await db.fetchone(
            "SELECT params_json FROM generated_images WHERE id = ?",
            (res_pos_dual["attachment"]["asset_id"],),
        )
        assert row_dual is not None
        persisted_dual = json.loads(row_dual["params_json"])
        assert persisted_dual["user_reference_included"] is True
        assert persisted_dual["char_reference_count"] == 2
        assert persisted_dual["includes_protagonist"] is True

        # --- Positive Case B: primary char has NO ref -> passes [user_ref] alone ---
        llm.reset_queue(
            [
                json.dumps(
                    {
                        "framing_mode": "two_person",
                        "includes_protagonist": True,
                        "prompt": "2girls, hugging, warm kitchen",
                        "char_captions": [
                            {"char_caption": "1girl, blonde bob hair, blue eyes", "centers": [{"x": 0.35, "y": 0.5}]},
                            {"char_caption": "1girl, short dark hair, glasses", "centers": [{"x": 0.65, "y": 0.5}]},
                        ],
                    }
                )
            ]
        )
        res_pos_user_only = await generate_image_for_message(
            db=db,
            llm_client=llm,
            image_gen_service=image_gen_service,
            timeline_service=timeline,
            ws_hub=ws_hub,
            message_id=int(msg_char_no_ref["id"]),
            mode="scene",
            companion_char_ids=[],
        )
        params_user_only = recorded_wire[6]["parameters"]
        only_imgs = params_user_only["director_reference_images"]
        assert len(only_imgs) == 1
        wu, hu = _decode_wire_ref_dimensions(only_imgs[0])
        assert wu is not None and hu is not None and wu > hu, "sole reference must be landscape user_ref"
        assert res_pos_user_only["user_reference_included"] is True
        assert res_pos_user_only["char_reference_count"] == 1
        assert res_pos_user_only["includes_protagonist"] is True
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_resolve_includes_protagonist_fail_closed_with_same_room_companion_and_e2e_wire(
    tmp_path: Path,
) -> None:
    """[STUB LLM & HTTP] When a same-room NPC companion exists and LLM omits ``includes_protagonist``,
    companion/group/ambiguous cues fail closed (False, no user ref on wire), while explicit
    protagonist interaction cues still resolve True and append ``[primary_char_ref, user_ref]``.
    """
    cfg = Settings(data_dir=tmp_path / "data", admin_password=TEST_PASSWORD)
    cfg.ensure_data_dirs()
    db = await _create_migrated_db(cfg.db_path)

    recorded_wire: list[dict[str, Any]] = []
    transport = _make_nai_stub_transport(recorded_payloads=recorded_wire)
    ws_hub = RecordingWSHub()

    primary_portrait_png = _make_png(24, 36, (215, 90, 100))
    user_landscape_png = _make_png(36, 24, (50, 145, 235))

    try:
        primary_ref_id = "ref_char_a_fc"
        (cfg.character_assets_dir / f"{primary_ref_id}.png").write_bytes(primary_portrait_png)
        await _seed_room_cast(db, primary_ref_asset_id=primary_ref_id)

        # Add same-room NPC companion "林知夏" (alias "知夏") in home_living
        now = utc_now_iso()
        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO characters (
                  id, name, aliases_json, ref_image_asset_id, appearance_tags,
                  short_bio, persona_text, default_routine_json, sort_order, enabled,
                  created_at, updated_at
                )
                VALUES (?, ?, ?, NULL, ?, ?, ?, '{}', 5, 1, ?, ?)
                """,
                (
                    "char_zhixia",
                    "林知夏",
                    '["知夏"]',
                    "dark blue long hair, violet eyes",
                    "爱喝桂花乌龙的插画师",
                    "<Role_Profile>\n姓名：林知夏\n外貌：深蓝长发，紫眸。\n</Role_Profile>",
                    now,
                    now,
                ),
            )
            await conn.execute(
                """
                INSERT INTO character_states (
                  character_id, room_id, activity_text, sleep_state, energy,
                  mood_joy, input_epoch, mood_updated_at, updated_at
                )
                VALUES ('char_zhixia', 'home_living', '在客厅喝茶', 'awake', 85, 8.0, 1, ?, ?)
                """,
                (now, now),
            )

        zhixia_row = await db.fetchone("SELECT * FROM characters WHERE id = 'char_zhixia'")
        assert zhixia_row is not None
        zhixia_char = dict(zhixia_row)
        user_persona = {
            "name": "林阳",
            "description": "短发眼镜、藏青色针织开衫。",
            "appearance_tags": "1girl, short dark hair, rectangular glasses, navy cardigan",
        }

        # --- Direct unit checks on _resolve_includes_protagonist (LLM omitted includes_protagonist=None) ---
        inc_named, reason_named = _resolve_includes_protagonist(
            mode="scene",
            framing_mode="two_person",
            raw_includes_protagonist=None,
            companion_chars=[zhixia_char],
            target_text="和知夏开心地抱在一起。",
            recent_messages=[{"sender_type": "user", "content": "画一张你和知夏拥抱的图"}],
            user_persona=user_persona,
        )
        assert inc_named is False
        assert reason_named == "inferred_companion_active"

        inc_group, reason_group = _resolve_includes_protagonist(
            mode="scene",
            framing_mode="two_person",
            raw_includes_protagonist=None,
            companion_chars=[zhixia_char],
            target_text="两人紧紧相拥。",
            recent_messages=[{"sender_type": "user", "content": "画一张你们拥抱的图"}],
            user_persona=user_persona,
        )
        assert inc_group is False
        assert reason_group == "inferred_companion_present_fail_closed"

        inc_ambient, reason_ambient = _resolve_includes_protagonist(
            mode="scene",
            framing_mode="two_person",
            raw_includes_protagonist=None,
            companion_chars=[zhixia_char],
            target_text="午后阳光洒进客厅，茶壶冒着热气。",
            recent_messages=[{"sender_type": "user", "content": "客厅今天好安静"}],
            user_persona=user_persona,
        )
        assert inc_ambient is False
        assert reason_ambient == "inferred_companion_present_fail_closed"

        inc_hug, reason_hug = _resolve_includes_protagonist(
            mode="scene",
            framing_mode="two_person",
            raw_includes_protagonist=None,
            companion_chars=[zhixia_char],
            target_text="扑进怀里蹭了蹭。",
            recent_messages=[{"sender_type": "user", "content": "过来抱抱"}],
            user_persona=user_persona,
        )
        assert inc_hug is True
        assert reason_hug == "inferred_protagonist_interaction_cue"

        inc_kiss, reason_kiss = _resolve_includes_protagonist(
            mode="scene",
            framing_mode="two_person",
            raw_includes_protagonist=None,
            companion_chars=[zhixia_char],
            target_text="凑近轻轻亲了你一下，知夏在旁边假装没看见。",
            recent_messages=[{"sender_type": "user", "content": "怎么啦"}],
            user_persona=user_persona,
        )
        assert inc_kiss is True
        assert reason_kiss == "inferred_protagonist_interaction_cue"

        # --- End-to-end wire verification via generate_image_for_message ---
        saved_user_ref = save_user_asset(cfg.user_assets_dir, user_landscape_png, filename="user_fc.png")
        await db.set_config(
            "user_persona",
            {
                **user_persona,
                "ref_image_asset_id": saved_user_ref.asset_id,
                "ref_image_etag": saved_user_ref.etag,
            },
        )
        secrets = SecretManager(cfg.secret_path)
        image_gen_service = ImageGenService(db=db, settings=cfg, secrets=secrets, transport=transport)
        await image_gen_service.update_config(
            {
                "enabled": True,
                "active_backend": "nai_native",
                "nai_native": {
                    "base_url": "https://relay-b.example.com",
                    "api_key": "pst-fail-closed-key-0001",
                    "model": "nai-diffusion-5-full",
                    "protocol_mode": "native_ai",
                    "proxy_url": "",
                    "enable_char_reference": True,
                    "enable_user_char_reference": True,
                },
            }
        )
        timeline = TimelineService(db=db, settings=cfg)
        llm = StubLLMClient()

        # Use isolated room_key per scenario so recent_messages never cross-contaminate
        e2e_scenarios = [
            ("named_companion_hug", "画一张你和知夏拥抱的图", "和知夏开心地抱在一起。", False),
            ("group_pronoun_hug", "画一张你们拥抱的图", "两人紧紧相拥。", False),
            ("ambient_living_room", "客厅今天好安静", "午后阳光洒进客厅，茶壶冒着热气。", False),
            ("protagonist_hug_cue", "过来抱抱", "扑进怀里蹭了蹭。", True),
            ("target_kissed_you", "怎么啦", "凑近轻轻亲了你一下，知夏在旁边假装没看见。", True),
        ]

        for wire_idx, (label, user_msg_text, char_msg_text, expect_protagonist) in enumerate(e2e_scenarios):
            room_key = f"room:home_living:{label}"
            await timeline.append_message(
                channel="in_person",
                room_key=room_key,
                room_id="home_living",
                sender_type="user",
                sender_id="user",
                visible_char_ids=["char_a", "char_zhixia"],
                content=user_msg_text,
            )
            char_msg = await timeline.append_message(
                channel="in_person",
                room_key=room_key,
                room_id="home_living",
                sender_type="character",
                sender_id="char_a",
                visible_char_ids=["char_a", "char_zhixia"],
                content=char_msg_text,
            )
            # LLM JSON intentionally omits `includes_protagonist` to exercise deterministic fallback
            llm.reset_queue(
                [
                    json.dumps(
                        {
                            "framing_mode": "two_person",
                            "prompt": "2girls, hugging, smiling, upper body, warm living room",
                            "char_captions": [],
                        },
                        ensure_ascii=False,
                    )
                ]
            )
            res = await generate_image_for_message(
                db=db,
                llm_client=llm,
                image_gen_service=image_gen_service,
                timeline_service=timeline,
                ws_hub=ws_hub,
                message_id=int(char_msg["id"]),
                mode="scene",
                companion_char_ids=["char_zhixia"],
            )

            wire_imgs = recorded_wire[wire_idx]["parameters"]["director_reference_images"]
            assert res["includes_protagonist"] is expect_protagonist, f"{label}: unexpected includes_protagonist"
            assert res["user_reference_included"] is expect_protagonist, f"{label}: unexpected user_reference_included"
            if expect_protagonist:
                assert len(wire_imgs) == 2, f"{label}: expected [primary_char_ref, user_ref]"
                w0, h0 = _decode_wire_ref_dimensions(wire_imgs[0])
                w1, h1 = _decode_wire_ref_dimensions(wire_imgs[1])
                assert w0 is not None and h0 is not None and w0 < h0
                assert w1 is not None and h1 is not None and w1 > h1
            else:
                assert len(wire_imgs) == 1, f"{label}: fail-closed must NOT append user ref"
                w0, h0 = _decode_wire_ref_dimensions(wire_imgs[0])
                assert w0 is not None and h0 is not None and w0 < h0
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_build_protagonist_caption_tokens_filters_cjk_dirty_tags_from_char_captions(
    tmp_path: Path,
) -> None:
    """[STUB LLM] Manually entered Chinese/non-ASCII dirty tags in ``user_persona.appearance_tags`` are
    stripped by ``_build_protagonist_caption_tokens`` and never leak into NAI ``char_captions[1]``.
    """
    # 1) Direct unit tests: mixed Chinese + English (with & without subject tag) and pure Chinese fallback
    mixed_boy = _build_protagonist_caption_tokens(
        {
            "name": "林阳",
            "description": "",
            "appearance_tags": "1boy, 黑发, short black hair, 眼镜, dark eyes, 温柔气质",
        }
    )
    assert mixed_boy == ["1boy", "short black hair", "dark eyes"]
    assert all(tok.isascii() for tok in mixed_boy)

    mixed_girl_no_subject = _build_protagonist_caption_tokens(
        {
            "name": "林阳",
            "description": "女生，温柔",
            "appearance_tags": "黑短发, short dark hair, 黑框眼镜, rectangular glasses, navy cardigan",
        }
    )
    assert mixed_girl_no_subject == ["1girl", "short dark hair", "rectangular glasses", "navy cardigan"]
    assert all(tok.isascii() for tok in mixed_girl_no_subject)

    pure_cjk_fallback = _build_protagonist_caption_tokens(
        {
            "name": "林阳",
            "description": "",
            "appearance_tags": "男生，黑短发，黑框眼镜",
        }
    )
    assert set(pure_cjk_fallback) == {"1boy", "black hair", "short hair", "black-framed eyewear", "glasses"}
    assert all(tok.isascii() for tok in pure_cjk_fallback)

    # 2) End-to-end through compose_image_prompt_with_chat_main -> NaiNativeProvider._build_payload
    db = await _create_migrated_db(tmp_path / "cjk_filter.db")
    try:
        await db.set_config(
            "user_persona",
            {
                "name": "林阳",
                "description": "男生，黑发戴眼镜。",
                "appearance_tags": "1boy, 黑发, short black hair, 眼镜, dark eyes",
            },
        )
        chars = await _seed_room_cast(db)
        llm = StubLLMClient(
            outputs=[
                json.dumps(
                    {
                        "framing_mode": "two_person",
                        "includes_protagonist": True,
                        "prompt": "1girl, 1boy, hugging, smiling, upper body, cozy living room",
                        "char_captions": [],
                    },
                    ensure_ascii=False,
                )
            ]
        )

        composed = await compose_image_prompt_with_chat_main(
            db,
            llm,
            mode="scene",
            backend_type="nai_native",
            target_msg={"id": 201, "sender_id": "char_a", "content": "扑进你怀里抱紧！"},
            primary_char=chars["char_a"],
            recent_messages=[{"sender_type": "user", "content": "过来抱抱"}],
        )
        assert len(composed.char_captions) == 2
        protagonist_slot = composed.char_captions[1]["char_caption"]
        assert protagonist_slot == "1boy, short black hair, dark eyes"
        assert protagonist_slot.isascii()
        assert not any("\u4e00" <= ch <= "\u9fff" for ch in protagonist_slot)
        assert "黑发" not in protagonist_slot
        assert "眼镜" not in protagonist_slot

        # Confirm real NaiNativeProvider wire payload preserves clean ASCII char_captions[1]
        provider = NaiNativeProvider(
            base_url="https://image.novelai.net",
            api_key="pst-cjk-filter-check",
            model="nai-diffusion-5-full",
        )
        wire_payload, *_ = provider._build_payload(
            ImageGenRequest(
                prompt=composed.prompt,
                model="nai-diffusion-5-full",
                char_captions=composed.char_captions,
            )
        )
        wire_char_caps = wire_payload["parameters"]["v4_prompt"]["caption"]["char_captions"]
        assert len(wire_char_caps) == 2
        assert wire_char_caps[1]["char_caption"] == "1boy, short black hair, dark eyes"
        assert wire_char_caps[1]["char_caption"].isascii()
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 4. nai_native.py Multi-Ref Wire Protocol, Stepped 400/422 Fallback & Zero Retry
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["nai-diffusion-4-5-full", "nai-diffusion-5-full"])
async def test_nai_multi_ref_five_arrays_equal_length_and_v5_strict_int_types(model: str) -> None:
    """[STUB HTTP] V4.5 & V5 multi-ref payloads keep all 5 director_reference_* arrays strictly equal-length, with V5 strict ints."""
    recorded: list[dict[str, Any]] = []
    transport = _make_nai_stub_transport(recorded_payloads=recorded)
    primary_png = _make_png(24, 36, (210, 100, 110))
    user_png = _make_png(36, 24, (60, 140, 220))

    provider = NaiNativeProvider(
        base_url="https://relay-b.example.com",
        api_key="pst-multi-ref-wire-key",
        model=model,
        enable_char_reference=True,
        enable_user_char_reference=True,
        char_reference_strength=0.85,
        char_reference_fidelity=0.6,
        transport=transport,
    )
    req = ImageGenRequest(
        prompt="2girls, hugging, smiling, warm room",
        negative_prompt="lowres",
        model=model,
        reference_images=[(primary_png, "image/png"), (user_png, "image/png")],
        char_reference_strength_override=0.60,
        includes_protagonist=True,
        user_reference_included=True,
    )

    result = await provider.generate(req)
    assert len(recorded) == 1
    params = recorded[0]["parameters"]

    # All 5 director_reference_* arrays MUST exist and have identical length == 2
    lengths = {k: len(params[k]) for k in _DIRECTOR_REF_KEYS}
    assert lengths == {k: 2 for k in _DIRECTOR_REF_KEYS}, f"unequal director_reference array lengths: {lengths}"
    assert params["director_reference_strength_values"] == [0.6, 0.6]

    if "nai-diffusion-5" in model:
        sec_vals = params["director_reference_secondary_strength_values"]
        info_vals = params["director_reference_information_extracted"]
        assert sec_vals == [0, 0]
        assert info_vals == [1, 1]
        assert all(type(v) is int for v in sec_vals), f"V5 secondary_strength must be strict int: {[type(v) for v in sec_vals]}"
        assert all(type(v) is int for v in info_vals), f"V5 info_extracted must be strict int: {[type(v) for v in info_vals]}"
    else:
        assert params["director_reference_secondary_strength_values"] == [0.4, 0.4]
        assert params["director_reference_information_extracted"] == [1.0, 1.0]

    assert result.meta["char_reference_used"] is True
    assert result.meta["char_reference_count"] == 2
    assert result.meta["user_reference_included"] is True
    assert result.meta["user_reference_dropped_on_400"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize("reject_status", [400, 422])
async def test_nai_multi_ref_steps_down_to_single_primary_ref_on_400_or_422(reject_status: int) -> None:
    """[STUB HTTP] Multi-ref 400/422 first retries single primary ref ``prepared_refs[:1]`` with ``user_reference_dropped_on_400=True``."""
    recorded: list[dict[str, Any]] = []
    zip_ok = _make_zip([("image_0.png", _make_png(32, 48, (80, 180, 130)))])
    primary_png = _make_png(24, 36, (210, 90, 90))
    user_png = _make_png(36, 24, (50, 140, 230))

    def _responder(idx: int, _request: httpx.Request, _payload: dict[str, Any]) -> httpx.Response:
        if idx == 1:
            return httpx.Response(reject_status, json={"message": "multi-reference unsupported"})
        return httpx.Response(200, content=zip_ok, headers={"Content-Type": "application/zip"})

    provider = NaiNativeProvider(
        base_url="https://relay-b.example.com",
        api_key="pst-stepdown-key",
        model="nai-diffusion-5-full",
        enable_char_reference=True,
        enable_user_char_reference=True,
        transport=_make_nai_stub_transport(recorded_payloads=recorded, responder=_responder),
    )

    result = await provider.generate(
        ImageGenRequest(
            prompt="2girls, hugging, warm room",
            model="nai-diffusion-5-full",
            reference_images=[(primary_png, "image/png"), (user_png, "image/png")],
            char_reference_strength_override=0.60,
            includes_protagonist=True,
            user_reference_included=True,
        )
    )

    assert len(recorded) == 2
    p1 = recorded[0]["parameters"]
    p2 = recorded[1]["parameters"]
    assert {k: len(p1[k]) for k in _DIRECTOR_REF_KEYS} == {k: 2 for k in _DIRECTOR_REF_KEYS}
    assert {k: len(p2[k]) for k in _DIRECTOR_REF_KEYS} == {k: 1 for k in _DIRECTOR_REF_KEYS}

    # Verify the surviving single reference is the portrait primary ref (prepared_refs[:1])
    w, h = _decode_wire_ref_dimensions(p2["director_reference_images"][0])
    assert w is not None and h is not None and w < h

    assert result.meta["char_reference_used"] is True
    assert result.meta["char_reference_count"] == 1
    assert result.meta["char_reference_degraded"] is False
    assert result.meta["user_reference_dropped_on_400"] is True
    assert result.meta["user_reference_included"] is False


@pytest.mark.asyncio
async def test_nai_multi_ref_degrades_to_t2i_only_after_single_ref_also_rejected_400_422() -> None:
    """[STUB HTTP] Full ladder: multi-ref 400 -> single-ref bare_b64 422 -> single-ref data_uri 400 -> degraded_t2i."""
    recorded: list[dict[str, Any]] = []
    zip_ok = _make_zip([("image_0.png", _make_png(32, 48, (90, 120, 210)))])
    primary_png = _make_png(24, 36, (210, 90, 90))
    user_png = _make_png(36, 24, (50, 140, 230))

    def _responder(idx: int, _request: httpx.Request, _payload: dict[str, Any]) -> httpx.Response:
        if idx == 1:
            return httpx.Response(400, json={"message": "too many director_reference_images"})
        if idx == 2:
            return httpx.Response(422, json={"message": "director_reference unsupported on relay"})
        if idx == 3:
            return httpx.Response(400, json={"message": "data uri rejected"})
        return httpx.Response(200, content=zip_ok, headers={"Content-Type": "application/zip"})

    provider = NaiNativeProvider(
        base_url="https://relay-b.example.com",
        api_key="pst-full-ladder-key",
        model="nai-diffusion-4-5-full",
        protocol_mode="native_ai",
        enable_char_reference=True,
        enable_user_char_reference=True,
        transport=_make_nai_stub_transport(recorded_payloads=recorded, responder=_responder),
    )

    result = await provider.generate(
        ImageGenRequest(
            prompt="2girls, kissing, warm room",
            model="nai-diffusion-4-5-full",
            reference_images=[(primary_png, "image/png"), (user_png, "image/png")],
            includes_protagonist=True,
            user_reference_included=True,
        )
    )

    assert len(recorded) == 4
    # Call 1: 2 refs bare_b64; Call 2: 1 ref bare_b64; Call 3: 1 ref data_uri; Call 4: 0 refs (pure t2i)
    assert len(recorded[0]["parameters"]["director_reference_images"]) == 2
    assert len(recorded[1]["parameters"]["director_reference_images"]) == 1
    assert not recorded[1]["parameters"]["director_reference_images"][0].startswith("data:")
    assert len(recorded[2]["parameters"]["director_reference_images"]) == 1
    assert recorded[2]["parameters"]["director_reference_images"][0].startswith("data:image/")
    for key in _DIRECTOR_REF_KEYS:
        assert key not in recorded[3]["parameters"]

    assert result.meta["char_reference_used"] is False
    assert result.meta["char_reference_count"] == 0
    assert result.meta["char_reference_mode"] == "degraded_t2i"
    assert result.meta["char_reference_degraded"] is True
    assert result.meta["user_reference_dropped_on_400"] is True
    assert result.meta["user_reference_included"] is False
    assert "422" in str(result.meta["char_reference_degrade_reason"])
    assert "director_reference unsupported on relay" in str(result.meta["char_reference_degrade_reason"])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("fault_kind", "expected_code", "expected_status"),
    [
        ("read_timeout", "ERR_NAI_READ_TIMEOUT", 504),
        ("http_500", "ERR_NAI_UPSTREAM_ERROR", 502),
        ("http_504", "ERR_NAI_UPSTREAM_ERROR", 504),
    ],
)
async def test_nai_multi_ref_strictly_zero_retries_on_read_timeout_and_500(
    fault_kind: str,
    expected_code: str,
    expected_status: int,
) -> None:
    """[STUB HTTP] Anti-duplicate-billing: ReadTimeout / HTTP 500 / HTTP 504 trigger ZERO step-down retries and ZERO backup failover."""
    recorded: list[dict[str, Any]] = []
    recorded_urls: list[str] = []
    primary_png = _make_png(24, 36, (200, 90, 90))
    user_png = _make_png(36, 24, (60, 130, 220))

    def _responder(_idx: int, request: httpx.Request, _payload: dict[str, Any]) -> httpx.Response:
        if fault_kind == "read_timeout":
            raise httpx.ReadTimeout("simulated read timeout", request=request)
        if fault_kind == "http_500":
            return httpx.Response(500, json={"error": "internal server error"})
        return httpx.Response(504, json={"error": "gateway timeout"})

    provider = NaiNativeProvider(
        base_url="https://primary.nai.example",
        api_key="pst-primary-key-0001",
        model="nai-diffusion-5-full",
        enable_fallback=True,
        backup_base_url="https://backup.nai.example",
        backup_api_key="pst-backup-key-0002",
        enable_char_reference=True,
        enable_user_char_reference=True,
        transport=_make_nai_stub_transport(
            recorded_payloads=recorded,
            recorded_urls=recorded_urls,
            responder=_responder,
        ),
    )

    with pytest.raises(ImageGenError) as exc_info:
        await provider.generate(
            ImageGenRequest(
                prompt="2girls, hugging, warm room",
                model="nai-diffusion-5-full",
                reference_images=[(primary_png, "image/png"), (user_png, "image/png")],
                includes_protagonist=True,
                user_reference_included=True,
            )
        )

    assert exc_info.value.code == expected_code
    assert exc_info.value.status_code == expected_status
    assert exc_info.value.safe_to_failover is False
    # Strictly ONE attempt total: zero step-down, zero encoding retry, zero t2i degrade, zero backup failover
    assert len(recorded) == 1
    assert recorded_urls == ["https://primary.nai.example/ai/generate-image"]


# ---------------------------------------------------------------------------
# 5. ImageGenService: enable_user_char_reference Default, Validation & Persistence
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_image_gen_service_enable_user_char_reference_default_validation_and_persistence(
    tmp_path: Path,
) -> None:
    """``enable_user_char_reference`` defaults to False, rejects non-bools with 400, and persists across service restarts."""
    cfg = Settings(data_dir=tmp_path / "data", admin_password=TEST_PASSWORD)
    cfg.ensure_data_dirs()
    db = await _create_migrated_db(cfg.db_path)

    try:
        secrets = SecretManager(cfg.secret_path)
        svc = ImageGenService(db=db, settings=cfg, secrets=secrets)

        # Default is strictly False across config helpers, typed model, raw DB config, and public config
        assert default_image_gen_config()["nai_native"]["enable_user_char_reference"] is False
        assert NaiNativeConfig().enable_user_char_reference is False
        assert (await svc.get_raw_config())["nai_native"]["enable_user_char_reference"] is False
        assert (await svc.get_public_config())["nai_native"]["enable_user_char_reference"] is False

        # Non-boolean inputs MUST be rejected with HTTP 400 and leave persisted state untouched
        for bad_val in ("true", "false", "1", 1, 0, ["yes"], {"enabled": True}):
            with pytest.raises(AppError) as exc_info:
                await svc.update_config({"nai_native": {"enable_user_char_reference": bad_val}})
            assert exc_info.value.status_code == 400
            assert exc_info.value.code == "ERR_IMAGE_GEN_INVALID_CONFIG"
        assert (await svc.get_raw_config())["nai_native"]["enable_user_char_reference"] is False

        # Enable -> persists to DB and reads back True from a fresh ImageGenService instance
        updated_true = await svc.update_config({"nai_native": {"enable_user_char_reference": True}})
        assert updated_true["nai_native"]["enable_user_char_reference"] is True

        fresh_svc = ImageGenService(db=db, settings=cfg, secrets=secrets)
        assert (await fresh_svc.get_raw_config())["nai_native"]["enable_user_char_reference"] is True
        assert (await fresh_svc.get_public_config())["nai_native"]["enable_user_char_reference"] is True

        # Disable -> persists to DB and reads back False
        updated_false = await fresh_svc.update_config({"nai_native": {"enable_user_char_reference": False}})
        assert updated_false["nai_native"]["enable_user_char_reference"] is False
        assert (await svc.get_public_config())["nai_native"]["enable_user_char_reference"] is False
    finally:
        await db.close()


@_SKIP_WITHOUT_FASTAPI
def test_image_gen_rest_config_enable_user_char_reference_validation_and_roundtrip(
    tmp_path: Path,
) -> None:
    """Real FastAPI GET/PUT /api/image-gen/config validates and persists ``enable_user_char_reference``."""
    app, _holder = _build_system_fastapi_app(tmp_path)

    with TestClient(app) as client:
        headers = _login(client)

        init_cfg = client.get("/api/image-gen/config", headers=headers)
        assert init_cfg.status_code == 200
        assert init_cfg.json()["nai_native"]["enable_user_char_reference"] is False

        bad_resp = client.put(
            "/api/image-gen/config",
            json={"nai_native": {"enable_user_char_reference": "true"}},
            headers=headers,
        )
        assert bad_resp.status_code == 400
        assert bad_resp.json()["error"]["code"] == "ERR_IMAGE_GEN_INVALID_CONFIG"

        ok_resp = client.put(
            "/api/image-gen/config",
            json={"nai_native": {"enable_user_char_reference": True}},
            headers=headers,
        )
        assert ok_resp.status_code == 200
        assert ok_resp.json()["nai_native"]["enable_user_char_reference"] is True

        readback = client.get("/api/image-gen/config", headers=headers)
        assert readback.status_code == 200
        assert readback.json()["nai_native"]["enable_user_char_reference"] is True
