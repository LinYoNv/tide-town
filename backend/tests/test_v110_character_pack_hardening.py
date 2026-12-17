"""Hardening & regression tests for Tide Town v1.1.0 Character Pack (P1-02, P1-07, P1-08, P2):

- P1-02: Shared import/export budget validator — 78 wardrobe images pass roundtrip; 79+ images,
  oversized archive/single-image/JSON, >200 wardrobe, or >100 core cards raise 400 ERR_CHAR_PACK_EXPORT_LIMIT.
- P1-08: Explicit TTS export allowlist blocks nested secret dicts across both /export and /export-pack;
  export strips PNG `chara`/`ccv3` text chunks and JPEG EXIF metadata while keeping local disk files intact.
- P2: Post-IDAT PNG `tEXt`, `iTXt`, and `zTXt` chunks are parsed after full `img.load()`.
- P2: Valid 10~15 MiB SillyTavern PNGs proportionally downscale their avatar/ref instead of silently dropping it.
- P1-07: Failed character import unlinks ONLY the exact files created by that call, never deleting sibling staged files.
- P2: Concurrent imports deduplicate names inside `write_transaction()`; active-world & room resolution occur in-tx.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import struct
import zipfile
import zlib
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image, PngImagePlugin

from app.config import AppError, Settings
from app.db.database import utc_now_iso
from app.main import create_app
from app.world import character_pack
from app.world.character_assets import character_assets_dir
from app.world.character_pack import (
    CHAR_SINGLE_IMAGE_MAX_BYTES,
    CHAR_ZIP_MAX_FILES,
    ERR_CHAR_PACK_EXPORT_LIMIT,
    MAX_PACK_CORE_CARDS,
    MAX_PACK_WARDROBE_ITEMS,
    build_character_pack_zip,
    parse_sillytavern_png,
    sanitize_tts_config_for_export,
    unpack_character_pack_zip,
)

STRONG_PASSWORD = "PackHardening!Pass2026"


@pytest.fixture(autouse=True)
def _disable_bg_scheduler(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RP_TOWN_DISABLE_SCHEDULER", "1")


def _make_png(
    color: tuple[int, int, int] = (110, 165, 210),
    *,
    size: tuple[int, int] = (16, 16),
    text_chunks: dict[str, str] | None = None,
) -> bytes:
    img = Image.new("RGB", size, color)
    pnginfo = PngImagePlugin.PngInfo()
    for key, val in (text_chunks or {}).items():
        pnginfo.add_text(key, val)
    buf = io.BytesIO()
    img.save(buf, format="PNG", pnginfo=pnginfo)
    return buf.getvalue()


def _make_jpeg_with_exif(secret_desc: str = "SECRET_EXIF_CAMERA_NOTE") -> bytes:
    img = Image.new("RGB", (24, 16), (180, 120, 95))
    exif = img.getexif()
    exif[270] = secret_desc  # ImageDescription
    exif[274] = 6  # Orientation: rotate 90 CW
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif)
    raw = buf.getvalue()
    assert secret_desc.encode("ascii") in raw
    return raw


def _make_png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def _inject_post_idat_chunk(base_png: bytes, chunk_type: bytes, chunk_data: bytes) -> bytes:
    assert base_png[-8:-4] == b"IEND"
    prefix, iend = base_png[:-12], base_png[-12:]
    return prefix + _make_png_chunk(chunk_type, chunk_data) + iend


def _b64_json(obj: dict[str, Any]) -> str:
    return base64.b64encode(json.dumps(obj, ensure_ascii=False).encode("utf-8")).decode("ascii")


def _login(client: TestClient) -> dict[str, str]:
    resp = client.post(
        "/api/auth/login",
        json={
            "password": STRONG_PASSWORD,
            "device_name": "pytest-hardening",
            "device_type": "web",
            "issue_token": True,
        },
    )
    assert resp.status_code == 200, resp.text
    return {"Authorization": f"Bearer {resp.json()['token']}"}


def _run_on_client_loop(client: TestClient, coro_factory):
    portal = getattr(client, "portal", None)
    assert portal is not None
    return portal.call(coro_factory)


# ---------------------------------------------------------------------------
# 1. P1-02: Shared Import/Export Budget Validator (78 OK vs 79+ Rejected)
# ---------------------------------------------------------------------------


def test_p1_02_export_budget_matches_importer_limits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tiny_png = _make_png((80, 120, 160), size=(6, 6))
    base_char = {"name": "预算测试", "persona_text": "温和的室友"}

    # 78 wardrobe images + manifest.json + character.json = 80 files -> OK and re-importable!
    items_78 = [{"name": f"服饰{i}", "category": "outdoor", "description": f"描述{i}"} for i in range(78)]
    imgs_78 = {i: (tiny_png, "png") for i in range(78)}
    zip_80 = build_character_pack_zip(character=base_char, wardrobe_items=items_78, wardrobe_images=imgs_78)
    parsed_80 = unpack_character_pack_zip(zip_80)
    assert len(parsed_80.wardrobe_images) == 78

    # 79 wardrobe images -> 81 entries > CHAR_ZIP_MAX_FILES (80) -> explicit 400 ERR_CHAR_PACK_EXPORT_LIMIT!
    items_79 = [{"name": f"服饰{i}", "category": "outdoor", "description": f"描述{i}"} for i in range(79)]
    imgs_79 = {i: (tiny_png, "png") for i in range(79)}
    with pytest.raises(AppError) as exc_79:
        build_character_pack_zip(character=base_char, wardrobe_items=items_79, wardrobe_images=imgs_79)
    assert exc_79.value.status_code == 400
    assert exc_79.value.code == ERR_CHAR_PACK_EXPORT_LIMIT
    assert exc_79.value.detail["file_count"] == 81
    assert exc_79.value.detail["max_files"] == CHAR_ZIP_MAX_FILES

    # Avatar + ref + core_card.json + 76 wardrobe images = 81 files -> rejected!
    items_76 = [{"name": f"服饰{i}", "category": "outdoor", "description": f"描述{i}"} for i in range(76)]
    imgs_76 = {i: (tiny_png, "png") for i in range(76)}
    with pytest.raises(AppError) as exc_combo:
        build_character_pack_zip(
            character=base_char,
            wardrobe_items=items_76,
            avatar=(tiny_png, "png"),
            reference_images=[("ref_main", tiny_png, "png")],
            wardrobe_images=imgs_76,
            core_cards=[{"label": "称呼", "kind": "address", "content": "阿潮", "priority": 50}],
            include_core_card=True,
        )
    assert exc_combo.value.code == ERR_CHAR_PACK_EXPORT_LIMIT
    assert exc_combo.value.detail["file_count"] == 81

    # > MAX_PACK_WARDROBE_ITEMS (201) -> rejected
    items_201 = [{"name": f"服饰{i}", "category": "outdoor", "description": "desc"} for i in range(MAX_PACK_WARDROBE_ITEMS + 1)]
    with pytest.raises(AppError) as exc_w:
        build_character_pack_zip(character=base_char, wardrobe_items=items_201)
    assert exc_w.value.code == ERR_CHAR_PACK_EXPORT_LIMIT
    assert exc_w.value.detail["wardrobe_count"] == MAX_PACK_WARDROBE_ITEMS + 1

    # > MAX_PACK_CORE_CARDS (101) when include_core_card=True -> rejected
    cards_101 = [{"label": f"卡{i}", "kind": "profile", "content": "内容", "priority": 50} for i in range(MAX_PACK_CORE_CARDS + 1)]
    with pytest.raises(AppError) as exc_cc:
        build_character_pack_zip(character=base_char, wardrobe_items=[], core_cards=cards_101, include_core_card=True)
    assert exc_cc.value.code == ERR_CHAR_PACK_EXPORT_LIMIT
    assert exc_cc.value.detail["core_card_count"] == MAX_PACK_CORE_CARDS + 1

    # Uncompressed total > CHAR_ZIP_MAX_BYTES -> rejected (use runtime monkeypatch to stay fast & deterministic)
    noisy_png_buf = io.BytesIO()
    Image.frombytes("RGB", (64, 64), os.urandom(64 * 64 * 3)).save(noisy_png_buf, format="PNG")
    noisy_png = noisy_png_buf.getvalue()
    assert len(noisy_png) > 4096
    monkeypatch.setattr(character_pack, "CHAR_ZIP_MAX_BYTES", len(noisy_png) * 2)
    with pytest.raises(AppError) as exc_bytes:
        build_character_pack_zip(
            character=base_char,
            wardrobe_items=[{"name": f"图{i}", "category": "outdoor", "description": "d"} for i in range(3)],
            wardrobe_images={0: (noisy_png, "png"), 1: (noisy_png, "png"), 2: (noisy_png, "png")},
        )
    assert exc_bytes.value.code == ERR_CHAR_PACK_EXPORT_LIMIT
    monkeypatch.undo()

    # HTTP endpoint end-to-end: 79 wardrobe images in real DB -> HTTP 400 ERR_CHAR_PACK_EXPORT_LIMIT!
    app = create_app(Settings(data_dir=tmp_path / "budget_api", admin_password=STRONG_PASSWORD))
    with TestClient(app) as client:
        headers = _login(client)
        r_char = client.post(
            "/api/characters",
            json={"id": "char_big_wardrobe", "name": "大衣橱", "persona_text": "有很多衣服"},
            headers=headers,
        )
        assert r_char.status_code == 201

        # Upload 1 real wardrobe asset and attach it to 79 wardrobe items
        up_w = client.post(
            "/api/wardrobe/assets",
            files={"file": ("outfit.png", tiny_png, "image/png")},
            headers=headers,
        )
        assert up_w.status_code == 200
        w_aid = up_w.json()["asset_id"]
        w_etag = up_w.json()["etag"]

        async def _seed_79_items() -> None:
            now_iso = utc_now_iso()
            async with app.state.container.db.write_transaction() as conn:
                for idx in range(79):
                    await conn.execute(
                        """
                        INSERT INTO wardrobe_items (
                          id, character_id, name, category, description, visual_tags,
                          seasons_json, weather_tags_json, image_asset_id, image_etag,
                          source, is_favorite, wear_count, archived, created_at, updated_at
                        )
                        VALUES (?, 'char_big_wardrobe', ?, 'outdoor', ?, '', '[]', '[]', ?, ?, 'user', 0, 0, 0, ?, ?)
                        """,
                        (f"wi_lim_{idx:03d}", f"衣橱项{idx}", f"描述{idx}", w_aid, w_etag, now_iso, now_iso),
                    )

        _run_on_client_loop(client, _seed_79_items)

        resp_limit = client.get("/api/characters/char_big_wardrobe/export-pack", headers=headers)
        assert resp_limit.status_code == 400
        body = resp_limit.json()
        assert body["error"]["code"] == ERR_CHAR_PACK_EXPORT_LIMIT
        assert body["error"]["detail"]["max_files"] == CHAR_ZIP_MAX_FILES


# ---------------------------------------------------------------------------
# 2. P1-08: Explicit TTS Allowlist + Export PNG/JPEG Metadata Stripping
# ---------------------------------------------------------------------------


def test_p1_08_tts_allowlist_and_image_metadata_stripping_on_export(tmp_path: Path) -> None:
    # Direct unit test on sanitize_tts_config_for_export
    raw_dirty_tts = {
        "speed": 1.12,
        "volume": -2.5,
        "temperature": 0.75,
        "top_p": 0.9,
        "strip_narration": True,
        "narration_patterns": ["（.*?）", "\\*.*?\\*"],
        "model": "s2.1-pro",
        "model_id": "s2.1-pro",
        "format": "ogg",
        "api_key": "sk-top-level-secret",
        "provider_opts": {"api_key": "sk-nested-secret-999", "auth_token": "tok-nested-888"},
        "custom_nested": {"deep": {"password": "pw-nested-777"}, "note": "arbitrary"},
        "text_filter": {
            "enabled": True,
            "strip_cn_parens": True,
            "custom_regexes": ["\\[SYS\\]"],
            "nested_secret": "SHOULD_NOT_EXPORT",
            "unknown_flag": "drop_me",
        },
    }
    clean_tts = sanitize_tts_config_for_export(raw_dirty_tts)
    assert clean_tts == {
        "speed": 1.12,
        "volume": -2.5,
        "temperature": 0.75,
        "top_p": 0.9,
        "strip_narration": True,
        "narration_patterns": ["（.*?）", "\\*.*?\\*"],
        "model": "s2.1-pro",
        "model_id": "s2.1-pro",
        "format": "ogg",
        "text_filter": {
            "enabled": True,
            "strip_cn_parens": True,
            "custom_regexes": ["\\[SYS\\]"],
        },
    }
    dumped = json.dumps(clean_tts, ensure_ascii=False)
    for forbidden in ("sk-top-level", "sk-nested-secret", "tok-nested", "pw-nested", "provider_opts", "SHOULD_NOT_EXPORT", "unknown_flag"):
        assert forbidden not in dumped

    # Full HTTP end-to-end:
    # 1) Import SillyTavern PNG carrying sensitive original `chara` & `ccv3` metadata
    # 2) Attach a JPEG wardrobe photo carrying EXIF secret description
    # 3) Inject nested secret dict into DB tts_config_json
    # 4) Verify PUT rejects nested secret keys
    # 5) Export JSON & ZIP: verify zero nested secrets, zero `chara`/`ccv3`/EXIF in exported images,
    #    AND local original disk files remain untouched!
    app = create_app(Settings(data_dir=tmp_path / "privacy_api", admin_password=STRONG_PASSWORD))
    with TestClient(app) as client:
        headers = _login(client)

        st_v3_card = {
            "spec": "chara_card_v3",
            "data": {
                "name": "汐月",
                "description": "ORIGINAL_ST_SECRET_DESCRIPTION_TEXT",
                "creator_notes": "ORIGINAL_CREATOR_PRIVATE_NOTE",
            },
        }
        st_png = _make_png(
            (135, 175, 220),
            size=(20, 20),
            text_chunks={"chara": _b64_json(st_v3_card), "ccv3": _b64_json(st_v3_card)},
        )
        imp = client.post(
            "/api/characters/import-card",
            files={"file": ("xiyue.png", st_png, "image/png")},
            headers=headers,
        )
        assert imp.status_code == 201, imp.text
        char_id = imp.json()["character"]["id"]
        ref_aid = imp.json()["character"]["ref_image_asset_id"]
        assert ref_aid

        # Edit character persona to remove original ST text & verify PUT rejects nested TTS secrets
        r_upd = client.put(
            f"/api/characters/{char_id}",
            json={"persona_text": "全新改写后的公开设定", "short_bio": "简洁公开简介"},
            headers=headers,
        )
        assert r_upd.status_code == 200

        r_nested_bad = client.put(
            f"/api/characters/{char_id}",
            json={"tts_config": {"speed": 1.0, "nested": {"api_key": "sk-reject-me"}}},
            headers=headers,
        )
        assert r_nested_bad.status_code == 400
        assert r_nested_bad.json()["error"]["code"] == "ERR_INVALID_TTS_CONFIG"

        # Simulate legacy/dirty nested secret already in DB tts_config_json
        async def _seed_dirty_tts() -> None:
            await app.state.container.db.execute_write(
                "UPDATE characters SET tts_config_json = ? WHERE id = ?",
                (json.dumps(raw_dirty_tts, ensure_ascii=False), char_id),
            )

        _run_on_client_loop(client, _seed_dirty_tts)

        # Attach JPEG wardrobe image with EXIF secret description
        exif_jpg = _make_jpeg_with_exif("SECRET_WARDROBE_EXIF_GPS_NOTE")
        up_w = client.post(
            "/api/wardrobe/assets",
            files={"file": ("coat.jpg", exif_jpg, "image/jpeg")},
            headers=headers,
        )
        assert up_w.status_code == 200
        w_resp = client.post(
            "/api/wardrobe/items",
            json={
                "character_id": char_id,
                "name": "焦糖色风衣",
                "category": "outdoor",
                "description": "经典双排扣风衣",
                "image_asset_id": up_w.json()["asset_id"],
                "image_etag": up_w.json()["etag"],
            },
            headers=headers,
        )
        assert w_resp.status_code == 201

        # Verify JSON /export strips nested TTS secrets
        exp_json = client.get(f"/api/characters/{char_id}/export", headers=headers)
        assert exp_json.status_code == 200
        exp_json_text = exp_json.text
        assert "sk-nested-secret-999" not in exp_json_text
        assert "tok-nested-888" not in exp_json_text
        assert "provider_opts" not in exp_json_text
        assert exp_json.json()["character"]["tts_config"]["speed"] == 1.12

        # Verify ZIP /export-pack strips nested TTS secrets AND PNG/JPEG metadata
        exp_zip = client.get(f"/api/characters/{char_id}/export-pack", headers=headers)
        assert exp_zip.status_code == 200
        with zipfile.ZipFile(io.BytesIO(exp_zip.content), "r") as zf:
            char_json_raw = zf.read("character.json").decode("utf-8")
            assert "sk-nested-secret-999" not in char_json_raw
            assert "provider_opts" not in char_json_raw
            assert "ORIGINAL_ST_SECRET_DESCRIPTION_TEXT" not in char_json_raw

            exported_avatar = zf.read("avatar.png")
            exported_ref = zf.read("reference_images/ref_main.png")
            exported_wardrobe_jpg = zf.read("wardrobe/item_0.jpg")

            # Zero chara/ccv3 chunks in exported PNGs!
            for png_bytes in (exported_avatar, exported_ref):
                assert b"chara" not in png_bytes
                assert b"ccv3" not in png_bytes
                with Image.open(io.BytesIO(png_bytes)) as im:
                    im.load()
                    assert im.size == (20, 20)
                    assert not getattr(im, "text", {})

            # Zero EXIF secret in exported JPEG & orientation transposed cleanly (24x16 -> 16x24)!
            assert b"SECRET_WARDROBE_EXIF_GPS_NOTE" not in exported_wardrobe_jpg
            with Image.open(io.BytesIO(exported_wardrobe_jpg)) as jim:
                jim.load()
                assert jim.size == (16, 24)
                assert len(jim.getexif()) == 0

        # Confirm local original PNG on disk was NEVER modified
        local_ref_path = character_assets_dir(app.state.container.settings) / f"{ref_aid}.png"
        assert local_ref_path.is_file()
        assert local_ref_path.read_bytes() == st_png


# ---------------------------------------------------------------------------
# 3. P2: Post-IDAT PNG Text Chunks (`tEXt`, `iTXt`, `zTXt`)
# ---------------------------------------------------------------------------


def test_p2_sillytavern_png_post_idat_text_itxt_and_ztxt_chunks(tmp_path: Path) -> None:
    base_png = _make_png((50, 90, 140), size=(12, 12))

    card_v2 = {
        "spec": "chara_card_v2",
        "data": {"name": "后置区块V2", "description": "位于 IDAT 之后的合法 tEXt 角色卡"},
    }
    card_v3 = {
        "spec": "chara_card_v3",
        "data": {"name": "后置区块V3", "description": "位于 IDAT 之后的合法 iTXt V3 角色卡"},
    }
    card_ztxt = {
        "spec": "chara_card_v2",
        "data": {"name": "后置压缩块", "description": "位于 IDAT 之后的合法 zTXt 角色卡"},
    }

    # 1) post-IDAT tEXt
    b64_v2 = _b64_json(card_v2).encode("latin1")
    png_text = _inject_post_idat_chunk(base_png, b"tEXt", b"chara\x00" + b64_v2)
    p_text = parse_sillytavern_png(png_text, filename="post_text.png")
    assert p_text.source_format == "st_v2"
    assert p_text.character["name"] == "后置区块V2"
    assert "合法 tEXt" in p_text.character["persona_text"]
    assert p_text.avatar is not None

    # 2) pre-IDAT stale chara + post-IDAT ccv3 iTXt -> post-IDAT ccv3 MUST win!
    pre_stale_png = _make_png(
        (50, 90, 140),
        size=(12, 12),
        text_chunks={"chara": _b64_json({"spec": "chara_card_v2", "data": {"name": "旧占位", "description": "旧"}})},
    )
    itxt_payload = b"ccv3\x00\x00\x00\x00\x00" + _b64_json(card_v3).encode("utf-8")
    png_itxt = _inject_post_idat_chunk(pre_stale_png, b"iTXt", itxt_payload)
    p_itxt = parse_sillytavern_png(png_itxt, filename="post_itxt.png")
    assert p_itxt.source_format == "st_v3"
    assert p_itxt.character["name"] == "后置区块V3"
    assert "合法 iTXt V3" in p_itxt.character["persona_text"]
    assert p_itxt.avatar is not None

    # 3) post-IDAT zTXt
    ztxt_payload = b"chara\x00\x00" + zlib.compress(_b64_json(card_ztxt).encode("latin1"))
    png_ztxt = _inject_post_idat_chunk(base_png, b"zTXt", ztxt_payload)
    p_ztxt = parse_sillytavern_png(png_ztxt, filename="post_ztxt.png")
    assert p_ztxt.source_format == "st_v2"
    assert p_ztxt.character["name"] == "后置压缩块"
    assert p_ztxt.avatar is not None

    # End-to-end HTTP import of post-IDAT iTXt card
    app = create_app(Settings(data_dir=tmp_path / "post_idat_api", admin_password=STRONG_PASSWORD))
    with TestClient(app) as client:
        headers = _login(client)
        r = client.post(
            "/api/characters/import-card",
            files={"file": ("post_itxt.png", png_itxt, "image/png")},
            headers=headers,
        )
        assert r.status_code == 201, r.text
        assert r.json()["source_format"] == "st_v3"
        assert r.json()["character"]["name"] == "后置区块V3"
        assert r.json()["character"]["ref_image_asset_id"]


# ---------------------------------------------------------------------------
# 4. P2: 10~15 MiB SillyTavern PNG Auto-Downscales Avatar Instead of Dropping
# ---------------------------------------------------------------------------


def test_p2_oversized_sillytavern_png_avatar_is_resized_not_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Build an authentic noisy RGB PNG (512x384 -> ~590 KiB), then simulate a 10~15 MiB band
    # by setting CHAR_SINGLE_IMAGE_MAX_BYTES below its size and ST_PNG_MAX_BYTES above its size.
    raw_pixels = os.urandom(512 * 384 * 3)
    img = Image.frombytes("RGB", (512, 384), raw_pixels)
    card = {
        "spec": "chara_card_v2",
        "data": {"name": "高清卡面", "description": "12 MiB 高清 SillyTavern 卡面"},
    }
    pnginfo = PngImagePlugin.PngInfo()
    pnginfo.add_text("chara", _b64_json(card))
    buf = io.BytesIO()
    img.save(buf, format="PNG", pnginfo=pnginfo)
    big_st_png = buf.getvalue()
    assert len(big_st_png) > 200_000

    # Set ceiling to 35% of raw size so iterative proportional downscale MUST run!
    simulated_asset_limit = int(len(big_st_png) * 0.35)
    monkeypatch.setattr(character_pack, "CHAR_SINGLE_IMAGE_MAX_BYTES", simulated_asset_limit)
    monkeypatch.setattr(character_pack, "ST_PNG_MAX_BYTES", len(big_st_png) + 64 * 1024)

    parsed = parse_sillytavern_png(big_st_png, filename="big_st_card.png")
    assert parsed.character["name"] == "高清卡面"
    assert parsed.avatar is not None
    assert parsed.reference_image is not None
    assert len(parsed.avatar.data) <= simulated_asset_limit
    assert parsed.avatar.sha256 == parsed.reference_image.sha256
    # Verify decoded avatar stays valid and preserves ~4:3 aspect ratio
    with Image.open(io.BytesIO(parsed.avatar.data)) as out_im:
        w, h = out_im.size
        assert w > 0 and h > 0
        assert abs((w / h) - (512 / 384)) < 0.05


# ---------------------------------------------------------------------------
# 5. P1-07: Failed Import Deletes ONLY Its Own Staged Files (Sibling Safe!)
# ---------------------------------------------------------------------------


def test_p1_07_failed_import_deletes_only_own_staged_assets_preserving_siblings(tmp_path: Path) -> None:
    app = create_app(Settings(data_dir=tmp_path / "rollback_isolation", admin_password=STRONG_PASSWORD))

    with TestClient(app) as client:
        headers = _login(client)
        settings = app.state.container.settings
        char_dir = character_assets_dir(settings)
        wardrobe_dir = settings.wardrobe_assets_dir
        char_dir.mkdir(parents=True, exist_ok=True)
        wardrobe_dir.mkdir(parents=True, exist_ok=True)

        # Simulate another concurrent operation having staged unreferenced assets not yet committed to DB
        sibling_char_file = char_dir / "ca_aabbccdd11223344.png"
        sibling_wardrobe_file = wardrobe_dir / "wa_aabbccdd11223344.png"
        sibling_png = _make_png((20, 200, 100), size=(8, 8))
        sibling_char_file.write_bytes(sibling_png)
        sibling_wardrobe_file.write_bytes(sibling_png)

        # Build a valid character pack ZIP with avatar, ref image, and wardrobe image
        av_png = _make_png((200, 40, 40), size=(10, 10))
        ref_png = _make_png((40, 40, 200), size=(10, 10))
        w_png = _make_png((200, 200, 40), size=(10, 10))
        pack_zip = build_character_pack_zip(
            character={"name": "回滚测试角色", "persona_text": "将会因非法房间回滚"},
            wardrobe_items=[{"name": "测试外套", "category": "outdoor", "description": "外套描述"}],
            avatar=(av_png, "png"),
            reference_images=[("ref_main", ref_png, "png")],
            wardrobe_images={0: (w_png, "png")},
        )

        # Force DB transaction failure AFTER assets are written to disk by passing an invalid room_id
        # (room validation now runs inside write_transaction()!)
        r_fail = client.post(
            "/api/characters/import-card",
            files={"file": ("rollback.zip", pack_zip, "application/zip")},
            data={"room_id": "nonexistent_room_trigger_rollback"},
            headers=headers,
        )
        assert r_fail.status_code == 400
        assert r_fail.json()["error"]["code"] == "ERR_ROOM_NOT_FOUND"

        # 1) Sibling concurrent staged files MUST STILL EXIST intact!
        assert sibling_char_file.is_file() and sibling_char_file.read_bytes() == sibling_png
        assert sibling_wardrobe_file.is_file() and sibling_wardrobe_file.read_bytes() == sibling_png

        # 2) Failed import's OWN newly created files MUST have been cleanly removed (no leaks)!
        remaining_char_files = sorted(p.name for p in char_dir.iterdir() if p.is_file())
        remaining_wardrobe_files = sorted(p.name for p in wardrobe_dir.iterdir() if p.is_file())
        assert remaining_char_files == ["ca_aabbccdd11223344.png"]
        assert remaining_wardrobe_files == ["wa_aabbccdd11223344.png"]

        # 3) No DB rows committed
        chars = client.get("/api/characters", headers=headers).json()["characters"]
        assert not any(c["name"] == "回滚测试角色" for c in chars)


# ---------------------------------------------------------------------------
# 6. P2: Concurrent Name Deduplication & In-Transaction Active World Resolution
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p2_concurrent_imports_deduplicate_names_and_resolve_active_world_in_tx(tmp_path: Path) -> None:
    app = create_app(Settings(data_dir=tmp_path / "concurrent_tx", admin_password=STRONG_PASSWORD))

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            login_resp = await client.post(
                "/api/auth/login",
                json={
                    "password": STRONG_PASSWORD,
                    "device_name": "pytest-async",
                    "device_type": "web",
                    "issue_token": True,
                },
            )
            assert login_resp.status_code == 200
            headers = {"Authorization": f"Bearer {login_resp.json()['token']}"}

            # Fire 3 concurrent imports with identical name "林岚"
            card_json = json.dumps(
                {
                    "name": "林岚",
                    "description": "并发导入重名测试角色",
                },
                ensure_ascii=False,
            ).encode("utf-8")

            async def _do_import(i: int) -> httpx.Response:
                return await client.post(
                    "/api/characters/import-card",
                    files={"file": (f"linlan_{i}.json", card_json, "application/json")},
                    headers=headers,
                )

            responses = await asyncio.gather(_do_import(1), _do_import(2), _do_import(3))
            assert all(r.status_code == 201 for r in responses), [r.text for r in responses]
            names = sorted(r.json()["character"]["name"] for r in responses)
            assert names == ["林岚", "林岚 (2)", "林岚 (3)"]

            # Create & activate a custom world, then import a pack whose routine references old tide_town rooms
            db = app.state.container.db
            now_iso = utc_now_iso()
            async with db.write_transaction() as conn:
                await conn.execute(
                    """
                    INSERT INTO worlds (
                      id, name, badge_char, subtitle, genre_style, theme_key,
                      default_spawn_room_id, is_builtin, sort_order, created_at, updated_at
                    )
                    VALUES ('world_sky', '云端之城', '云', '浮空群岛', 'fantasy', 'warm_paper',
                            'sky_plaza', 0, 1, ?, ?)
                    """,
                    (now_iso, now_iso),
                )
                await conn.execute(
                    """
                    INSERT INTO town_places (id, name, description, category, world_id, enabled, created_at)
                    VALUES ('sky_hub', '云港中心', '中央广场', 'public', 'world_sky', 1, ?)
                    """,
                    (now_iso,),
                )
                await conn.execute(
                    """
                    INSERT INTO rooms (id, place_id, name, room_role, enabled, created_at)
                    VALUES ('sky_plaza', 'sky_hub', '风车广场', 'living', 1, ?)
                    """,
                    (now_iso,),
                )
            await db.set_config("active_world_id", "world_sky")

            world_pack = build_character_pack_zip(
                character={
                    "name": "云端旅人",
                    "persona_text": "刚来到新世界的旅人",
                    "default_routine": {
                        "bedroom_room_id": "home_char_a_bedroom",  # Old tide_town room -> MUST be dropped!
                        "favorite_rooms": ["cafe_window", "sky_plaza"],  # Keep only sky_plaza!
                        "wake_hour": 8,
                    },
                },
                wardrobe_items=[],
            )
            r_world = await client.post(
                "/api/characters/import-card",
                files={"file": ("traveler.zip", world_pack, "application/zip")},
                headers=headers,
            )
            assert r_world.status_code == 201, r_world.text
            traveler = r_world.json()["character"]
            assert traveler["room_id"] == "sky_plaza"
            assert traveler["default_routine"]["bedroom_room_id"] is None
            assert traveler["default_routine"]["favorite_rooms"] == ["sky_plaza"]

            prof_row = await db.fetchone(
                "SELECT world_id, room_id, favorite_rooms_json FROM character_world_profiles WHERE character_id = ?",
                (traveler["id"],),
            )
            assert prof_row is not None
            assert prof_row["world_id"] == "world_sky"
            assert prof_row["room_id"] == "sky_plaza"
            assert json.loads(prof_row["favorite_rooms_json"]) == ["sky_plaza"]
