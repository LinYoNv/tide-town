"""Dedicated regression & integration test suite for the full-stack NAI outfit consistency loop.

Covers all 5 architectural pillars and negative boundaries:
1. SCHEMA v8 -> v9 idempotent migration: ``wardrobe_items.image_style`` column (default ``''``),
   lossless preservation of pre-existing wardrobe items, and synchronization into
   ``character_states.current_outfit_json`` (plus stale ``image_style`` reset on asset swap).
2. NAI V5 outfit protocol & lossless HTTP 400/422 degradation with 24h capability cache
   (``[STUB: HTTP upstream]`` via ``httpx.MockTransport``):
   - V5 ``character_mainoutfit`` single-ref & ``[character, costume]`` dual-ref exact payloads
     (``base_caption``, per-image ``strength``, strict int ``secondary_strength=0`` & ``info=1``,
     and zero ``source_tag`` leakage to upstream);
   - HTTP 400/422 rejection of ``character_mainoutfit`` -> auto-degrades to ``character`` and
     caches unsupported (2nd call sends strictly 1 HTTP request directly with ``character``);
   - HTTP 400/422 rejection of ``costume`` -> strips ``costume``, succeeds with single ref, and
     caches unsupported (2nd call sends strictly 1 HTTP request without ``costume``);
   - Anti-duplicate-billing invariant: ReadTimeout / HTTP 500 / 502 / 503 / 504 trigger STRICTLY
     ZERO retries (``call_count == 1``) and NEVER poison the capability cache;
   - V4.5 maps ``character_mainoutfit`` -> ``character`` with ``fidelity >= 0.88`` and strips
     unsupported ``costume`` with an INFO log.
3. ``schedule_revisor`` wardrobe preservation & planner ``accessory`` filtering:
   - Chat revision returning an abbreviated name for the currently worn outfit (e.g.
     ``星夜茶会女仆裙`` matching ``星夜茶会哥特女仆裙``) preserves 100% of ``wardrobe_item_id``,
     ``name``, ``visual_tags``, ``image_asset_id``, and ``image_style``;
   - Chat revision matching another wardrobe item inherits all 5 fields cleanly;
   - ``build_planner_wardrobe_brief`` & ``ScheduleService.generate_daily_schedule`` strictly
     exclude ``category == "accessory"`` from full-day primary outfits.
4. Default white-background full-body ``character_tryon`` & ``POST /api/wardrobe/generate-tryon``:
   - Non-accessory defaults to ``character_tryon`` (white background, full body, standing,
     facing viewer, neutral expression), while ``accessory`` stays ``item_display``;
   - ``generate_tryon`` sends V5 ``[character, costume]`` with ``source_image_asset_id``,
     triggers ``auto_recognize`` when metadata is blank, returns HTTP 400 with clear Chinese
     guidance when character main reference image is missing, and includes full HTTP E2E
     coverage when FastAPI is installed.
5. Chat image generation outfit loop (``chat_image.py``):
   - Case A (``image_style == "character_tryon"``): replaces character default reference with
     the try-on portrait (proven by decoded wire image dimensions) using
     ``role="character_mainoutfit"`` with solo strength clamped to ``[0.75, 0.90]`` and
     ``two_person`` strength ``0.60``;
   - Case B (legacy ``item_display`` or no image): falls back to default character reference,
     applies V4.5 ``fidelity=0.60`` & solo strength ``<= 0.82``, and injects default outfit
     exclusions into ``negative_prompt`` without excluding currently worn garment tags;
   - Deterministic post-LLM tag guard (``_enforce_outfit_visual_tags`` &
     ``_enforce_outfit_visual_tags_on_char_captions``): restores missing core garment tags,
     strips cross-category conflicting stale clothes, preserves valid layering/accessories/NAI
     weights, and never injects boots/shoes/socks in ``selfie`` / ``upper_body`` shots.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import sqlite3
import struct
import zipfile
import zlib
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator
from zoneinfo import ZoneInfo

import httpx
import pytest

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
except ImportError:  # pragma: no cover - optional in minimal local Python
    FastAPI = None  # type: ignore[misc, assignment]
    Request = None  # type: ignore[misc, assignment]
    JSONResponse = None  # type: ignore[misc, assignment]
    TestClient = None  # type: ignore[misc, assignment]
    auth_api = None  # type: ignore[assignment]
    characters_api = None  # type: ignore[assignment]
    wardrobe_api = None  # type: ignore[assignment]
    AuthService = None  # type: ignore[misc, assignment]
    AppContainer = None  # type: ignore[misc, assignment]
    _HAS_FASTAPI = False

_SKIP_WITHOUT_FASTAPI = pytest.mark.skipif(
    not _HAS_FASTAPI,
    reason="fastapi not installed in local environment",
)

from app.chat.timeline_service import TimelineService
from app.config import AppError, Settings
from app.db.crypto import SecretManager
from app.db.database import Database, utc_now_iso
from app.db.migrations import SCHEMA_VERSION, run_migrations
from app.image_gen.base import ImageGenError
from app.image_gen.chat_image import (
    NON_TRYON_OUTFIT_SINGLE_STRENGTH_MAX,
    NON_TRYON_OUTFIT_V45_FIDELITY,
    TRYON_SINGLE_CHAR_REF_STRENGTH_MAX,
    TRYON_SINGLE_CHAR_REF_STRENGTH_MIN,
    TWO_PERSON_CHAR_REF_STRENGTH_OVERRIDE,
    _enforce_outfit_visual_tags,
    _enforce_outfit_visual_tags_on_char_captions,
    _extract_default_outfit_negative_tags,
    _parse_scene_prompt_response,
    generate_image_for_message,
)
from app.image_gen.nai_native import (
    _V5_CAPTION_CAPABILITY_CACHE,
    NaiNativeProvider,
    clear_v5_caption_capability_cache,
)
from app.image_gen.service import ImageGenService
from app.image_gen.types import (
    ImageGenRequest,
    ReferenceImageSpec,
    extract_image_dimensions,
)
from app.llm.client import LLMResult
from app.world.calendar_context import get_calendar_context
from app.world.character_assets import save_character_asset
from app.world.schedule_service import ScheduleService
from app.world.wardrobe_assets import resolve_wardrobe_asset, save_wardrobe_asset
from app.world.wardrobe_service import WardrobeService, translate_outfit_to_visual_tags
from app.world.wardrobe_store import (
    build_planner_wardrobe_brief,
    create_wardrobe_item,
    get_current_outfit,
    get_wardrobe_item,
    match_wardrobe_item_by_text,
    update_town_weather,
    update_wardrobe_item,
    wear_outfit,
)

TZ = ZoneInfo("Asia/Shanghai")
TEST_PASSWORD = "OutfitConsistency!2026"

_DIRECTOR_REF_KEYS: tuple[str, ...] = (
    "director_reference_images",
    "director_reference_strength_values",
    "director_reference_secondary_strength_values",
    "director_reference_information_extracted",
    "director_reference_descriptions",
)


@pytest.fixture(autouse=True)
def _reset_v5_caption_capability_cache() -> Any:
    """Guarantee strict isolation of the module-level 24h NAI V5 capability cache."""
    clear_v5_caption_capability_cache()
    yield
    clear_v5_caption_capability_cache()


# ---------------------------------------------------------------------------
# Deterministic PNG / ZIP / [STUB: HTTP upstream] / [STUB: LLM] Helpers
# ---------------------------------------------------------------------------


def _make_png(
    width: int = 16,
    height: int = 24,
    rgb: tuple[int, int, int] = (180, 140, 210),
) -> bytes:
    """Build a valid minimal RGB PNG with controllable dimensions and color."""

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    row = bytes([0]) + bytes(rgb) * width
    idat = zlib.compress(row * height, level=0)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def _make_zip(entries: list[tuple[str, bytes]]) -> bytes:
    """Build a valid NovelAI-style ZIP archive containing one or more PNGs."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries:
            zf.writestr(name, data)
    return buf.getvalue()


def _decode_wire_ref_dimensions(encoded: str) -> tuple[int | None, int | None]:
    """Decode bare base64 or data-URI reference image and inspect PNG/JPEG/WEBP dimensions."""
    b64_part = encoded.split(",", 1)[1] if encoded.startswith("data:") and "," in encoded else encoded
    raw = base64.b64decode(b64_part)
    return extract_image_dimensions(raw)


def _extract_base_captions(payload: dict[str, Any]) -> list[str]:
    descs = payload.get("parameters", {}).get("director_reference_descriptions", [])
    return [str(d["caption"]["base_caption"]) for d in descs]


class RecordingWSHub:
    """In-memory WebSocket hub recording broadcast events in order."""

    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    async def broadcast(self, event_type: str, payload: dict[str, Any]) -> None:
        self.events.append((event_type, dict(payload)))


class StubLLMClient:
    """[STUB: LLM] Deterministic async LLM client recording every complete() invocation."""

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
        allow_fallback: bool = True,
    ) -> LLMResult:
        self.calls.append(
            {
                "purpose": purpose,
                "system_prompt": system_prompt,
                "messages": messages,
                "manifest": manifest,
                "character_id": character_id,
                "params": params,
                "allow_fallback": allow_fallback,
            }
        )
        if not self._responses:
            raise RuntimeError("StubLLMClient ran out of queued responses")
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        content = nxt if isinstance(nxt, str) else json.dumps(nxt, ensure_ascii=False)
        return LLMResult(
            content=content,
            thought_content="",
            raw_reasoning="",
            trace_id=f"stub_outfit_trace_{len(self.calls)}",
            provider_id="stub_provider",
            model_id=f"stub-{purpose}",
            latency_ms=6,
        )


def _make_diverse_24h_slots(bedroom_id: str) -> list[dict[str, Any]]:
    """Build 24 valid schedule slots for daily schedule generation tests."""
    daytime_rooms = [
        "home_kitchen",
        "home_living",
        "cafe_window",
        "bookstore_reading",
        "park_lake",
        "home_living",
        "home_kitchen",
        "bookstore_terrace",
    ]
    slots: list[dict[str, Any]] = []
    for hour in range(24):
        if hour < 7 or hour >= 23:
            room_id = bedroom_id
            activity = "在卧室安静熟睡"
        else:
            room_id = daytime_rooms[(hour - 7) % len(daytime_rooms)]
            activity = f"{hour:02d}点小镇日常活动"
        slots.append(
            {
                "hour": hour,
                "room_id": room_id,
                "activity": activity,
                "detail_note": "",
                "companion_with": [],
            }
        )
    return slots


async def _seed_character(
    db: Database,
    *,
    char_id: str,
    name: str,
    persona_text: str,
    appearance_tags: str = "",
    ref_image_asset_id: str | None = None,
    ref_image_etag: str | None = None,
    room_id: str = "home_living",
    bedroom_room_id: str = "home_char_a_bedroom",
    aliases_json: str = "[]",
    sort_order: int = 0,
) -> None:
    now = utc_now_iso()
    routine = json.dumps(
        {"bedroom_room_id": bedroom_room_id, "wake_hour": 7, "sleep_hour": 23},
        ensure_ascii=False,
    )
    async with db.write_transaction() as conn:
        await conn.execute(
            """
            INSERT INTO characters (
              id, name, aliases_json, avatar_url, ref_image_asset_id, ref_image_etag,
              appearance_tags, short_bio, persona_text, default_routine_json,
              tts_provider, tts_voice_id, tts_config_json, sort_order, enabled, created_at, updated_at
            )
            VALUES (?, ?, ?, NULL, ?, ?, ?, '', ?, ?, 'fish_audio', NULL, '{}', ?, 1, ?, ?)
            """,
            (
                char_id,
                name,
                aliases_json,
                ref_image_asset_id,
                ref_image_etag,
                appearance_tags,
                persona_text,
                routine,
                sort_order,
                now,
                now,
            ),
        )
        await conn.execute(
            """
            INSERT INTO character_states (
              character_id, room_id, activity_text, activity_basis, sleep_state,
              energy, mood_joy, input_epoch, mood_updated_at, updated_at
            )
            VALUES (?, ?, '在客厅泡红茶', 'planned', 'awake', 80, 7.6, 1, ?, ?)
            """,
            (char_id, room_id, now, now),
        )


# ---------------------------------------------------------------------------
# 1. SCHEMA v8 -> v9 Idempotent Migration & wardrobe_items.image_style
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_schema_v8_to_v9_idempotent_migration_preserves_existing_wardrobe_rows(
    tmp_path: Path,
) -> None:
    """Real SQLite v8 DB upgrades cleanly & idempotently to v9+ with wardrobe_items.image_style=''."""
    assert SCHEMA_VERSION >= 9
    now = utc_now_iso()

    # Step A: Build a fresh v9 DB and downgrade wardrobe_items & schema_migrations to exact v8 state
    legacy_path = tmp_path / "legacy_v8.db"
    setup_db = Database(legacy_path)
    await setup_db.connect()
    await run_migrations(setup_db)
    await setup_db.close()

    raw_conn = sqlite3.connect(legacy_path)
    try:
        raw_conn.execute("PRAGMA foreign_keys=OFF;")
        raw_conn.executescript(
            f"""
            DROP TABLE wardrobe_items;
            CREATE TABLE wardrobe_items (
              id                TEXT PRIMARY KEY,
              character_id      TEXT NOT NULL REFERENCES characters(id) ON DELETE CASCADE,
              name              TEXT NOT NULL,
              category          TEXT NOT NULL DEFAULT 'outdoor' CHECK (
                                  category IN ('homewear', 'outdoor', 'sleepwear', 'formal', 'special', 'accessory')
                                ),
              description       TEXT NOT NULL,
              visual_tags       TEXT NOT NULL DEFAULT '',
              seasons_json      TEXT NOT NULL DEFAULT '[]',
              weather_tags_json TEXT NOT NULL DEFAULT '[]',
              image_asset_id    TEXT,
              image_etag        TEXT,
              source            TEXT NOT NULL DEFAULT 'user' CHECK (source IN ('user', 'ai', 'gift', 'chat')),
              source_message_id INTEGER,
              is_favorite       INTEGER NOT NULL DEFAULT 0,
              wear_count        INTEGER NOT NULL DEFAULT 0,
              last_worn_date    TEXT,
              archived          INTEGER NOT NULL DEFAULT 0,
              created_at        TEXT NOT NULL,
              updated_at        TEXT NOT NULL
            );
            DELETE FROM schema_migrations WHERE version >= 9;

            INSERT INTO characters (id, name, persona_text, created_at, updated_at)
              VALUES ('char_linxi', '林汐', '银发温婉少女', '{now}', '{now}');
            INSERT INTO character_states (character_id, room_id, activity_text, mood_updated_at, updated_at)
              VALUES ('char_linxi', 'home_living', '整理书架', '{now}', '{now}');

            INSERT INTO wardrobe_items (
              id, character_id, name, category, description, visual_tags,
              image_asset_id, image_etag, wear_count, last_worn_date, created_at, updated_at
            ) VALUES (
              'wi_legacy_001', 'char_linxi', '旧版樱花水手服', 'outdoor',
              '浅粉色水手领短袖上衣配百褶裙', 'pastel pink sailor blouse, pleated skirt',
              'wa_legacy00000001', 'etaglegacy001', 4, '2026-12-08', '{now}', '{now}'
            );
            INSERT INTO wardrobe_items (
              id, character_id, name, category, description, visual_tags,
              image_asset_id, image_etag, wear_count, last_worn_date, created_at, updated_at
            ) VALUES (
              'wi_legacy_002', 'char_linxi', '米白针织居家服', 'homewear',
              '米白色柔软针织开衫配居家短裤', 'cream knit cardigan, lounge shorts',
              NULL, NULL, 1, '2026-12-09', '{now}', '{now}'
            );
            """
        )
        raw_conn.commit()

        cols_before = {r[1] for r in raw_conn.execute("PRAGMA table_info(wardrobe_items)").fetchall()}
        assert "image_style" not in cols_before
        ver_before = {int(r[0]) for r in raw_conn.execute("SELECT version FROM schema_migrations").fetchall()}
        assert ver_before == set(range(1, 9))
    finally:
        raw_conn.close()

    # Step B: Run v9 migration TWICE on the legacy v8 DB (idempotency + zero data loss)
    db = Database(legacy_path)
    await db.connect()
    try:
        await run_migrations(db)
        await run_migrations(db)

        versions = {int(r["version"]) for r in await db.fetchall("SELECT version FROM schema_migrations")}
        assert versions == set(range(1, SCHEMA_VERSION + 1))

        cols_info = {str(r["name"]): r for r in await db.fetchall("PRAGMA table_info(wardrobe_items)")}
        assert "image_style" in cols_info
        assert int(cols_info["image_style"]["notnull"]) == 1
        assert cols_info["image_style"]["dflt_value"] == "''"

        row1 = await get_wardrobe_item(db, "wi_legacy_001")
        row2 = await get_wardrobe_item(db, "wi_legacy_002")
        assert row1 is not None and row2 is not None
        assert row1["name"] == "旧版樱花水手服"
        assert row1["visual_tags"] == "pastel pink sailor blouse, pleated skirt"
        assert row1["image_asset_id"] == "wa_legacy00000001"
        assert row1["wear_count"] == 4
        assert row1["image_style"] == ""
        assert row2["name"] == "米白针织居家服"
        assert row2["image_style"] == ""

        # Step C: Fresh v9 DB has identical wardrobe_items column set and syncs image_style end-to-end
        cfg = Settings(data_dir=tmp_path / "fresh_data")
        cfg.ensure_data_dirs()
        fresh_db = Database(cfg.db_path)
        await fresh_db.connect()
        try:
            await run_migrations(fresh_db)
            await run_migrations(fresh_db)

            fresh_cols = {str(r["name"]) for r in await fresh_db.fetchall("PRAGMA table_info(wardrobe_items)")}
            assert fresh_cols == set(cols_info.keys())

            await _seed_character(fresh_db, char_id="char_linxi", name="林汐", persona_text="林汐人设")
            saved_img = save_wardrobe_asset(cfg, _make_png(16, 24), "tryon.png")
            created = await create_wardrobe_item(
                fresh_db,
                "char_linxi",
                name="海盐风衣裙",
                category="outdoor",
                description="浅蓝收腰风衣连衣裙",
                visual_tags="light blue belted trench dress",
                image_asset_id=saved_img["asset_id"],
                image_etag=saved_img["etag"],
                image_style="character_tryon",
            )
            assert created["image_style"] == "character_tryon"

            await wear_outfit(fresh_db, "char_linxi", wardrobe_item_id=created["id"], local_date="2026-12-10")
            cur = await get_current_outfit(fresh_db, "char_linxi", local_date="2026-12-10")
            assert cur is not None
            assert cur["image_style"] == "character_tryon"
            assert cur["image_asset_id"] == saved_img["asset_id"]

            # Replacing image_asset_id WITHOUT explicit image_style resets stale image_style to ''
            saved_img2 = save_wardrobe_asset(cfg, _make_png(16, 16, (90, 120, 180)), "plain.png")
            updated = await update_wardrobe_item(
                fresh_db,
                cfg,
                created["id"],
                {"image_asset_id": saved_img2["asset_id"], "image_etag": saved_img2["etag"]},
            )
            assert updated["image_style"] == ""
            cur_after = await get_current_outfit(fresh_db, "char_linxi", local_date="2026-12-10")
            assert cur_after is not None
            assert cur_after["image_asset_id"] == saved_img2["asset_id"]
            assert cur_after["image_style"] == ""
        finally:
            await fresh_db.close()
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 2. NAI V5 Outfit Protocol, 400/422 Cache Degradation & Anti-Duplicate-Billing
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_nai_v5_character_mainoutfit_and_costume_dual_payload_contract() -> None:
    """[STUB: HTTP upstream] Verify V5 single character_mainoutfit & dual [character, costume] exact payloads."""
    char_png = _make_png(24, 36, (210, 120, 140))
    costume_png = _make_png(24, 24, (90, 150, 220))
    out_zip = _make_zip([("image_0.png", _make_png(32, 48, (120, 200, 160)))])

    captured: list[dict[str, Any]] = []
    captured_raw_bodies: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        raw_text = request.content.decode("utf-8")
        captured_raw_bodies.append(raw_text)
        captured.append(json.loads(raw_text))
        return httpx.Response(200, content=out_zip, headers={"Content-Type": "application/zip"})

    provider = NaiNativeProvider(
        base_url="https://nai-v5-contract.example.com",
        api_key="pst-v5-contract-key",
        model="nai-diffusion-5-full",
        protocol_mode="native_ai",
        enable_char_reference=True,
        char_reference_strength=0.85,
        transport=httpx.MockTransport(_handler),
    )

    # (A) Single-image V5 character_mainoutfit
    res_single = await provider.generate(
        ImageGenRequest(
            prompt="1girl, solo, cafe window, warm afternoon",
            model="nai-diffusion-5-full",
            reference_specs=[
                ReferenceImageSpec(
                    image_bytes=char_png,
                    role="character_mainoutfit",
                    strength=0.82,
                    source_tag="outfit_tryon",
                    mime="image/png",
                )
            ],
        )
    )
    p1 = captured[0]["parameters"]
    assert {k: len(p1[k]) for k in _DIRECTOR_REF_KEYS} == {k: 1 for k in _DIRECTOR_REF_KEYS}
    assert p1["director_reference_descriptions"] == [
        {"caption": {"base_caption": "character_mainoutfit", "char_captions": []}, "legacy_uc": False}
    ]
    assert p1["director_reference_strength_values"] == [0.82]
    assert p1["director_reference_secondary_strength_values"] == [0]
    assert p1["director_reference_information_extracted"] == [1]
    assert type(p1["director_reference_secondary_strength_values"][0]) is int
    assert type(p1["director_reference_information_extracted"][0]) is int
    assert "outfit_tryon" not in captured_raw_bodies[0]
    assert res_single.meta["char_ref_roles"] == ["character_mainoutfit"]
    assert res_single.meta["char_ref_sources"] == ["outfit_tryon"]
    assert res_single.meta["v5_caption_degraded"] is False

    # (B) Dual-image V5 [character, costume]
    res_dual = await provider.generate(
        ImageGenRequest(
            prompt="1girl, solo, standing, full body, white background",
            model="nai-diffusion-5-full",
            reference_specs=[
                ReferenceImageSpec(
                    image_bytes=char_png,
                    role="character",
                    strength=0.88,
                    source_tag="character_default",
                    mime="image/png",
                ),
                ReferenceImageSpec(
                    image_bytes=costume_png,
                    role="costume",
                    strength=0.55,
                    source_tag="uploaded_costume",
                    mime="image/png",
                ),
            ],
        )
    )
    p2 = captured[1]["parameters"]
    assert {k: len(p2[k]) for k in _DIRECTOR_REF_KEYS} == {k: 2 for k in _DIRECTOR_REF_KEYS}
    assert p2["director_reference_descriptions"] == [
        {"caption": {"base_caption": "character", "char_captions": []}, "legacy_uc": False},
        {"caption": {"base_caption": "costume", "char_captions": []}, "legacy_uc": False},
    ]
    assert p2["director_reference_strength_values"] == [0.88, 0.55]
    assert p2["director_reference_secondary_strength_values"] == [0, 0]
    assert p2["director_reference_information_extracted"] == [1, 1]
    assert all(type(v) is int for v in p2["director_reference_secondary_strength_values"])
    assert all(type(v) is int for v in p2["director_reference_information_extracted"])
    assert "character_default" not in captured_raw_bodies[1]
    assert "uploaded_costume" not in captured_raw_bodies[1]
    assert res_dual.meta["char_ref_roles"] == ["character", "costume"]
    assert res_dual.meta["char_ref_sources"] == ["character_default", "uploaded_costume"]
    assert res_dual.meta["v5_caption_degraded"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize("reject_status", [400, 422])
async def test_nai_v5_400_or_422_character_mainoutfit_degrades_and_caches(
    reject_status: int,
    tmp_path: Path,
) -> None:
    """[STUB: HTTP upstream] Rejecting character_mainoutfit degrades to character and caches for 24h."""
    tryon_png = _make_png(24, 36, (220, 130, 150))
    out_zip = _make_zip([("image_0.png", _make_png(32, 48, (100, 190, 140)))])
    origin = f"https://relay-mainoutfit-{reject_status}.example.com"

    recorded: list[dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        recorded.append(payload)
        captions = _extract_base_captions(payload)
        if "character_mainoutfit" in captions:
            return httpx.Response(
                reject_status,
                json={"message": f"unsupported base_caption character_mainoutfit ({reject_status})"},
            )
        return httpx.Response(200, content=out_zip, headers={"Content-Type": "application/zip"})

    provider = NaiNativeProvider(
        base_url=origin,
        api_key="pst-mainoutfit-cache-key",
        model="nai-diffusion-5-full",
        enable_char_reference=True,
        transport=httpx.MockTransport(_handler),
    )

    spec = ReferenceImageSpec(
        image_bytes=tryon_png,
        role="character_mainoutfit",
        strength=0.84,
        source_tag="outfit_tryon",
        mime="image/png",
    )

    # Round 1: probes character_mainoutfit -> rejected 400/422 -> degrades to character -> 200
    res1 = await provider.generate(
        ImageGenRequest(prompt="1girl, solo, sunlit library", model="nai-diffusion-5-full", reference_specs=[spec])
    )
    assert len(recorded) == 2
    assert _extract_base_captions(recorded[0]) == ["character_mainoutfit"]
    assert _extract_base_captions(recorded[1]) == ["character"]
    assert res1.meta["char_reference_used"] is True
    assert res1.meta["char_ref_roles"] == ["character"]
    assert res1.meta["char_ref_sources"] == ["outfit_tryon"]
    assert res1.meta["v5_caption_degraded"] is True

    # Round 2: cache hit -> STRICTLY 1 HTTP request sent directly with 'character'!
    recorded.clear()
    res2 = await provider.generate(
        ImageGenRequest(prompt="1girl, solo, park bench", model="nai-diffusion-5-full", reference_specs=[spec])
    )
    assert len(recorded) == 1, f"Expected strictly 1 HTTP call on cached degradation, got {len(recorded)}"
    assert _extract_base_captions(recorded[0]) == ["character"]
    assert res2.meta["char_reference_used"] is True
    assert res2.meta["char_ref_roles"] == ["character"]
    assert res2.meta["v5_caption_degraded"] is True

    # Config update via ImageGenService clears capability cache so next call probes again
    cfg = Settings(data_dir=tmp_path / f"cfg_clear_{reject_status}")
    cfg.ensure_data_dirs()
    db = Database(cfg.db_path)
    await db.connect()
    try:
        await run_migrations(db)
        svc = ImageGenService(db=db, settings=cfg, secrets=SecretManager(cfg.secret_path))
        assert len(_V5_CAPTION_CAPABILITY_CACHE) >= 1
        await svc.update_config({"enabled": True})
        assert _V5_CAPTION_CAPABILITY_CACHE == {}
    finally:
        await db.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("reject_status", [400, 422])
async def test_nai_v5_400_or_422_costume_drops_to_single_ref_and_caches(reject_status: int) -> None:
    """[STUB: HTTP upstream] Rejecting costume strips costume ref, succeeds with single character ref, and caches."""
    char_png = _make_png(24, 36, (210, 140, 120))
    costume_png = _make_png(24, 24, (110, 130, 210))
    out_zip = _make_zip([("image_0.png", _make_png(32, 48, (130, 180, 190)))])
    origin = f"https://relay-costume-{reject_status}.example.com"

    recorded: list[dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        recorded.append(payload)
        captions = _extract_base_captions(payload)
        if "costume" in captions:
            return httpx.Response(
                reject_status,
                json={"message": f"unsupported costume caption ({reject_status})"},
            )
        return httpx.Response(200, content=out_zip, headers={"Content-Type": "application/zip"})

    provider = NaiNativeProvider(
        base_url=origin,
        api_key="pst-costume-cache-key",
        model="nai-diffusion-5-full",
        enable_char_reference=True,
        transport=httpx.MockTransport(_handler),
    )

    specs = [
        ReferenceImageSpec(
            image_bytes=char_png,
            role="character",
            strength=0.88,
            source_tag="character_default",
            mime="image/png",
        ),
        ReferenceImageSpec(
            image_bytes=costume_png,
            role="costume",
            strength=0.55,
            source_tag="uploaded_costume",
            mime="image/png",
        ),
    ]

    # Round 1: sends [character, costume] -> 400/422 -> strips costume -> [character] succeeds
    res1 = await provider.generate(
        ImageGenRequest(prompt="1girl, solo, white background, full body", model="nai-diffusion-5-full", reference_specs=specs)
    )
    assert len(recorded) == 2
    assert _extract_base_captions(recorded[0]) == ["character", "costume"]
    assert _extract_base_captions(recorded[1]) == ["character"]
    assert recorded[1]["parameters"]["director_reference_strength_values"] == [0.88]
    assert res1.meta["char_reference_used"] is True
    assert res1.meta["char_reference_count"] == 1
    assert res1.meta["char_ref_roles"] == ["character"]
    assert res1.meta["char_ref_sources"] == ["character_default"]
    assert res1.meta["v5_caption_degraded"] is True

    # Round 2: cache hit -> STRICTLY 1 HTTP request directly without costume!
    recorded.clear()
    res2 = await provider.generate(
        ImageGenRequest(prompt="1girl, solo, white background, standing", model="nai-diffusion-5-full", reference_specs=specs)
    )
    assert len(recorded) == 1
    assert _extract_base_captions(recorded[0]) == ["character"]
    assert len(recorded[0]["parameters"]["director_reference_images"]) == 1
    assert res2.meta["char_ref_roles"] == ["character"]
    assert res2.meta["v5_caption_degraded"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("fault_kind", ["read_timeout", 500, 502, 503, 504])
async def test_nai_v5_anti_duplicate_billing_zero_retries_and_zero_cache_pollution(
    fault_kind: str | int,
) -> None:
    """[STUB: HTTP upstream] ReadTimeout / HTTP 500 / 502 / 503 / 504 MUST have call_count == 1 & 0 cache writes."""
    char_png = _make_png(24, 36, (200, 120, 150))
    costume_png = _make_png(24, 24, (90, 160, 210))
    out_zip = _make_zip([("image_0.png", _make_png(32, 48, (140, 190, 130)))])
    origin = f"https://relay-fault-{fault_kind}.example.com"

    call_count = 0

    def _fault_handler(_request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        if fault_kind == "read_timeout":
            raise httpx.ReadTimeout("upstream timed out after debiting quota")
        return httpx.Response(int(fault_kind), json={"error": f"transient upstream error {fault_kind}"})

    provider = NaiNativeProvider(
        base_url=origin,
        api_key="pst-fault-guard-key",
        model="nai-diffusion-5-full",
        enable_char_reference=True,
        enable_fallback=False,
        transport=httpx.MockTransport(_fault_handler),
    )

    specs = [
        ReferenceImageSpec(
            image_bytes=char_png,
            role="character_mainoutfit",
            strength=0.85,
            source_tag="outfit_tryon",
            mime="image/png",
        ),
        ReferenceImageSpec(
            image_bytes=costume_png,
            role="costume",
            strength=0.55,
            source_tag="uploaded_costume",
            mime="image/png",
        ),
    ]

    with pytest.raises(ImageGenError):
        await provider.generate(
            ImageGenRequest(prompt="1girl, solo, bookstore", model="nai-diffusion-5-full", reference_specs=specs)
        )

    assert call_count == 1, f"Anti-duplicate-billing violation on {fault_kind}: expected 1 call, got {call_count}"
    assert _V5_CAPTION_CAPABILITY_CACHE == {}, (
        f"Transient failure {fault_kind} must NEVER poison capability cache: {_V5_CAPTION_CAPABILITY_CACHE}"
    )

    # Also verify backup failover is blocked for ReadTimeout / 500 / 504 even when enable_fallback=True
    if fault_kind in ("read_timeout", 500, 504):
        backup_call_count = 0

        def _backup_guard_handler(_request: httpx.Request) -> httpx.Response:
            nonlocal backup_call_count
            backup_call_count += 1
            if fault_kind == "read_timeout":
                raise httpx.ReadTimeout("primary read timeout")
            return httpx.Response(int(fault_kind), json={"error": f"primary {fault_kind}"})

        provider_with_backup = NaiNativeProvider(
            base_url=origin,
            api_key="pst-primary-key",
            model="nai-diffusion-5-full",
            enable_char_reference=True,
            enable_fallback=True,
            backup_base_url="https://backup-never-called.example.com",
            backup_api_key="pst-backup-key",
            transport=httpx.MockTransport(_backup_guard_handler),
        )
        with pytest.raises(ImageGenError):
            await provider_with_backup.generate(
                ImageGenRequest(prompt="1girl, solo, evening", model="nai-diffusion-5-full", reference_specs=specs)
            )
        assert backup_call_count == 1
        assert _V5_CAPTION_CAPABILITY_CACHE == {}

    # Follow-up healthy request on the SAME origin still optimistically sends extended V5 captions
    recovered_payloads: list[dict[str, Any]] = []

    def _healthy_handler(request: httpx.Request) -> httpx.Response:
        recovered_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, content=out_zip, headers={"Content-Type": "application/zip"})

    healthy_provider = NaiNativeProvider(
        base_url=origin,
        api_key="pst-fault-guard-key",
        model="nai-diffusion-5-full",
        enable_char_reference=True,
        transport=httpx.MockTransport(_healthy_handler),
    )
    res_ok = await healthy_provider.generate(
        ImageGenRequest(prompt="1girl, solo, sunny terrace", model="nai-diffusion-5-full", reference_specs=specs)
    )
    assert len(recovered_payloads) == 1
    assert _extract_base_captions(recovered_payloads[0]) == ["character_mainoutfit", "costume"]
    assert res_ok.meta["v5_caption_degraded"] is False


@pytest.mark.asyncio
async def test_nai_v45_maps_character_mainoutfit_high_fidelity_and_strips_costume(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """[STUB: HTTP upstream] V4.5 maps character_mainoutfit -> character (fidelity >= 0.88) and drops costume."""
    tryon_png = _make_png(24, 36, (220, 120, 130))
    costume_png = _make_png(24, 24, (70, 130, 210))
    out_zip = _make_zip([("image_0.png", _make_png(32, 48, (110, 170, 150)))])
    recorded: list[dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        recorded.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, content=out_zip, headers={"Content-Type": "application/zip"})

    provider = NaiNativeProvider(
        base_url="https://nai-v45.example.com",
        api_key="pst-v45-key",
        model="nai-diffusion-4-5-full",
        enable_char_reference=True,
        char_reference_strength=0.85,
        char_reference_fidelity=0.60,
        transport=httpx.MockTransport(_handler),
    )

    with caplog.at_level(logging.INFO, logger="app.image_gen.nai_native"):
        res1 = await provider.generate(
            ImageGenRequest(
                prompt="1girl, solo, reading in cafe",
                model="nai-diffusion-4-5-full",
                reference_specs=[
                    ReferenceImageSpec(
                        image_bytes=tryon_png,
                        role="character_mainoutfit",
                        strength=0.84,
                        fidelity=0.60,
                        source_tag="outfit_tryon",
                        mime="image/png",
                    ),
                    ReferenceImageSpec(
                        image_bytes=costume_png,
                        role="costume",
                        strength=0.55,
                        source_tag="uploaded_costume",
                        mime="image/png",
                    ),
                ],
            )
        )

    p1 = recorded[0]["parameters"]
    assert len(p1["director_reference_images"]) == 1
    assert _extract_base_captions(recorded[0]) == ["character"]
    assert p1["director_reference_strength_values"] == [0.84]
    # fidelity boosted to >= 0.88 -> secondary_strength = round(1.0 - 0.88, 3) = 0.12
    assert p1["director_reference_secondary_strength_values"] == [0.12]
    assert p1["director_reference_information_extracted"] == [1.0]
    assert res1.meta["char_ref_roles"] == ["character"]
    assert res1.meta["char_ref_sources"] == ["outfit_tryon"]
    assert any("costume" in r.getMessage() for r in caplog.records if r.levelno == logging.INFO)

    # Higher explicit fidelity (0.95 > 0.88) is preserved -> secondary_strength = 0.05
    await provider.generate(
        ImageGenRequest(
            prompt="1girl, solo, sunlit balcony",
            model="nai-diffusion-4-5-full",
            reference_specs=[
                ReferenceImageSpec(
                    image_bytes=tryon_png,
                    role="character_mainoutfit",
                    strength=0.80,
                    fidelity=0.95,
                    source_tag="outfit_tryon",
                )
            ],
        )
    )
    assert recorded[1]["parameters"]["director_reference_secondary_strength_values"] == [0.05]

    # Explicit 0.0 fidelity on plain 'character' stays 0.0 (secondary=1.0), NOT coerced by falsy `or`
    await provider.generate(
        ImageGenRequest(
            prompt="1girl, solo, park stroll",
            model="nai-diffusion-4-5-full",
            reference_specs=[
                ReferenceImageSpec(
                    image_bytes=tryon_png,
                    role="character",
                    strength=0.80,
                    fidelity=0.0,
                    source_tag="character_default",
                )
            ],
        )
    )
    assert recorded[2]["parameters"]["director_reference_secondary_strength_values"] == [1.0]


# ---------------------------------------------------------------------------
# 3. schedule_revisor Wardrobe Preservation & Planner Accessory Exclusion
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_schedule_revisor_preserves_current_wardrobe_on_abbreviation_and_switches_items(
    tmp_path: Path,
) -> None:
    """[STUB: LLM] schedule_revisor keeps all 5 wardrobe fields on abbreviated current outfit & switches cleanly."""
    cfg = Settings(data_dir=tmp_path / "sched_revisor_data")
    cfg.ensure_data_dirs()
    db = Database(cfg.db_path)
    await db.connect()
    try:
        await run_migrations(db)
        await _seed_character(
            db,
            char_id="char_linxi",
            name="林汐",
            persona_text="温柔文静的书店常客林汐",
            bedroom_room_id="home_char_a_bedroom",
        )

        maid_asset = save_wardrobe_asset(cfg, _make_png(16, 24, (45, 45, 65)), "maid.png")
        denim_asset = save_wardrobe_asset(cfg, _make_png(16, 24, (110, 155, 220)), "denim.png")
        acc_asset = save_wardrobe_asset(cfg, _make_png(16, 16, (210, 210, 230)), "parasol.png")

        item_maid = await create_wardrobe_item(
            db,
            "char_linxi",
            name="星夜茶会哥特女仆裙",
            category="special",
            description="黑蓝丝绒哥特女仆连衣裙配白色荷叶边围裙与蕾丝发箍",
            visual_tags="black velvet gothic maid dress, white ruffled apron, lace headdress, silver star ribbon",
            image_asset_id=maid_asset["asset_id"],
            image_etag=maid_asset["etag"],
            image_style="character_tryon",
        )
        item_denim = await create_wardrobe_item(
            db,
            "char_linxi",
            name="海风白衬衫牛仔裙",
            category="outdoor",
            description="清爽白色棉布泡泡袖衬衫配浅蓝高腰牛仔A字裙与棕色乐福鞋",
            visual_tags="white puff sleeve cotton blouse, light blue high-waisted denim skirt, brown loafers",
            image_asset_id=denim_asset["asset_id"],
            image_etag=denim_asset["etag"],
            image_style="character_tryon",
        )
        item_acc = await create_wardrobe_item(
            db,
            "char_linxi",
            name="银星蕾丝遮阳伞",
            category="accessory",
            description="手工刺绣银星图案的蕾丝折叠遮阳伞",
            visual_tags="silver star embroidered lace parasol",
            image_asset_id=acc_asset["asset_id"],
            image_etag=acc_asset["etag"],
            image_style="item_display",
        )

        target_date = "2026-12-10"
        now_dt = datetime(2026, 12, 10, 14, 15, tzinfo=TZ)

        # Seed baseline 24h slots via a separate planner stub so revise_from_interaction has real slots
        ws_hub = RecordingWSHub()
        sched_svc = ScheduleService(
            db=db,
            settings=cfg,
            llm_client=StubLLMClient(
                responses=[
                    {
                        "town_weather": "晴朗微凉 17°C",
                        "daily_outfit": item_maid["description"],
                        "outfit_item_id": item_maid["id"],
                        "slots": _make_diverse_24h_slots("home_char_a_bedroom"),
                    }
                ]
            ),
            ws_hub=ws_hub,
            calendar_fn=get_calendar_context,
        )
        await sched_svc.generate_daily_schedule("char_linxi", local_date=target_date, now=now_dt)

        # Ensure current outfit is item_maid with custom accessories_text & state_note
        await wear_outfit(
            db,
            "char_linxi",
            wardrobe_item_id=item_maid["id"],
            accessories_text="银色怀表胸针",
            state_note="裙摆系着星夜丝带",
            source="manual",
            local_date=target_date,
        )

        # Attach schedule_revisor stub matching real schedule_service JSON contract (should_revise + revisions + daily_outfit)
        sched_svc.llm_client = StubLLMClient(
            responses=[
                # Revision 1: LLM echoes abbreviated name of currently worn outfit
                {
                    "should_revise": True,
                    "daily_outfit": "星夜茶会女仆裙",
                    "revisions": [
                        {
                            "local_date": target_date,
                            "hour": 15,
                            "timing": "scheduled",
                            "room_id": "cafe_window",
                            "activity": "穿着星夜茶会女仆裙在咖啡馆窗边喝茶",
                            "reason": "约定下午三点去咖啡馆喝茶",
                        }
                    ],
                },
                # Revision 2: LLM switches to another wardrobe item (海风白衬衫牛仔裙)
                {
                    "should_revise": True,
                    "daily_outfit": "换上了海风白衬衫牛仔裙准备去书店",
                    "revisions": [
                        {
                            "local_date": target_date,
                            "hour": 16,
                            "timing": "scheduled",
                            "room_id": "bookstore_reading",
                            "activity": "在书店阅览区挑散文集",
                            "reason": "出门前换上清爽的牛仔裙去书店",
                        }
                    ],
                },
            ]
        )

        # Case A: Abbreviated current outfit MUST NOT wipe wardrobe metadata!
        rev1 = await sched_svc.revise_from_interaction(
            "char_linxi",
            "下午三点我们去咖啡馆喝红茶吧，你这身星夜茶会女仆裙很好看",
            reply_content="好呀，我下午三点准时去咖啡馆窗边等你！",
            now=now_dt,
        )
        assert rev1["revised"] is True
        cur_after_1 = await get_current_outfit(db, "char_linxi", local_date=target_date)
        assert cur_after_1 is not None
        assert cur_after_1["wardrobe_item_id"] == item_maid["id"]
        assert cur_after_1["name"] == "星夜茶会哥特女仆裙"
        assert cur_after_1["visual_tags"] == item_maid["visual_tags"]
        assert cur_after_1["image_asset_id"] == maid_asset["asset_id"]
        assert cur_after_1["image_style"] == "character_tryon"
        assert cur_after_1["accessories_text"] == "银色怀表胸针"

        # Case B: Switching to another wardrobe item inherits ALL 5 fields cleanly!
        rev2 = await sched_svc.revise_from_interaction(
            "char_linxi",
            "下午四点去书店前要不要换上海风白衬衫牛仔裙？",
            reply_content="嗯！我换上海风白衬衫牛仔裙再去书店。",
            now=now_dt,
        )
        assert rev2["revised"] is True
        cur_after_2 = await get_current_outfit(db, "char_linxi", local_date=target_date)
        assert cur_after_2 is not None
        assert cur_after_2["wardrobe_item_id"] == item_denim["id"]
        assert cur_after_2["name"] == "海风白衬衫牛仔裙"
        assert cur_after_2["visual_tags"] == item_denim["visual_tags"]
        assert cur_after_2["image_asset_id"] == denim_asset["asset_id"]
        assert cur_after_2["image_style"] == "character_tryon"

        # Case C: Accessory items MUST NEVER be matched as full outfits by match_wardrobe_item_by_text
        acc_match = await match_wardrobe_item_by_text(
            db,
            "char_linxi",
            "银星蕾丝遮阳伞",
            current_outfit=cur_after_2,
        )
        assert acc_match is None or acc_match["id"] != item_acc["id"]
        assert acc_match is None
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_planner_wardrobe_brief_and_schedule_generation_exclude_accessory(
    tmp_path: Path,
) -> None:
    """[STUB: LLM] build_planner_wardrobe_brief & ScheduleService reject accessory as primary daily outfit."""
    cfg = Settings(data_dir=tmp_path / "planner_acc_data")
    cfg.ensure_data_dirs()
    db = Database(cfg.db_path)
    await db.connect()
    try:
        await run_migrations(db)
        await _seed_character(
            db,
            char_id="char_baitao",
            name="白桃",
            persona_text="活泼温柔的白桃",
            bedroom_room_id="home_char_a_bedroom",
        )

        # Accessory-only wardrobe -> brief returns ("", [])
        item_bag = await create_wardrobe_item(
            db,
            "char_baitao",
            name="焦糖贝壳斜挎包",
            category="accessory",
            description="焦糖色小牛皮贝壳造型迷你斜挎包",
            visual_tags="caramel shell crossbody bag",
            is_favorite=True,
        )
        empty_brief, empty_items = await build_planner_wardrobe_brief(
            db,
            "char_baitao",
            local_date="2026-12-10",
        )
        assert empty_brief == ""
        assert empty_items == []

        # Add a real non-accessory outfit + another accessory
        item_dress = await create_wardrobe_item(
            db,
            "char_baitao",
            name="米白针织格裙套装",
            category="outdoor",
            description="米白色针织开衫配驼色格纹百褶裙",
            visual_tags="cream knit cardigan, camel plaid pleated skirt",
        )
        item_parasol = await create_wardrobe_item(
            db,
            "char_baitao",
            name="蕾丝晴雨遮阳伞",
            category="accessory",
            description="奶白色花边折叠遮阳伞",
            visual_tags="white lace parasol",
        )

        brief_text, candidate_items = await build_planner_wardrobe_brief(
            db,
            "char_baitao",
            local_date="2026-12-10",
        )
        # Exact set equality: candidate pool has ONLY the non-accessory outfit
        assert {it["id"] for it in candidate_items} == {item_dress["id"]}
        assert f"id={item_dress['id']}" in brief_text
        assert f"id={item_bag['id']}" not in brief_text
        assert f"id={item_parasol['id']}" not in brief_text
        assert "禁止填入 outfit_item_id" in brief_text

        # Even if planner LLM hallucinates an accessory ID in outfit_item_id, ScheduleService rejects it!
        stub_llm = StubLLMClient(
            responses=[
                {
                    "town_weather": "晴朗微凉 17°C",
                    "daily_outfit": "米白色针织开衫配驼色格纹百褶裙",
                    "outfit_item_id": item_bag["id"],
                    "slots": _make_diverse_24h_slots("home_char_a_bedroom"),
                }
            ]
        )
        sched_svc = ScheduleService(
            db=db,
            settings=cfg,
            llm_client=stub_llm,
            calendar_fn=get_calendar_context,
        )
        res = await sched_svc.generate_daily_schedule(
            "char_baitao",
            local_date="2026-12-10",
            now=datetime(2026, 12, 10, 8, 0, tzinfo=TZ),
        )
        assert res["generated"] is True
        cur = await get_current_outfit(db, "char_baitao", local_date="2026-12-10")
        assert cur is not None
        assert cur["wardrobe_item_id"] != item_bag["id"]
        assert cur["category"] != "accessory"
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 4. Default character_tryon vs item_display & POST /api/wardrobe/generate-tryon
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_wardrobe_default_style_character_tryon_vs_accessory_item_display(
    tmp_path: Path,
) -> None:
    """[STUB: HTTP upstream] Non-accessory defaults to white-bg full-body character_tryon; accessory stays item_display."""
    cfg = Settings(data_dir=tmp_path / "wardrobe_default_style")
    cfg.ensure_data_dirs()
    db = Database(cfg.db_path)
    await db.connect()
    try:
        await run_migrations(db)
        char_ref_png = _make_png(20, 30, (230, 195, 205))
        ref_saved = save_character_asset(cfg, char_ref_png, "hoshino_ref.png")
        await _seed_character(
            db,
            char_id="char_hoshino",
            name="星野",
            persona_text="银发双马尾少女，平时总穿着黑色哥特连衣裙。",
            appearance_tags="silver twin tails, amber eyes, black gothic dress",
            ref_image_asset_id=ref_saved["asset_id"],
            ref_image_etag=ref_saved["etag"],
        )

        out_zip = _make_zip([("image_0.png", _make_png(24, 36, (240, 220, 230)))])
        recorded_nai: list[dict[str, Any]] = []

        def _nai_handler(request: httpx.Request) -> httpx.Response:
            recorded_nai.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(200, content=out_zip, headers={"Content-Type": "application/zip"})

        img_svc = ImageGenService(
            db=db,
            settings=cfg,
            secrets=SecretManager(cfg.secret_path),
            transport=httpx.MockTransport(_nai_handler),
        )
        await img_svc.update_config(
            {
                "enabled": True,
                "active_backend": "nai_native",
                "nai_native": {
                    "base_url": "https://nai-tryon-default.example.com",
                    "api_key": "pst-tryon-default-key",
                    "model": "nai-diffusion-5-full",
                    "enable_char_reference": True,
                },
            }
        )
        ws_hub = RecordingWSHub()
        wardrobe_svc = WardrobeService(
            db=db,
            settings=cfg,
            llm_client=None,
            ws_hub=ws_hub,
            image_gen_service=img_svc,
        )

        # (A) Non-accessory homewear item -> defaults to character_tryon
        homewear = await create_wardrobe_item(
            db,
            "char_hoshino",
            name="草莓奶油睡衣套装",
            category="homewear",
            description="粉色草莓印花长袖纯棉居家睡衣配白色花边领",
            visual_tags="pink strawberry print cotton pajama set, white lace collar",
        )
        await wear_outfit(db, "char_hoshino", wardrobe_item_id=homewear["id"], local_date="2026-12-10")

        res_tryon = await wardrobe_svc.generate_item_reference_image(homewear["id"])
        assert res_tryon["image_style"] == "character_tryon"
        assert res_tryon["item"]["image_style"] == "character_tryon"
        prompt_lower = res_tryon["prompt_used"].lower()
        for expected_tok in (
            "1girl",
            "standing",
            "full body",
            "facing viewer",
            "arms at sides",
            "neutral expression",
            "white background",
            "pink strawberry print cotton pajama set",
        ):
            assert expected_tok in prompt_lower, f"missing {expected_tok!r} in {prompt_lower!r}"
        # Old default dress stripped from positive prompt and suppressed in negative_prompt
        assert "black gothic dress" not in prompt_lower
        assert len(recorded_nai) == 1
        p_tryon = recorded_nai[0]["parameters"]
        assert "black gothic dress" in p_tryon["negative_prompt"].lower()
        assert len(p_tryon["director_reference_images"]) == 1
        assert _extract_base_captions(recorded_nai[0]) == ["character"]
        assert p_tryon["director_reference_strength_values"] == [0.8]

        # Current outfit synced with new try-on image_asset_id and image_style
        cur = await get_current_outfit(db, "char_hoshino", local_date="2026-12-10")
        assert cur is not None
        assert cur["image_asset_id"] == res_tryon["item"]["image_asset_id"]
        assert cur["image_style"] == "character_tryon"

        # (B) Accessory item -> defaults to item_display (flat lay, NO character ref)
        acc = await create_wardrobe_item(
            db,
            "char_hoshino",
            name="珍珠月亮发夹",
            category="accessory",
            description="银色弯月镶嵌白珍珠的小巧发夹",
            visual_tags="silver crescent moon pearl hairclip",
        )
        res_acc = await wardrobe_svc.generate_item_reference_image(acc["id"])
        assert res_acc["image_style"] == "item_display"
        assert res_acc["item"]["image_style"] == "item_display"
        acc_prompt_lower = res_acc["prompt_used"].lower()
        assert "no humans" in acc_prompt_lower
        assert "flat lay clothing photography" in acc_prompt_lower
        assert len(recorded_nai) == 2
        assert "director_reference_images" not in recorded_nai[1]["parameters"]
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_generate_tryon_v5_dual_costume_auto_recognize_and_missing_char_ref_400(
    tmp_path: Path,
) -> None:
    """[STUB: HTTP upstream + LLM] generate_tryon covers V5 [character, costume], auto_recognize, V4.5, and 400 guards."""
    cfg = Settings(data_dir=tmp_path / "generate_tryon_data")
    cfg.ensure_data_dirs()
    db = Database(cfg.db_path)
    await db.connect()
    try:
        await run_migrations(db)

        # Character without main reference image (林阳)
        await _seed_character(
            db,
            char_id="char_linyang",
            name="林阳",
            persona_text="清爽短发少年林阳",
            appearance_tags="short dark hair, amber eyes",
            ref_image_asset_id=None,
        )

        # Character with main reference image (林汐)
        char_ref_png = _make_png(24, 36, (215, 200, 235))
        ref_saved = save_character_asset(cfg, char_ref_png, "linxi_ref.png")
        await _seed_character(
            db,
            char_id="char_linxi",
            name="林汐",
            persona_text="银色长发、琥珀色眼眸的温柔少女林汐",
            appearance_tags="long silver hair, amber eyes",
            ref_image_asset_id=ref_saved["asset_id"],
            ref_image_etag=ref_saved["etag"],
        )

        out_zip = _make_zip([("image_0.png", _make_png(28, 42, (165, 205, 235)))])
        recorded_nai: list[dict[str, Any]] = []

        def _nai_handler(request: httpx.Request) -> httpx.Response:
            recorded_nai.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(200, content=out_zip, headers={"Content-Type": "application/zip"})

        img_svc = ImageGenService(
            db=db,
            settings=cfg,
            secrets=SecretManager(cfg.secret_path),
            transport=httpx.MockTransport(_nai_handler),
        )
        await img_svc.update_config(
            {
                "enabled": True,
                "active_backend": "nai_native",
                "nai_native": {
                    "base_url": "https://nai-tryon-svc.example.com",
                    "api_key": "pst-tryon-svc-key",
                    "model": "nai-diffusion-5-full",
                    "enable_char_reference": True,
                },
            }
        )

        stub_llm = StubLLMClient(
            responses=[
                {
                    "is_clothing": True,
                    "name": "淡蓝碎花茶歇裙",
                    "category": "outdoor",
                    "description": "浅蓝色碎花泡泡袖连衣裙配米白细腰带",
                    "visual_tags": "light blue floral tea dress, puff sleeves, cream thin belt",
                    "seasons": ["spring", "summer"],
                    "weather_tags": ["晴朗", "微风"],
                }
            ]
        )
        wardrobe_svc = WardrobeService(
            db=db,
            settings=cfg,
            llm_client=stub_llm,
            ws_hub=RecordingWSHub(),
            image_gen_service=img_svc,
        )

        # (A) Missing character main reference image -> 400 ERR_CHARACTER_REF_REQUIRED, 0 LLM & 0 NAI calls
        with pytest.raises(AppError) as missing_ref_exc:
            await wardrobe_svc.generate_tryon(
                "char_linyang",
                name="藏青学院西装",
                description="藏青色双排扣西装外套配白衬衫",
            )
        assert missing_ref_exc.value.status_code == 400
        assert missing_ref_exc.value.code == "ERR_CHARACTER_REF_REQUIRED"
        assert "主立绘" in missing_ref_exc.value.message
        assert len(stub_llm.calls) == 0
        assert len(recorded_nai) == 0

        # Accessory category rejected with 400
        with pytest.raises(AppError) as acc_exc:
            await wardrobe_svc.generate_tryon(
                "char_linxi",
                name="银色耳坠",
                category="accessory",
                description="银色小星星耳坠",
            )
        assert acc_exc.value.status_code == 400

        # (B) Uploaded garment photo + blank metadata + auto_recognize=True on NAI V5 -> [character, costume]
        uploaded_garment = save_wardrobe_asset(cfg, _make_png(24, 24, (120, 175, 235)), "floral_dress.png")
        res_v5 = await wardrobe_svc.generate_tryon(
            "char_linxi",
            source_image_asset_id=uploaded_garment["asset_id"],
            auto_recognize=True,
        )
        assert len(stub_llm.calls) == 1
        assert res_v5["recognized"] is not None
        assert res_v5["recognized"]["name"] == "淡蓝碎花茶歇裙"
        assert "light blue floral tea dress" in res_v5["recognized"]["visual_tags"]
        assert res_v5["item"] is None  # modal preview mode
        assert res_v5["image_style"] == "character_tryon"
        assert res_v5["image_asset_id"].startswith("wa_")
        assert res_v5["image_url"].startswith(f"/api/wardrobe/assets/{res_v5['image_asset_id']}")
        assert resolve_wardrobe_asset(cfg, res_v5["image_asset_id"]) is not None

        assert len(recorded_nai) == 1
        p_v5 = recorded_nai[0]["parameters"]
        assert _extract_base_captions(recorded_nai[0]) == ["character", "costume"]
        assert p_v5["director_reference_strength_values"] == [0.88, 0.55]
        assert p_v5["director_reference_secondary_strength_values"] == [0, 0]
        assert p_v5["director_reference_information_extracted"] == [1, 1]
        assert all(type(v) is int for v in p_v5["director_reference_secondary_strength_values"])
        assert all(type(v) is int for v in p_v5["director_reference_information_extracted"])
        assert res_v5["ref_meta"]["used_costume_reference"] is True
        assert res_v5["ref_meta"]["char_ref_roles"] == ["character", "costume"]

        # (C) V4.5 direct item update mode: single [character(0.80, fidelity=0.58)], updates item & GCs old asset
        await img_svc.update_config(
            {
                "nai_native": {
                    "model": "nai-diffusion-4-5-full",
                }
            }
        )
        old_item_img = save_wardrobe_asset(cfg, _make_png(16, 16, (90, 90, 90)), "old_flat.png")
        existing = await create_wardrobe_item(
            db,
            "char_linxi",
            name="薄荷绿百褶连衣裙",
            category="outdoor",
            description="薄荷绿雪纺收腰百褶连衣裙",
            visual_tags="mint green chiffon pleated dress",
            image_asset_id=old_item_img["asset_id"],
            image_etag=old_item_img["etag"],
            image_style="item_display",
        )
        res_v45 = await wardrobe_svc.generate_tryon(
            "char_linxi",
            source_image_asset_id=uploaded_garment["asset_id"],
            item_id=existing["id"],
            auto_recognize=False,
        )
        assert res_v45["item"] is not None
        assert res_v45["item"]["id"] == existing["id"]
        assert res_v45["item"]["image_style"] == "character_tryon"
        assert res_v45["item"]["image_asset_id"] == res_v45["image_asset_id"]
        assert resolve_wardrobe_asset(cfg, old_item_img["asset_id"]) is None
        assert res_v45["ref_meta"]["used_costume_reference"] is False

        p_v45 = recorded_nai[1]["parameters"]
        assert len(p_v45["director_reference_images"]) == 1
        assert _extract_base_captions(recorded_nai[1]) == ["character"]
        assert p_v45["director_reference_strength_values"] == [0.8]
        # fidelity=0.58 -> secondary_strength = round(1.0 - 0.58, 3) = 0.42
        assert p_v45["director_reference_secondary_strength_values"] == [0.42]
    finally:
        await db.close()


@_SKIP_WITHOUT_FASTAPI
def test_http_post_wardrobe_generate_tryon_endpoint_e2e(tmp_path: Path) -> None:
    """[STUB: HTTP upstream + LLM] Full FastAPI HTTP E2E for POST /api/wardrobe/generate-tryon."""
    cfg = Settings(data_dir=tmp_path / "http_tryon_data", admin_password=TEST_PASSWORD)
    out_zip = _make_zip([("image_0.png", _make_png(24, 36, (180, 210, 230)))])
    recorded_nai: list[dict[str, Any]] = []

    def _nai_handler(request: httpx.Request) -> httpx.Response:
        recorded_nai.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, content=out_zip, headers={"Content-Type": "application/zip"})

    stub_llm = StubLLMClient(
        responses=[
            {
                "is_clothing": True,
                "name": "雾蓝针织百褶裙",
                "category": "outdoor",
                "description": "雾霾蓝短款针织开衫配深蓝百褶裙",
                "visual_tags": "dusty blue cropped knit cardigan, navy pleated skirt",
                "seasons": ["autumn"],
                "weather_tags": ["微凉"],
            },
            {
                "is_clothing": True,
                "name": "奶杏羊绒开衫",
                "category": "outdoor",
                "description": "奶杏色柔软羊绒针织开衫配白衬衫",
                "visual_tags": "cream cashmere cardigan, white shirt",
                "seasons": ["autumn"],
                "weather_tags": ["微凉"],
            },
        ]
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        cfg.ensure_data_dirs()
        db = Database(cfg.db_path)
        await db.connect()
        await run_migrations(db)

        secrets_mgr = SecretManager(cfg.secret_path)
        auth_service = AuthService(db=db, settings=cfg)
        await auth_service.ensure_password_initialized()
        img_svc = ImageGenService(
            db=db,
            settings=cfg,
            secrets=secrets_mgr,
            transport=httpx.MockTransport(_nai_handler),
        )
        await img_svc.update_config(
            {
                "enabled": True,
                "active_backend": "nai_native",
                "nai_native": {
                    "base_url": "https://nai-http-tryon.example.com",
                    "api_key": "pst-http-tryon-key",
                    "model": "nai-diffusion-5-full",
                    "enable_char_reference": True,
                },
            }
        )
        ws_hub = RecordingWSHub()
        wardrobe_svc = WardrobeService(
            db=db,
            settings=cfg,
            llm_client=stub_llm,
            ws_hub=ws_hub,
            image_gen_service=img_svc,
        )
        app.state.container = AppContainer(
            settings=cfg,
            db=db,
            secrets=secrets_mgr,
            auth_service=auth_service,
            llm_client=stub_llm,
            ws_hub=ws_hub,
            wardrobe_service=wardrobe_svc,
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

    with TestClient(app) as client:
        # Unauthenticated blocked with 401
        assert client.post("/api/wardrobe/generate-tryon", json={"character_id": "char_linxi"}).status_code == 401

        login = client.post(
            "/api/auth/login",
            json={"password": TEST_PASSWORD, "device_name": "pytest-tryon", "issue_token": True},
        )
        assert login.status_code == 200
        headers = {"Authorization": f"Bearer {login.json()['token']}"}

        # Create character without main ref -> 400
        assert (
            client.post(
                "/api/characters",
                headers=headers,
                json={"id": "char_linxi", "name": "林汐", "persona_text": "银发少女林汐"},
            ).status_code
            == 201
        )
        no_ref_resp = client.post(
            "/api/wardrobe/generate-tryon",
            headers=headers,
            json={"character_id": "char_linxi", "name": "雾蓝针织裙", "description": "雾蓝针织裙"},
        )
        assert no_ref_resp.status_code == 400
        assert no_ref_resp.json()["error"]["code"] == "ERR_CHARACTER_REF_REQUIRED"

        # Upload character ref + garment asset -> 200 with auto_recognize & V5 [character, costume]
        assert (
            client.post(
                "/api/characters/char_linxi/reference-image",
                headers=headers,
                files={"file": ("char.png", _make_png(20, 30), "image/png")},
            ).status_code
            == 200
        )
        up = client.post(
            "/api/wardrobe/assets",
            headers=headers,
            files={"file": ("garment.png", _make_png(20, 20, (100, 140, 200)), "image/png")},
        )
        assert up.status_code == 200
        src_asset_id = up.json()["asset_id"]

        gen = client.post(
            "/api/wardrobe/generate-tryon",
            headers=headers,
            json={
                "character_id": "char_linxi",
                "source_image_asset_id": src_asset_id,
                "auto_recognize": True,
            },
        )
        assert gen.status_code == 200, gen.text
        body = gen.json()
        assert body["image_style"] == "character_tryon"
        assert body["recognized"]["name"] == "雾蓝针织百褶裙"
        assert body["ref_meta"]["used_costume_reference"] is True
        assert _extract_base_captions(recorded_nai[-1]) == ["character", "costume"]

        # Multipart upload with application/octet-stream Content-Type MUST use magic-detected image/png
        gen_mp = client.post(
            "/api/wardrobe/generate-tryon",
            headers=headers,
            data={"character_id": "char_linxi", "auto_recognize": "true"},
            files={"file": ("garment.bin", _make_png(20, 20, (120, 160, 210)), "application/octet-stream")},
        )
        assert gen_mp.status_code == 200, gen_mp.text
        last_vision_dump = json.dumps(stub_llm.calls[-1]["messages"], ensure_ascii=False)
        assert "data:image/png;base64," in last_vision_dump
        assert "application/octet-stream" not in last_vision_dump

        # Cross-character source_image_asset_id MUST be rejected with HTTP 403 ERR_WARDROBE_ITEM_FORBIDDEN
        assert (
            client.post(
                "/api/characters",
                headers=headers,
                json={"id": "char_baitao", "name": "白桃", "persona_text": "短发少女白桃"},
            ).status_code
            == 201
        )
        up_b = client.post(
            "/api/wardrobe/assets",
            headers=headers,
            files={"file": ("baitao.png", _make_png(20, 20, (90, 180, 130)), "image/png")},
        )
        assert up_b.status_code == 200
        baitao_aid = up_b.json()["asset_id"]
        assert (
            client.post(
                "/api/wardrobe/items",
                headers=headers,
                json={
                    "character_id": "char_baitao",
                    "name": "白桃专属格裙",
                    "category": "outdoor",
                    "description": "绿白格子百褶裙",
                    "image_asset_id": baitao_aid,
                },
            ).status_code
            == 201
        )
        cross_resp = client.post(
            "/api/wardrobe/generate-tryon",
            headers=headers,
            json={"character_id": "char_linxi", "source_image_asset_id": baitao_aid},
        )
        assert cross_resp.status_code == 403, cross_resp.text
        assert cross_resp.json()["error"]["code"] == "ERR_WARDROBE_ITEM_FORBIDDEN"


# ---------------------------------------------------------------------------
# 5. Chat Image Generation Visual Loop (Case A, Case B, Tag Guard)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_chat_image_case_a_tryon_replaces_default_ref_solo_and_two_person(
    tmp_path: Path,
) -> None:
    """[STUB: HTTP upstream + LLM] Wearing character_tryon replaces default ref with role='character_mainoutfit'."""
    cfg = Settings(data_dir=tmp_path / "chat_case_a")
    cfg.ensure_data_dirs()
    db = Database(cfg.db_path)
    await db.connect()
    try:
        await run_migrations(db)

        # Distinct aspect ratios to prove wire image identity mathematically after Pillow padding:
        # - Default character ref: 36x24 landscape -> padded to 1536x1024
        # - Try-on wardrobe portrait: 24x36 portrait -> padded to 1024x1536
        default_ref_saved = save_character_asset(cfg, _make_png(36, 24, (30, 60, 210)), "linxi_default.png")
        tryon_saved = save_wardrobe_asset(cfg, _make_png(24, 36, (220, 90, 140)), "linxi_tryon.png")

        await _seed_character(
            db,
            char_id="char_linxi",
            name="林汐",
            persona_text="银色长发、琥珀眼眸，平时常穿黑色哥特连衣裙。",
            appearance_tags="silver long hair, amber eyes, black gothic dress",
            ref_image_asset_id=default_ref_saved["asset_id"],
            ref_image_etag=default_ref_saved["etag"],
            sort_order=0,
        )
        await _seed_character(
            db,
            char_id="char_baitao",
            name="白桃",
            persona_text="栗色短发、碧绿眼睛的元气少女白桃。",
            appearance_tags="short brown hair, green eyes",
            sort_order=1,
        )

        today_str = datetime.now(timezone.utc).astimezone(TZ).strftime("%Y-%m-%d")
        await update_town_weather(db, "晴朗微凉 18°C", local_date=today_str)

        tryon_item = await create_wardrobe_item(
            db,
            "char_linxi",
            name="奶油针织格裙",
            category="outdoor",
            description="米白色针织开衫内搭白衬衫与藏青百褶裙",
            visual_tags="cream knit cardigan, white blouse, navy pleated skirt",
            image_asset_id=tryon_saved["asset_id"],
            image_etag=tryon_saved["etag"],
            image_style="character_tryon",
        )
        await wear_outfit(db, "char_linxi", wardrobe_item_id=tryon_item["id"], local_date=today_str)

        out_zip = _make_zip([("image_0.png", _make_png(32, 48, (180, 160, 140)))])
        recorded_wire: list[dict[str, Any]] = []

        def _nai_handler(request: httpx.Request) -> httpx.Response:
            recorded_wire.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(200, content=out_zip, headers={"Content-Type": "application/zip"})

        img_svc = ImageGenService(
            db=db,
            settings=cfg,
            secrets=SecretManager(cfg.secret_path),
            transport=httpx.MockTransport(_nai_handler),
        )
        # Configure strength=0.95 -> Case A solo clamps to TRYON_SINGLE_CHAR_REF_STRENGTH_MAX (0.90)
        await img_svc.update_config(
            {
                "enabled": True,
                "active_backend": "nai_native",
                "nai_native": {
                    "base_url": "https://nai-chat-case-a.example.com",
                    "api_key": "pst-case-a-key",
                    "model": "nai-diffusion-5-full",
                    "enable_char_reference": True,
                    "char_reference_strength": 0.95,
                    "char_reference_fidelity": 0.60,
                },
            }
        )

        timeline = TimelineService(db=db, settings=cfg)
        ws_hub = RecordingWSHub()
        char_msg = await timeline.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="character",
            sender_id="char_linxi",
            visible_char_ids=["char_linxi", "char_baitao"],
            content="我刚泡好红茶，正坐在客厅窗边看书呢。",
        )

        llm = StubLLMClient(
            responses=[
                # 1) Solo scene with high cfg_strength=0.95 (clamped to 0.90)
                json.dumps(
                    {
                        "framing_mode": "solo_scene",
                        "prompt": "1girl, solo, silver long hair, amber eyes, cream knit cardigan, white blouse, navy pleated skirt, reading by window",
                        "char_captions": [],
                    },
                    ensure_ascii=False,
                ),
                # 2) Solo selfie with low cfg_strength=0.60 (clamped up to 0.75)
                "1girl, solo, selfie, looking at viewer, holding phone, silver long hair, amber eyes, cream knit cardigan, cozy living room",
                # 3) Two-person scene (strength dropped to 0.60; char_captions[0] omits Linxi's outfit -> restored ONLY in slot 0)
                json.dumps(
                    {
                        "framing_mode": "two_person",
                        "prompt": "2girls, cozy living room, afternoon tea",
                        "char_captions": [
                            {
                                "char_caption": "1girl, silver long hair, amber eyes, pouring black tea, smiling",
                                "centers": [{"x": 0.3, "y": 0.5}],
                            },
                            {
                                "char_caption": "1girl, short brown hair, green eyes, holding teacup",
                                "centers": [{"x": 0.7, "y": 0.5}],
                            },
                        ],
                    },
                    ensure_ascii=False,
                ),
            ]
        )

        # (A1) Solo scene: try-on portrait replaces default ref, role=character_mainoutfit, strength clamped to 0.90
        res_solo = await generate_image_for_message(
            db=db,
            llm_client=llm,
            image_gen_service=img_svc,
            timeline_service=timeline,
            ws_hub=ws_hub,
            message_id=int(char_msg["id"]),
            mode="scene",
            companion_char_ids=[],
        )
        assert res_solo["ok"] is True
        p_solo = recorded_wire[0]["parameters"]
        assert len(p_solo["director_reference_images"]) == 1
        w_solo, h_solo = _decode_wire_ref_dimensions(p_solo["director_reference_images"][0])
        assert w_solo is not None and h_solo is not None and w_solo < h_solo, (
            f"Expected portrait try-on ref (w < h), got {w_solo}x{h_solo}"
        )
        assert _extract_base_captions(recorded_wire[0]) == ["character_mainoutfit"]
        assert p_solo["director_reference_strength_values"] == [TRYON_SINGLE_CHAR_REF_STRENGTH_MAX]
        assert TRYON_SINGLE_CHAR_REF_STRENGTH_MIN <= p_solo["director_reference_strength_values"][0] <= TRYON_SINGLE_CHAR_REF_STRENGTH_MAX
        # Case A MUST NOT inject default outfit negative exclusions
        assert "black gothic dress" not in p_solo["negative_prompt"].lower()
        assert res_solo["char_ref_roles"] == ["character_mainoutfit"]
        assert res_solo["char_ref_sources"] == ["outfit_tryon"]

        # (A2) Solo selfie with cfg_strength=0.60 -> clamped up to TRYON_SINGLE_CHAR_REF_STRENGTH_MIN (0.75)
        await img_svc.update_config({"nai_native": {"char_reference_strength": 0.60}})
        res_selfie = await generate_image_for_message(
            db=db,
            llm_client=llm,
            image_gen_service=img_svc,
            timeline_service=timeline,
            ws_hub=ws_hub,
            message_id=int(char_msg["id"]),
            mode="selfie",
            companion_char_ids=[],
        )
        assert res_selfie["ok"] is True
        p_selfie = recorded_wire[1]["parameters"]
        assert _extract_base_captions(recorded_wire[1]) == ["character_mainoutfit"]
        assert p_selfie["director_reference_strength_values"] == [TRYON_SINGLE_CHAR_REF_STRENGTH_MIN]

        # (A3) Two-person scene: uses try-on portrait with role=character_mainoutfit, strength == 0.60
        await img_svc.update_config({"nai_native": {"char_reference_strength": 0.85}})
        res_duo = await generate_image_for_message(
            db=db,
            llm_client=llm,
            image_gen_service=img_svc,
            timeline_service=timeline,
            ws_hub=ws_hub,
            message_id=int(char_msg["id"]),
            mode="scene",
            companion_char_ids=["char_baitao"],
        )
        assert res_duo["ok"] is True
        p_duo = recorded_wire[2]["parameters"]
        w_duo, h_duo = _decode_wire_ref_dimensions(p_duo["director_reference_images"][0])
        assert w_duo is not None and h_duo is not None and w_duo < h_duo
        assert _extract_base_captions(recorded_wire[2]) == ["character_mainoutfit"]
        assert p_duo["director_reference_strength_values"] == [TWO_PERSON_CHAR_REF_STRENGTH_OVERRIDE]
        # Deterministic tag guard restored Linxi's outfit ONLY into slot 0, zero bleed into slot 1
        duo_captions = p_duo["v4_prompt"]["caption"]["char_captions"]
        assert len(duo_captions) == 2
        assert "cream knit cardigan" in duo_captions[0]["char_caption"].lower()
        assert "navy pleated skirt" in duo_captions[0]["char_caption"].lower()
        assert "cream knit cardigan" not in duo_captions[1]["char_caption"].lower()
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_chat_image_case_b_no_tryon_fallback_v45_fidelity_and_negative_exclusion(
    tmp_path: Path,
) -> None:
    """[STUB: HTTP upstream + LLM] Legacy item_display or image-less outfit falls back to default ref + V4.5 fidelity=0.60 + safe negative exclusion."""
    cfg = Settings(data_dir=tmp_path / "chat_case_b")
    cfg.ensure_data_dirs()
    db = Database(cfg.db_path)
    await db.connect()
    try:
        await run_migrations(db)

        # Default ref is 36x24 landscape (1536x1024), flat-lay item_display is 24x36 portrait
        default_ref_saved = save_character_asset(cfg, _make_png(36, 24, (40, 70, 200)), "linxi_default.png")
        flatlay_saved = save_wardrobe_asset(cfg, _make_png(24, 36, (230, 180, 90)), "flatlay.png")

        await _seed_character(
            db,
            char_id="char_linxi",
            name="林汐",
            persona_text="银色长发、琥珀色眼眸，平时常穿黑色哥特洛丽塔连衣裙和白色连帽卫衣。",
            appearance_tags="silver long hair, amber eyes, black gothic lolita dress, white hoodie, leather boots",
            ref_image_asset_id=default_ref_saved["asset_id"],
            ref_image_etag=default_ref_saved["etag"],
        )

        today_str = datetime.now(timezone.utc).astimezone(TZ).strftime("%Y-%m-%d")
        await update_town_weather(db, "多云微凉 16°C", local_date=today_str)

        # Item 1: legacy item_display (flat lay) wearing white hoodie + denim skirt + sneakers
        # (white hoodie overlaps persona/appearance_tags -> MUST NOT be negatively excluded!)
        flat_item = await create_wardrobe_item(
            db,
            "char_linxi",
            name="白色连帽卫衣牛仔裙",
            category="outdoor",
            description="宽松白色连帽卫衣搭配浅蓝牛仔短裙与帆布鞋",
            visual_tags="white hoodie, light blue denim skirt, canvas sneakers",
            image_asset_id=flatlay_saved["asset_id"],
            image_etag=flatlay_saved["etag"],
            image_style="item_display",
        )
        await wear_outfit(db, "char_linxi", wardrobe_item_id=flat_item["id"], local_date=today_str)

        out_zip = _make_zip([("image_0.png", _make_png(32, 48, (150, 190, 170)))])
        recorded_wire: list[dict[str, Any]] = []

        def _nai_handler(request: httpx.Request) -> httpx.Response:
            recorded_wire.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(200, content=out_zip, headers={"Content-Type": "application/zip"})

        img_svc = ImageGenService(
            db=db,
            settings=cfg,
            secrets=SecretManager(cfg.secret_path),
            transport=httpx.MockTransport(_nai_handler),
        )
        # V4.5 with high configured fidelity=0.88 & strength=0.85 -> Case B lowers to fidelity=0.60 & strength=0.82
        await img_svc.update_config(
            {
                "enabled": True,
                "active_backend": "nai_native",
                "nai_native": {
                    "base_url": "https://nai-chat-case-b.example.com",
                    "api_key": "pst-case-b-key",
                    "model": "nai-diffusion-4-5-full",
                    "enable_char_reference": True,
                    "char_reference_strength": 0.85,
                    "char_reference_fidelity": 0.88,
                },
            }
        )

        timeline = TimelineService(db=db, settings=cfg)
        ws_hub = RecordingWSHub()
        char_msg = await timeline.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="character",
            sender_id="char_linxi",
            visible_char_ids=["char_linxi"],
            content="我穿了宽松白卫衣和牛仔裙，正准备出门散步呢。",
        )

        llm = StubLLMClient(
            responses=[
                json.dumps(
                    {
                        "framing_mode": "solo_scene",
                        "prompt": "1girl, solo, silver long hair, amber eyes, white hoodie, light blue denim skirt, park path",
                        "char_captions": [],
                    },
                    ensure_ascii=False,
                ),
                json.dumps(
                    {
                        "framing_mode": "solo_scene",
                        "prompt": "1girl, solo, silver long hair, amber eyes, beige trench coat, coffee shop",
                        "char_captions": [],
                    },
                    ensure_ascii=False,
                ),
            ]
        )

        # (B1) Legacy item_display image -> MUST fall back to default character ref (landscape w > h)
        res_flat = await generate_image_for_message(
            db=db,
            llm_client=llm,
            image_gen_service=img_svc,
            timeline_service=timeline,
            ws_hub=ws_hub,
            message_id=int(char_msg["id"]),
            mode="scene",
            companion_char_ids=[],
        )
        assert res_flat["ok"] is True
        p_flat = recorded_wire[0]["parameters"]
        w_ref, h_ref = _decode_wire_ref_dimensions(p_flat["director_reference_images"][0])
        assert w_ref is not None and h_ref is not None and w_ref > h_ref, (
            f"Expected landscape default char ref (w > h), got {w_ref}x{h_ref}"
        )
        assert _extract_base_captions(recorded_wire[0]) == ["character"]
        assert res_flat["char_ref_sources"] == ["character_default"]
        assert p_flat["director_reference_strength_values"] == [NON_TRYON_OUTFIT_SINGLE_STRENGTH_MAX]
        # V4.5 fidelity=0.60 -> secondary_strength = round(1.0 - 0.60, 3) = 0.4
        assert p_flat["director_reference_secondary_strength_values"] == [round(1.0 - NON_TRYON_OUTFIT_V45_FIDELITY, 3)]

        neg_lower = p_flat["negative_prompt"].lower()
        assert "black gothic lolita dress" in neg_lower
        # Currently worn 'white hoodie' & permanent traits MUST NOT be injected into negative_prompt!
        assert "white hoodie" not in neg_lower
        assert "silver long hair" not in neg_lower
        assert "amber eyes" not in neg_lower

        # (B2) Image-less wardrobe item -> same Case B fallback & negative exclusion of old dress/hoodie
        no_img_item = await create_wardrobe_item(
            db,
            "char_linxi",
            name="燕麦色长风衣",
            category="outdoor",
            description="燕麦色双排扣长风衣配米白围巾",
            visual_tags="beige trench coat, cream scarf",
            image_asset_id=None,
        )
        await wear_outfit(db, "char_linxi", wardrobe_item_id=no_img_item["id"], local_date=today_str)

        res_noimg = await generate_image_for_message(
            db=db,
            llm_client=llm,
            image_gen_service=img_svc,
            timeline_service=timeline,
            ws_hub=ws_hub,
            message_id=int(char_msg["id"]),
            mode="scene",
            companion_char_ids=[],
        )
        assert res_noimg["ok"] is True
        p_noimg = recorded_wire[1]["parameters"]
        assert _extract_base_captions(recorded_wire[1]) == ["character"]
        assert p_noimg["director_reference_secondary_strength_values"] == [0.4]
        neg_noimg = p_noimg["negative_prompt"].lower()
        assert "black gothic lolita dress" in neg_noimg
        assert "white hoodie" in neg_noimg
        assert "beige trench coat" not in neg_noimg
    finally:
        await db.close()


def test_deterministic_outfit_tag_guard_restores_missing_cleans_conflicts_and_skips_selfie_shoes() -> None:
    """Pure Python deterministic tag guard restores omitted outfit tags, strips cross-category stale clothes, and protects selfie framing."""
    # 1. Restores omitted core garment tags near front of character description (full scene)
    llm_omitted = "1girl, solo, silver long hair, amber eyes, smiling gently, cozy bookstore, warm afternoon light"
    outfit_vtags = "cream knit cardigan, navy pleated skirt, brown leather boots"
    guarded_scene = _enforce_outfit_visual_tags(llm_omitted, outfit_vtags, framing_mode="solo_scene")
    g_lower = guarded_scene.lower()
    assert "cream knit cardigan" in g_lower
    assert "navy pleated skirt" in g_lower
    assert "brown leather boots" in g_lower
    assert g_lower.index("cream knit cardigan") < g_lower.index("cozy bookstore")

    # 2. Cross-category conflict cleanup (dress worn -> strips stale hoodie/jeans/tracksuit, keeps accessories & NAI weights,
    #    and when primary garment is missing it deterministically restores missing outfit tags)
    llm_stale_casual = (
        "1girl, solo, silver long hair, 1.1::white oversized hoodie, silver necklace::, "
        "blue jeans, casual tracksuit, white ruffled apron, cozy cafe"
    )
    maid_vtags = "black gothic maid dress, white ruffled apron, lace headdress"
    guarded_maid = _enforce_outfit_visual_tags(llm_stale_casual, maid_vtags, framing_mode="solo_scene")
    m_lower = guarded_maid.lower()
    assert "white oversized hoodie" not in m_lower
    assert "blue jeans" not in m_lower
    assert "casual tracksuit" not in m_lower
    assert "black gothic maid dress" in m_lower
    assert "white ruffled apron" in m_lower
    assert "lace headdress" in m_lower
    assert "silver necklace" in m_lower  # accessory preserved
    assert "1.1::" in guarded_maid  # NAI weight block preserved intact

    # 3. Reverse conflict cleanup (casual worn -> strips stale gothic lolita / maid / evening gown,
    #    keeps current hoodie & restores omitted bottom/footwear)
    llm_stale_dress = (
        "1girl, solo, short brown hair, black gothic lolita dress, evening gown, "
        "beige oversized hoodie, park bench"
    )
    casual_vtags = "beige oversized hoodie, blue jeans, white sneakers"
    guarded_casual = _enforce_outfit_visual_tags(llm_stale_dress, casual_vtags, framing_mode="solo_scene")
    c_lower = guarded_casual.lower()
    assert "black gothic lolita dress" not in c_lower
    assert "evening gown" not in c_lower
    assert "beige oversized hoodie" in c_lower
    assert "blue jeans" in c_lower
    assert "white sneakers" in c_lower

    # 4. Selfie / upper_body framing MUST NOT force boots, heels, shoes, or stockings
    llm_selfie = "1girl, solo, selfie, looking at viewer, holding phone, silver long hair, amber eyes, warm cafe"
    full_outfit_with_shoes = (
        "cream knit cardigan, plaid pleated skirt, knee-high socks, brown leather boots, black heels"
    )
    guarded_selfie = _enforce_outfit_visual_tags(llm_selfie, full_outfit_with_shoes, framing_mode="selfie")
    s_lower = guarded_selfie.lower()
    assert "cream knit cardigan" in s_lower
    for forbidden_foot in ("brown leather boots", "black heels", "knee-high socks"):
        assert forbidden_foot not in s_lower, f"selfie must not inject footwear/legwear {forbidden_foot!r}: {guarded_selfie!r}"

    # 5. Multi-character char_captions reinforcement targets each slot independently and honors base upper_body framing
    slots = [
        {"char_caption": "1girl, silver long hair, amber eyes, smiling", "centers": [{"x": 0.3, "y": 0.5}]},
        {"char_caption": "1girl, short brown hair, green eyes, waving", "centers": [{"x": 0.7, "y": 0.5}]},
    ]
    reinforced_slots = _enforce_outfit_visual_tags_on_char_captions(
        slots,
        primary_outfit_visual_tags="cream knit cardigan, white blouse, brown leather boots",
        framing_mode="two_person",
        base_prompt_text="2girls, upper body, cozy cafe, warm light",
        primary_slot_index=0,
        companion_slot_visual_tags={1: "mint green sweater, plaid skirt, canvas shoes"},
    )
    slot0_lower = reinforced_slots[0]["char_caption"].lower()
    slot1_lower = reinforced_slots[1]["char_caption"].lower()
    assert "cream knit cardigan" in slot0_lower
    assert "brown leather boots" not in slot0_lower
    assert "mint green sweater" not in slot0_lower
    assert "mint green sweater" in slot1_lower
    assert "canvas shoes" not in slot1_lower
    assert "cream knit cardigan" not in slot1_lower

    # 6. Direct check on _extract_default_outfit_negative_tags: excludes currently worn garment family & keeps traits safe
    neg_tags = _extract_default_outfit_negative_tags(
        {
            "appearance_tags": "long silver hair, red eyes, white cat ears, black gothic lolita dress, school uniform",
            "persona_text": "银发红瞳猫娘，常穿黑色哥特连衣裙和学院制服。",
        },
        {
            "name": "水手学院制服",
            "category": "outdoor",
            "description": "蓝白水手学院制服裙",
            "visual_tags": "navy sailor school uniform, pleated skirt",
        },
    )
    neg_joined = ", ".join(neg_tags).lower()
    assert "black gothic lolita dress" in neg_joined
    assert "school uniform" not in neg_joined
    assert "silver hair" not in neg_joined
    assert "cat ears" not in neg_joined


# ---------------------------------------------------------------------------
# 6. Peer Review P0/P1 Reverse Regression Guards
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p0_1_wardrobe_match_blocks_explicit_color_contradiction_and_keeps_same_family(
    tmp_path: Path,
) -> None:
    """Explicitly contradictory colors return None (never swallowing real outfit changes), while same-family & no-color match."""
    cfg = Settings(data_dir=tmp_path / "p0_1_color_guard")
    cfg.ensure_data_dirs()
    db = Database(cfg.db_path)
    await db.connect()
    try:
        await run_migrations(db)
        await _seed_character(
            db,
            char_id="char_linxi",
            name="林汐",
            persona_text="银发少女林汐",
            bedroom_room_id="home_char_a_bedroom",
        )

        white_hoodie = await create_wardrobe_item(
            db,
            "char_linxi",
            name="白色连帽卫衣",
            category="outdoor",
            description="宽松纯白色连帽卫衣配灰色棉裤",
            visual_tags="white hoodie, grey sweatpants",
        )
        pink_skirt = await create_wardrobe_item(
            db,
            "char_linxi",
            name="粉色百褶裙",
            category="outdoor",
            description="浅粉色高腰百褶短裙",
            visual_tags="pastel pink pleated skirt",
        )
        cream_knit = await create_wardrobe_item(
            db,
            "char_linxi",
            name="奶白针织衫",
            category="outdoor",
            description="奶白色宽松麻花针织衫",
            visual_tags="cream knit sweater",
        )
        maid_dress = await create_wardrobe_item(
            db,
            "char_linxi",
            name="星夜茶会哥特女仆裙",
            category="special",
            description="丝绒哥特女仆连衣裙配荷叶边围裙",
            visual_tags="gothic maid dress, ruffled apron",
        )
        red_dress = await create_wardrobe_item(
            db,
            "char_linxi",
            name="红裙",
            category="formal",
            description="正红色修身连衣裙",
            visual_tags="red dress",
        )
        blue_jacket = await create_wardrobe_item(
            db,
            "char_linxi",
            name="浅蓝牛仔外套",
            category="outdoor",
            description="浅蓝色水洗牛仔短外套",
            visual_tags="light blue denim jacket",
        )

        # (A) Contradictory explicit colors MUST NOT match even when worn as current_outfit
        cur_white_hoodie = {
            "wardrobe_item_id": white_hoodie["id"],
            "name": white_hoodie["name"],
            "description": white_hoodie["description"],
        }
        assert (
            await match_wardrobe_item_by_text(
                db,
                "char_linxi",
                "换上了黑色连帽卫衣",
                current_outfit=cur_white_hoodie,
            )
            is None
        )
        assert (
            await match_wardrobe_item_by_text(
                db,
                "char_linxi",
                "换成了黑色百褶裙",
                current_outfit={"wardrobe_item_id": pink_skirt["id"], "name": pink_skirt["name"]},
            )
            is None
        )
        assert await match_wardrobe_item_by_text(db, "char_linxi", "黑色牛仔外套") is None
        assert await match_wardrobe_item_by_text(db, "char_linxi", "粉红裙") is None
        assert await match_wardrobe_item_by_text(db, "char_linxi", "红色针织衫") is None

        # (B) Same color family & no-explicit-color abbreviations MUST still match cleanly
        matched_cream = await match_wardrobe_item_by_text(db, "char_linxi", "米白针织衫")
        assert matched_cream is not None and matched_cream["id"] == cream_knit["id"]

        matched_maid = await match_wardrobe_item_by_text(
            db,
            "char_linxi",
            "穿着星夜茶会女仆裙在咖啡馆喝红茶",
            current_outfit={"wardrobe_item_id": maid_dress["id"], "name": maid_dress["name"]},
        )
        assert matched_maid is not None and matched_maid["id"] == maid_dress["id"]

        matched_blue = await match_wardrobe_item_by_text(db, "char_linxi", "天蓝牛仔外套")
        assert matched_blue is not None and matched_blue["id"] == blue_jacket["id"]

        matched_red = await match_wardrobe_item_by_text(db, "char_linxi", "红裙")
        assert matched_red is not None and matched_red["id"] == red_dress["id"]

        # (C) End-to-end schedule_revisor: changing from worn 白色连帽卫衣 -> off-wardrobe 黑色连帽卫衣 is NOT swallowed!
        target_date = "2026-12-10"
        now_dt = datetime(2026, 12, 10, 15, 0, tzinfo=TZ)
        sched_svc = ScheduleService(
            db=db,
            settings=cfg,
            llm_client=StubLLMClient(
                responses=[
                    {
                        "town_weather": "多云微凉 15°C",
                        "daily_outfit": white_hoodie["description"],
                        "outfit_item_id": white_hoodie["id"],
                        "slots": _make_diverse_24h_slots("home_char_a_bedroom"),
                    }
                ]
            ),
            ws_hub=RecordingWSHub(),
            calendar_fn=get_calendar_context,
        )
        await sched_svc.generate_daily_schedule("char_linxi", local_date=target_date, now=now_dt)
        await wear_outfit(db, "char_linxi", wardrobe_item_id=white_hoodie["id"], local_date=target_date)

        sched_svc.llm_client = StubLLMClient(
            responses=[
                {
                    "should_revise": True,
                    "daily_outfit": "换上了黑色连帽卫衣",
                    "revisions": [
                        {
                            "local_date": target_date,
                            "hour": 16,
                            "timing": "scheduled",
                            "room_id": "park_lake",
                            "activity": "穿着黑色连帽卫衣去湖边散步",
                            "reason": "出门前换上了黑色连帽卫衣",
                        }
                    ],
                }
            ]
        )
        rev = await sched_svc.revise_from_interaction(
            "char_linxi",
            "下午四点去湖边散步吧，你换件黑色连帽卫衣",
            reply_content="好呀，我已经换上黑色连帽卫衣了！",
            now=now_dt,
        )
        assert rev["revised"] is True
        cur_after = await get_current_outfit(db, "char_linxi", local_date=target_date)
        assert cur_after is not None
        assert cur_after["wardrobe_item_id"] is None
        assert "黑色连帽卫衣" in cur_after["description"]
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_p0_2_generate_tryon_blocks_cross_char_asset_403_and_trusts_magic_mime(
    tmp_path: Path,
) -> None:
    """[STUB: HTTP upstream + LLM] Cross-character source_image_asset_id raises 403 and octet-stream uses magic image/png."""
    cfg = Settings(data_dir=tmp_path / "p0_2_tryon_security")
    cfg.ensure_data_dirs()
    db = Database(cfg.db_path)
    await db.connect()
    try:
        await run_migrations(db)
        ref_a = save_character_asset(cfg, _make_png(24, 36, (210, 190, 230)), "linxi_ref.png")
        ref_b = save_character_asset(cfg, _make_png(24, 36, (180, 220, 190)), "baitao_ref.png")
        await _seed_character(
            db,
            char_id="char_linxi",
            name="林汐",
            persona_text="银发少女林汐",
            appearance_tags="long silver hair, amber eyes",
            ref_image_asset_id=ref_a["asset_id"],
            ref_image_etag=ref_a["etag"],
        )
        await _seed_character(
            db,
            char_id="char_baitao",
            name="白桃",
            persona_text="短发少女白桃",
            appearance_tags="short brown hair, green eyes",
            ref_image_asset_id=ref_b["asset_id"],
            ref_image_etag=ref_b["etag"],
        )

        # Asset belonging strictly to char_baitao
        baitao_asset = save_wardrobe_asset(cfg, _make_png(24, 24, (130, 180, 120)), "baitao_skirt.png")
        await create_wardrobe_item(
            db,
            "char_baitao",
            name="薄荷绿百褶裙",
            category="outdoor",
            description="薄荷绿雪纺百褶裙",
            visual_tags="mint green pleated skirt",
            image_asset_id=baitao_asset["asset_id"],
            image_etag=baitao_asset["etag"],
        )

        out_zip = _make_zip([("image_0.png", _make_png(24, 36, (190, 210, 240)))])
        recorded_nai: list[dict[str, Any]] = []

        def _nai_handler(request: httpx.Request) -> httpx.Response:
            recorded_nai.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(200, content=out_zip, headers={"Content-Type": "application/zip"})

        img_svc = ImageGenService(
            db=db,
            settings=cfg,
            secrets=SecretManager(cfg.secret_path),
            transport=httpx.MockTransport(_nai_handler),
        )
        await img_svc.update_config(
            {
                "enabled": True,
                "active_backend": "nai_native",
                "nai_native": {
                    "base_url": "https://nai-p0-2.example.com",
                    "api_key": "pst-p0-2-key",
                    "model": "nai-diffusion-5-full",
                    "enable_char_reference": True,
                },
            }
        )
        stub_llm = StubLLMClient(
            responses=[
                {
                    "is_clothing": True,
                    "name": "藏青学院针织背心",
                    "category": "outdoor",
                    "description": "藏青色V领学院风针织背心配白衬衫",
                    "visual_tags": "navy knit vest, white collared shirt",
                    "seasons": ["autumn"],
                    "weather_tags": ["微凉"],
                }
            ]
        )
        wardrobe_svc = WardrobeService(
            db=db,
            settings=cfg,
            llm_client=stub_llm,
            ws_hub=RecordingWSHub(),
            image_gen_service=img_svc,
        )

        # (A) char_linxi referencing char_baitao's asset MUST fail with HTTP 403 ERR_WARDROBE_ITEM_FORBIDDEN
        with pytest.raises(AppError) as forbidden_exc:
            await wardrobe_svc.generate_tryon(
                "char_linxi",
                source_image_asset_id=baitao_asset["asset_id"],
                auto_recognize=True,
            )
        assert forbidden_exc.value.status_code == 403
        assert forbidden_exc.value.code == "ERR_WARDROBE_ITEM_FORBIDDEN"
        assert len(stub_llm.calls) == 0
        assert len(recorded_nai) == 0

        # (B) Client supplies generic application/octet-stream for PNG bytes -> MUST use magic-detected image/png!
        png_bytes = _make_png(24, 24, (70, 90, 150))
        res_octet = await wardrobe_svc.generate_tryon(
            "char_linxi",
            source_image_bytes=png_bytes,
            source_image_mime="application/octet-stream",
            auto_recognize=True,
        )
        assert res_octet["image_style"] == "character_tryon"
        assert len(stub_llm.calls) == 1
        # Verify vision data URI uses image/png and NEVER application/octet-stream
        vision_payload_dump = json.dumps(stub_llm.calls[0]["messages"], ensure_ascii=False)
        assert "data:image/png;base64," in vision_payload_dump
        assert "application/octet-stream" not in vision_payload_dump
        assert len(recorded_nai) == 1
    finally:
        await db.close()


def test_p1_1_negative_tags_not_cleared_by_standalone_color_token() -> None:
    """Standalone color tokens like 'black' from translate_outfit_to_visual_tags MUST NOT wipe 'black gothic lolita dress'."""
    translated = translate_outfit_to_visual_tags(
        name="黑色运动卫衣配黑色长裤",
        description="黑色连帽运动卫衣搭配黑色运动长裤",
    )
    assert "black" in [t.strip().lower() for t in translated.split(",")]
    assert "hoodie" in translated.lower()
    assert "trousers" in translated.lower()

    neg_tags = _extract_default_outfit_negative_tags(
        {
            "appearance_tags": "silver long hair, red eyes, black gothic lolita dress, white hoodie",
            "persona_text": "银发红瞳少女，平时常穿黑色哥特洛丽塔连衣裙。",
        },
        {
            "name": "黑色运动卫衣配黑色长裤",
            "category": "outdoor",
            "description": "黑色连帽运动卫衣搭配黑色运动长裤",
            "visual_tags": translated,
        },
    )
    neg_lower = [t.lower() for t in neg_tags]
    assert "black gothic lolita dress" in neg_lower, (
        f"Standalone 'black' token must NOT strip 'black gothic lolita dress' from negative tags: {neg_tags!r}"
    )
    assert "white hoodie" not in neg_lower


def test_p1_2_multi_companion_char_captions_matches_actual_companion_and_skips_ambiguous() -> None:
    """Multi-companion scene reinforces the matched companion slot instead of blindly using companion_chars[0]."""
    comp_suwan = {
        "id": "char_suwan",
        "name": "苏晚",
        "appearance_tags": "long black hair, violet eyes",
    }
    comp_baitao = {
        "id": "char_baitao",
        "name": "白桃",
        "appearance_tags": "short brown hair, green eyes",
    }
    comp_outfits = {
        "char_suwan": {
            "name": "酒红丝绒大衣",
            "category": "outdoor",
            "description": "酒红色长款丝绒大衣",
            "visual_tags": "burgundy velvet coat, black pleated skirt",
        },
        "char_baitao": {
            "name": "薄荷绿针织格裙",
            "category": "outdoor",
            "description": "薄荷绿针织毛衣配格子百褶裙",
            "visual_tags": "mint green sweater, plaid skirt",
        },
    }
    primary_outfit = {
        "name": "奶油针织衫",
        "category": "outdoor",
        "description": "米白色针织开衫",
        "visual_tags": "cream knit cardigan, white blouse",
    }

    # (A) Fallback synthesis with dialogue naming companion_chars[1] (白桃) -> slot 1 gets 白桃's outfit, NOT 苏晚's
    composed_fallback = _parse_scene_prompt_response(
        json.dumps(
            {
                "framing_mode": "two_person",
                "includes_protagonist": False,
                "prompt": "2girls, cozy cafe, afternoon tea",
                "char_captions": [],
            },
            ensure_ascii=False,
        ),
        backend_type="nai_native",
        target_text="白桃，这杯草莓奶昔分你一半呀！",
        recent_messages=[],
        has_companions=True,
        primary_appearance_tags="silver long hair, amber eyes",
        primary_outfit=primary_outfit,
        user_persona={},
        companion_chars=[comp_suwan, comp_baitao],
        companion_outfits=comp_outfits,
    )
    assert len(composed_fallback.char_captions) == 2
    slot1_fb = composed_fallback.char_captions[1]["char_caption"].lower()
    assert "mint green sweater" in slot1_fb
    assert "burgundy velvet coat" not in slot1_fb

    # (B) LLM char_captions with 白桃's appearance traits but omitted outfit -> reinforces with 白桃's visual_tags
    composed_llm = _parse_scene_prompt_response(
        json.dumps(
            {
                "framing_mode": "two_person",
                "includes_protagonist": False,
                "prompt": "2girls, sunlit bookstore",
                "char_captions": [
                    {"char_caption": "1girl, silver long hair, amber eyes, holding book", "centers": [{"x": 0.3, "y": 0.5}]},
                    {"char_caption": "1girl, short brown hair, green eyes, smiling gently", "centers": [{"x": 0.7, "y": 0.5}]},
                ],
            },
            ensure_ascii=False,
        ),
        backend_type="nai_native",
        target_text="大家都在看书呢。",
        recent_messages=[],
        has_companions=True,
        primary_appearance_tags="silver long hair, amber eyes",
        primary_outfit=primary_outfit,
        user_persona={},
        companion_chars=[comp_suwan, comp_baitao],
        companion_outfits=comp_outfits,
    )
    slot1_llm = composed_llm.char_captions[1]["char_caption"].lower()
    assert "mint green sweater" in slot1_llm
    assert "burgundy velvet coat" not in slot1_llm

    # (C) Ambiguous multi-companion slot (neither appearance nor dialogue identifies who) -> skip without misassigning!
    composed_ambig = _parse_scene_prompt_response(
        json.dumps(
            {
                "framing_mode": "two_person",
                "includes_protagonist": False,
                "prompt": "2girls, living room",
                "char_captions": [
                    {"char_caption": "1girl, silver long hair, amber eyes, waving", "centers": [{"x": 0.3, "y": 0.5}]},
                    {"char_caption": "1girl, sitting on sofa, drinking tea", "centers": [{"x": 0.7, "y": 0.5}]},
                ],
            },
            ensure_ascii=False,
        ),
        backend_type="nai_native",
        target_text="客厅里好暖和呀。",
        recent_messages=[],
        has_companions=True,
        primary_appearance_tags="silver long hair, amber eyes",
        primary_outfit=primary_outfit,
        user_persona={},
        companion_chars=[comp_suwan, comp_baitao],
        companion_outfits=comp_outfits,
    )
    slot1_ambig = composed_ambig.char_captions[1]["char_caption"].lower()
    assert "burgundy velvet coat" not in slot1_ambig
    assert "mint green sweater" not in slot1_ambig


@pytest.mark.asyncio
async def test_p1_3_v5_multi_ref_400_does_not_pollute_mainoutfit_cache_and_tracks_user_drop() -> None:
    """[STUB: HTTP upstream] Dual-ref 400 (relay rejects >1 ref) MUST NOT poison 24h character_mainoutfit cache."""
    tryon_png = _make_png(24, 36, (215, 130, 155))
    user_png = _make_png(24, 36, (100, 145, 220))
    companion_png = _make_png(24, 36, (120, 200, 140))
    out_zip = _make_zip([("image_0.png", _make_png(32, 48, (150, 185, 200)))])
    origin = "https://relay-no-multiref-p1-3.example.com"

    recorded: list[dict[str, Any]] = []

    def _no_multiref_handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        recorded.append(payload)
        imgs = payload.get("parameters", {}).get("director_reference_images", [])
        if len(imgs) > 1:
            return httpx.Response(
                400,
                json={"message": "relay only supports single director_reference image"},
            )
        return httpx.Response(200, content=out_zip, headers={"Content-Type": "application/zip"})

    provider = NaiNativeProvider(
        base_url=origin,
        api_key="pst-p1-3-key",
        model="nai-diffusion-5-full",
        enable_char_reference=True,
        transport=httpx.MockTransport(_no_multiref_handler),
    )

    # Round 1: dual-ref [character_mainoutfit, user_persona] fails on multi-ref (both Step 0 & Step 1 return 400),
    # then succeeds at single ref -> user_reference_dropped_on_400 is True AND cache MUST NOT mark character_mainoutfit False!
    res_dual = await provider.generate(
        ImageGenRequest(
            prompt="1girl, 1boy, cafe window, warm afternoon",
            model="nai-diffusion-5-full",
            user_reference_included=True,
            reference_specs=[
                ReferenceImageSpec(
                    image_bytes=tryon_png,
                    role="character_mainoutfit",
                    strength=0.60,
                    source_tag="outfit_tryon",
                    mime="image/png",
                ),
                ReferenceImageSpec(
                    image_bytes=user_png,
                    role="character",
                    strength=0.60,
                    source_tag="user_persona",
                    mime="image/png",
                ),
            ],
        )
    )
    assert len(recorded) == 3
    assert _extract_base_captions(recorded[0]) == ["character_mainoutfit", "character"]
    assert _extract_base_captions(recorded[1]) == ["character", "character"]
    assert _extract_base_captions(recorded[2]) == ["character"]
    assert res_dual.meta["char_reference_used"] is True
    assert res_dual.meta["user_reference_dropped_on_400"] is True
    assert res_dual.meta["user_reference_included"] is False
    # Critical invariant: 24h capability cache MUST NOT be poisoned for character_mainoutfit!
    assert _V5_CAPTION_CAPABILITY_CACHE == {}

    # Round 2: subsequent solo scene sends strictly 1 call with character_mainoutfit directly and succeeds!
    recorded.clear()
    res_solo = await provider.generate(
        ImageGenRequest(
            prompt="1girl, solo, sunlit library",
            model="nai-diffusion-5-full",
            reference_specs=[
                ReferenceImageSpec(
                    image_bytes=tryon_png,
                    role="character_mainoutfit",
                    strength=0.84,
                    source_tag="outfit_tryon",
                    mime="image/png",
                )
            ],
        )
    )
    assert len(recorded) == 1
    assert _extract_base_captions(recorded[0]) == ["character_mainoutfit"]
    assert res_solo.meta["char_ref_roles"] == ["character_mainoutfit"]
    assert res_solo.meta["v5_caption_degraded"] is False

    # Round 3: non-user dual-ref [character_default, companion_ref] dropped on 400 MUST keep user_reference_dropped_on_400 == False
    recorded.clear()
    res_non_user_dual = await provider.generate(
        ImageGenRequest(
            prompt="2girls, park bench",
            model="nai-diffusion-5-full",
            user_reference_included=False,
            reference_specs=[
                ReferenceImageSpec(
                    image_bytes=tryon_png,
                    role="character",
                    strength=0.60,
                    source_tag="character_default",
                    mime="image/png",
                ),
                ReferenceImageSpec(
                    image_bytes=companion_png,
                    role="character",
                    strength=0.60,
                    source_tag="companion_default",
                    mime="image/png",
                ),
            ],
        )
    )
    assert len(recorded) == 2
    assert res_non_user_dual.meta["char_reference_used"] is True
    assert res_non_user_dual.meta["user_reference_dropped_on_400"] is False
