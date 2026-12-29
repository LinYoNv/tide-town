"""Unit & integration tests for Wave 1B MOSS Image (``moss_image``) backend call sites:
- ``app.image_gen.chat_image`` (natural-language prompts, primary refs, Case B negative isolation,
  two-person protagonist reference gate)
- ``app.world.world_ai_service`` (16-aligned landscape overrides, disable char ref & edit LoRAs,
  no-people positive prompt suffix, backend readiness check)
- ``app.world.wardrobe_service`` (backend validation & 400 credential guard, natural-language
  item_display / character_tryon / daily_outfit prompts, dual [character, costume] refs, graceful
  text-to-image fallback when character has no main ref)
- ``app.api.characters`` (backend validation & 400 credential guard, natural-language LLM &
  fallback reference portrait prompt composition)

Authenticity & stubbing boundaries:
- Uses real SQLite ``Database`` + ``run_migrations``, real ``TimelineService``, real
  ``WardrobeService``, real ``character_assets`` / ``wardrobe_assets`` / ``user_assets``,
  real ``chat_image`` / ``world_ai_service`` / ``api.characters`` helpers.
- Only external LLM completions and image-generation service calls use explicit ``[STUB]`` doubles.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import secrets
import struct
import zipfile
import zlib
from pathlib import Path
from typing import Any, Callable

import httpx
import pytest

from app.api import characters as characters_api
from app.chat.timeline_service import TimelineService
from app.config import AppError, Settings
from app.db.crypto import SecretManager
from app.db.database import Database, utc_now_iso
from app.db.migrations import run_migrations
from app.image_gen.service import ImageGenService
from app.image_gen.chat_image import (
    ComposedImagePrompt,
    _apply_user_reference_gate,
    _build_image_system_prompt,
    _build_primary_reference_plan,
    _parse_scene_prompt_response,
    _sanitize_generated_prompt,
    generate_image_for_message,
)
from app.image_gen.types import (
    DEFAULT_NEGATIVE_PROMPT,
    MOSS_MAX_NEGATIVE_CHARS,
    MOSS_MAX_REFERENCES,
    ImageGenRequest,
    ReferenceImageSpec,
    is_moss_4k_size,
    validate_moss_size,
)
from app.llm.client import LLMResult
from app.world.character_assets import save_character_asset
from app.world.user_assets import save_user_asset
from app.world.wardrobe_service import (
    WardrobeService,
    _BACKEND_UNCONFIGURED_MSG as WARDROBE_UNCONFIGURED_MSG,
    _resolve_and_check_backend as wardrobe_resolve_and_check_backend,
    _validate_backend_override as wardrobe_validate_backend_override,
)
from app.world.wardrobe_store import (
    create_wardrobe_item,
    save_wardrobe_asset,
    wear_outfit,
)
from app.world.world_ai_service import (
    GPT_IMAGE_NO_PEOPLE_SUFFIX,
    ROOM_MAP_ASSET_ROLES,
    WIDE_MAP_ASSET_ROLES,
    _ensure_image_gen_configured,
    augment_prompt_for_backend,
    build_map_generation_overrides,
)


# ---------------------------------------------------------------------------
# Deterministic PNG & Explicit [STUB] Test Doubles
# ---------------------------------------------------------------------------


def _make_png(
    width: int = 24,
    height: int = 32,
    rgb: tuple[int, int, int] = (145, 175, 215),
) -> bytes:
    """Build a valid minimal RGB PNG image."""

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


class RecordingWSHub:
    """In-memory WebSocket hub recording broadcast events."""

    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    async def broadcast(self, event_type: str, payload: dict[str, Any]) -> None:
        self.events.append((event_type, dict(payload)))


class StubLLMClient:
    """[STUB] Async LLM client capturing prompts and returning queued responses."""

    def __init__(
        self,
        responses: list[str] | None = None,
        *,
        on_complete: Callable[[], Any] | None = None,
    ) -> None:
        self._responses = list(responses or [])
        self._on_complete = on_complete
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
        pre_request_guard: Any = None,
    ) -> LLMResult:
        if callable(pre_request_guard):
            res = pre_request_guard()
            if hasattr(res, "__await__"):
                await res
        if callable(self._on_complete):
            hook_res = self._on_complete()
            if hasattr(hook_res, "__await__"):
                await hook_res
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
        content = self._responses.pop(0) if self._responses else ""
        return LLMResult(
            content=content,
            thought_content="",
            raw_reasoning="",
            trace_id=f"tr_moss_stub_{len(self.calls)}",
            provider_id="stub_provider",
            model_id=f"stub-{purpose}",
            latency_ms=3,
        )


class StubRawConfigImageGenService:
    """[STUB] Minimal ImageGenService double exposing real-shape raw config and recording generate_image."""

    def __init__(
        self,
        settings: Settings,
        raw_cfg: dict[str, Any],
        *,
        public_cfg: dict[str, Any] | None = None,
    ) -> None:
        self.settings = settings
        self.raw_cfg = raw_cfg
        self.public_cfg = public_cfg
        self._provider_factory = None
        self.png_bytes = _make_png(32, 48, (180, 150, 205))
        self.calls: list[dict[str, Any]] = []
        self._assets: dict[str, tuple[bytes, str]] = {}

    async def get_raw_config(self) -> dict[str, Any]:
        return dict(self.raw_cfg)

    async def get_public_config(self) -> dict[str, Any]:
        if self.public_cfg is not None:
            return dict(self.public_cfg)
        moss_cfg = self.raw_cfg.get("moss_image") or {}
        return {
            "enabled": bool(self.raw_cfg.get("enabled", True)),
            "active_backend": str(self.raw_cfg.get("active_backend") or "moss_image"),
            "configured_backends": {
                "sta1n": bool((self.raw_cfg.get("sta1n") or {}).get("token_enc")),
                "nai_native": bool((self.raw_cfg.get("nai_native") or {}).get("api_key_enc")),
                "gpt_image": bool((self.raw_cfg.get("gpt_image") or {}).get("api_key_enc")),
                "moss_image": bool(moss_cfg.get("api_key_enc") and str(moss_cfg.get("base_url") or "").strip()),
            },
        }

    async def generate_image(
        self,
        prompt: Any = None,
        *,
        backend_override: str | None = None,
        negative_prompt: str | None = None,
        overrides: dict[str, Any] | None = None,
        character_id: str | None = None,
        message_id: int | None = None,
        kind: str | None = None,
        reference_images: list[tuple[bytes, str]] | None = None,
        reference_specs: list[ReferenceImageSpec] | None = None,
        allow_when_disabled: bool = False,
        pinned: bool = False,
        pre_dispatch_guard: Any = None,
    ) -> dict[str, Any]:
        if callable(pre_dispatch_guard):
            res = pre_dispatch_guard()
            if hasattr(res, "__await__"):
                await res
        req_obj = prompt if isinstance(prompt, ImageGenRequest) else None
        prompt_str = req_obj.prompt if req_obj is not None else str(prompt or "")
        effective_backend = backend_override or str(self.raw_cfg.get("active_backend") or "moss_image")
        self.calls.append(
            {
                "prompt": prompt_str,
                "request": req_obj,
                "backend_override": backend_override,
                "effective_backend": effective_backend,
                "negative_prompt": negative_prompt,
                "overrides": dict(overrides) if isinstance(overrides, dict) else overrides,
                "character_id": character_id,
                "message_id": message_id,
                "kind": kind,
                "reference_images": list(reference_images or []),
                "reference_specs": list(reference_specs or []),
                "allow_when_disabled": allow_when_disabled,
                "pinned": pinned,
            }
        )
        asset_id = f"gen_{secrets.token_hex(8)}"
        self._assets[asset_id] = (self.png_bytes, "image/png")
        return {
            "ok": True,
            "asset_id": asset_id,
            "asset_url": f"/api/image-gen/assets/{asset_id}",
            "file_ext": "png",
            "mime_type": "image/png",
            "kind": kind or "unknown",
            "backend": effective_backend,
            "model": "moss-image",
            "final_prompt": prompt_str,
            "negative_prompt": negative_prompt or "",
            "seed": 12345,
            "elapsed_ms": 18,
            "char_reference_used": bool(reference_images),
            "char_reference_count": len(reference_images or []),
            "char_reference_mode": "moss_edit" if reference_images else None,
            "char_reference_degraded": False,
            "char_ref_roles": [s.role for s in (reference_specs or [])],
            "char_ref_sources": [s.source_tag for s in (reference_specs or []) if s.source_tag],
            "user_reference_included": bool(req_obj.user_reference_included) if req_obj is not None else False,
            "images": [
                {
                    "asset_id": asset_id,
                    "url": f"/api/image-gen/assets/{asset_id}",
                    "etag": 'W/"mossstubetag"',
                    "width": 32,
                    "height": 48,
                    "mime_type": "image/png",
                    "file_ext": "png",
                    "bytes": len(self.png_bytes),
                }
            ],
        }

    async def read_asset_bytes(self, asset_id: str) -> tuple[bytes, str] | None:
        return self._assets.get(asset_id)


async def _open_migrated_db(tmp_path: Path) -> tuple[Settings, Database]:
    cfg = Settings(data_dir=tmp_path / "data")
    cfg.ensure_data_dirs()
    db = Database(cfg.db_path)
    await db.connect()
    await run_migrations(db)
    return cfg, db


async def _seed_character(
    db: Database,
    *,
    char_id: str = "char_linxi",
    name: str = "林汐",
    persona_text: str = "银白长发、琥珀眼眸的猫耳少女，平日穿着哥特洛丽塔连衣裙。",
    appearance_tags: str = "long silver hair, amber eyes, cat ears, gothic lolita dress",
    ref_image_asset_id: str | None = None,
    ref_image_etag: str | None = None,
) -> dict[str, Any]:
    now = utc_now_iso()
    async with db.write_transaction() as conn:
        await conn.execute(
            """
            INSERT INTO characters (
              id, name, aliases_json, avatar_url, ref_image_asset_id, ref_image_etag,
              appearance_tags, short_bio, persona_text, default_routine_json,
              tts_provider, tts_voice_id, tts_config_json, sort_order, enabled, created_at, updated_at
            )
            VALUES (?, ?, '[]', NULL, ?, ?, ?, '温柔陪伴者', ?, '{}', 'fish_audio', NULL, '{}', 0, 1, ?, ?)
            """,
            (char_id, name, ref_image_asset_id, ref_image_etag, appearance_tags, persona_text, now, now),
        )
        await conn.execute(
            """
            INSERT INTO character_states (character_id, room_id, activity_text, activity_basis, mood_updated_at, updated_at)
            VALUES (?, 'home_living', '在客厅晒太阳', 'planned', ?, ?)
            """,
            (char_id, now, now),
        )
    row = await db.fetchone("SELECT * FROM characters WHERE id = ?", (char_id,))
    assert row is not None
    return dict(row)


# ---------------------------------------------------------------------------
# 1. chat_image.py — MOSS Image Natural Language, Refs, Negative Isolation & Gate
# ---------------------------------------------------------------------------


def test_chat_image_moss_prompt_uses_natural_language_mode() -> None:
    """moss_image uses natural-language English prompt rules (never NAI Danbooru/artist tags)."""
    selfie_sys = _build_image_system_prompt(
        mode="selfie",
        backend_type="moss_image",
        has_companions=False,
    )
    scene_sys = _build_image_system_prompt(
        mode="scene",
        backend_type="moss_image",
        has_companions=False,
        has_user_persona=True,
    )
    assert "80-160 words" in selfie_sys
    assert "Danbooru" not in selfie_sys
    assert "画风槽位" not in selfie_sys

    assert "80-160 word" in scene_sys
    assert "Danbooru" not in scene_sys
    assert "NovelAI" not in scene_sys
    assert "includes_protagonist" in scene_sys

    raw_para = (
        "Prompt: A candid afternoon selfie of a silver-haired girl smiling softly by a sunlit window, "
        "wearing a cream knit cardigan over a pastel blue dress."
    )
    cleaned = _sanitize_generated_prompt(raw_para, backend_type="moss_image", mode="selfie")
    assert cleaned.startswith("A candid afternoon selfie")
    assert "cream knit cardigan" in cleaned

    parsed = _parse_scene_prompt_response(
        '{"framing_mode": "two_person", "includes_protagonist": true, '
        '"prompt": "A warm indoor scene showing the silver-haired girl hugging the protagonist beside the sofa.", '
        '"char_captions": [{"char_caption": "1girl", "centers": [{"x": 0.35, "y": 0.5}]}]}',
        backend_type="moss_image",
        target_text="她扑进你怀里紧紧抱住你。",
        recent_messages=[],
        has_companions=False,
        primary_appearance_tags="long silver hair, amber eyes",
        primary_outfit=None,
        user_persona={"name": "情绪", "description": "黑发戴眼镜的少女", "appearance_tags": "black hair, glasses"},
        companion_chars=[],
        companion_outfits={},
    )
    assert parsed.framing_mode == "two_person"
    assert parsed.includes_protagonist is True
    assert parsed.char_captions == []  # NAI-only char_captions never sent for moss_image
    assert "hugging the protagonist" in parsed.prompt


def test_chat_image_moss_primary_ref_plan_case_a_and_case_b_negative_isolation(tmp_path: Path) -> None:
    """Case A loads try-on ref; Case B on moss_image never mixes NAI DEFAULT_NEGATIVE_PROMPT & stays <=800 chars."""
    cfg = Settings(data_dir=tmp_path / "data")
    cfg.ensure_data_dirs()

    default_ref_bytes = _make_png(24, 32, (200, 180, 220))
    char_ref = save_character_asset(cfg, default_ref_bytes, "linxi_default.png")
    tryon_bytes = _make_png(24, 32, (120, 190, 210))
    tryon_saved = save_wardrobe_asset(cfg, tryon_bytes, "linxi_tryon.png")

    primary_char = {
        "id": "char_linxi",
        "name": "林汐",
        "persona_text": "银发猫耳少女，平时常穿哥特洛丽塔连衣裙。",
        "appearance_tags": "long silver hair, amber eyes, cat ears, gothic lolita dress",
        "ref_image_asset_id": char_ref["asset_id"],
    }
    raw_cfg = {
        "active_backend": "moss_image",
        "negative_prompt": DEFAULT_NEGATIVE_PROMPT,
        "moss_image": {
            "negative_prompt": "",
            "enable_char_reference": True,
        },
    }

    # Case A: try-on image replaces default portrait, negative_prompt stays empty
    case_a_outfit = {
        "name": "奶白针织睡衣",
        "category": "sleepwear",
        "description": "柔软米白针织睡衣套装",
        "visual_tags": "cream white knit pajamas, cozy loungewear",
        "image_asset_id": tryon_saved["asset_id"],
        "image_style": "character_tryon",
    }
    plan_a = _build_primary_reference_plan(
        settings=cfg,
        primary_char=primary_char,
        primary_outfit=case_a_outfit,
        raw_cfg=raw_cfg,
        effective_mode="selfie",
        framing_mode="selfie",
        backend_type="moss_image",
    )
    assert plan_a.used_tryon is True
    assert len(plan_a.reference_images) == 1
    assert plan_a.reference_images[0][0] == tryon_bytes
    assert plan_a.reference_specs[0].role == "character_mainoutfit"
    assert plan_a.reference_specs[0].source_tag == "outfit_tryon"
    assert plan_a.negative_prompt == ""

    # Case B (empty moss negative): only excluded default outfit tags, zero NAI DEFAULT_NEGATIVE_PROMPT
    case_b_outfit = {
        "name": "薄荷绿居家卫衣套装",
        "category": "homewear",
        "description": "宽松薄荷绿连帽卫衣配灰色运动裤",
        "visual_tags": "mint green oversized hoodie, grey sweatpants",
        "image_asset_id": "",
        "image_style": "",
    }
    plan_b = _build_primary_reference_plan(
        settings=cfg,
        primary_char=primary_char,
        primary_outfit=case_b_outfit,
        raw_cfg=raw_cfg,
        effective_mode="scene",
        framing_mode="solo_scene",
        backend_type="moss_image",
    )
    assert plan_b.used_tryon is False
    assert len(plan_b.reference_images) == 1
    assert plan_b.reference_images[0][0] == default_ref_bytes
    assert plan_b.reference_specs[0].source_tag == "character_default"
    assert "gothic lolita dress" in plan_b.negative_prompt.lower()
    assert "lowres" not in plan_b.negative_prompt.lower()
    assert "bad anatomy" not in plan_b.negative_prompt.lower()
    assert "polar lowres" not in plan_b.negative_prompt.lower()
    assert len(plan_b.negative_prompt) <= MOSS_MAX_NEGATIVE_CHARS

    # Case B (custom moss negative + oversized >800 baseline): preserves custom MOSS negative & caps <=800
    oversized_moss_cfg = {
        "active_backend": "moss_image",
        "negative_prompt": DEFAULT_NEGATIVE_PROMPT,
        "moss_image": {
            "negative_prompt": ", ".join(f"custom_tag_{i}" for i in range(90)),
            "enable_char_reference": True,
        },
    }
    plan_b_custom = _build_primary_reference_plan(
        settings=cfg,
        primary_char=primary_char,
        primary_outfit=case_b_outfit,
        raw_cfg=oversized_moss_cfg,
        effective_mode="scene",
        framing_mode="solo_scene",
        backend_type="moss_image",
    )
    assert plan_b_custom.negative_prompt.startswith("custom_tag_0")
    assert "lowres" not in plan_b_custom.negative_prompt.lower()
    assert len(plan_b_custom.negative_prompt) <= MOSS_MAX_NEGATIVE_CHARS

    # Contrast: nai_native still builds Case B on top of NAI negative_prompt baseline
    plan_b_nai = _build_primary_reference_plan(
        settings=cfg,
        primary_char=primary_char,
        primary_outfit=case_b_outfit,
        raw_cfg=raw_cfg,
        effective_mode="scene",
        framing_mode="solo_scene",
        backend_type="nai_native",
    )
    assert "lowres" in plan_b_nai.negative_prompt.lower()
    assert "gothic lolita dress" in plan_b_nai.negative_prompt.lower()


@pytest.mark.asyncio
async def test_chat_image_moss_user_reference_gate_switches_and_limit(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """_apply_user_reference_gate honors moss_image enable_char_reference, enable_user_char_reference & max 4 cap."""
    cfg, db = await _open_migrated_db(tmp_path)
    try:
        user_png = _make_png(20, 28, (90, 120, 180))
        user_saved = save_user_asset(cfg.user_assets_dir, user_png, filename="user_ref.png")
        await db.set_config(
            "user_persona",
            {
                "name": "情绪",
                "description": "黑发戴圆框眼镜的少女",
                "appearance_tags": "black hair, round glasses",
                "ref_image_asset_id": user_saved.asset_id,
            },
        )
        primary_ref = (_make_png(20, 28, (220, 190, 210)), "image/png")
        composed_two = ComposedImagePrompt(
            prompt="Two girls hugging warmly by the sofa.",
            framing_mode="two_person",
            includes_protagonist=True,
        )

        # (1) Both switches ON -> appends protagonist ref
        raw_on = {
            "moss_image": {
                "enable_char_reference": True,
                "enable_user_char_reference": True,
            }
        }
        refs_on, appended_on = await _apply_user_reference_gate(
            db,
            settings=cfg,
            raw_cfg=raw_on,
            backend_type="moss_image",
            effective_mode="scene",
            composed=composed_two,
            primary_ref_images=[primary_ref],
            message_id=101,
        )
        assert appended_on is True
        assert len(refs_on) == 2
        assert refs_on[0] == primary_ref
        assert refs_on[1][0] == user_png

        # (2) enable_user_char_reference=False (default) -> gated off with clear info log
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="app.image_gen.chat_image"):
            refs_user_off, appended_user_off = await _apply_user_reference_gate(
                db,
                settings=cfg,
                raw_cfg={"moss_image": {"enable_char_reference": True, "enable_user_char_reference": False}},
                backend_type="moss_image",
                effective_mode="scene",
                composed=composed_two,
                primary_ref_images=[primary_ref],
                message_id=102,
            )
        assert appended_user_off is False
        assert refs_user_off == [primary_ref]
        assert any("moss_image.enable_user_char_reference=False" in rec.message for rec in caplog.records)

        # (3) enable_char_reference=False -> gated off even if enable_user_char_reference=True
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="app.image_gen.chat_image"):
            refs_char_off, appended_char_off = await _apply_user_reference_gate(
                db,
                settings=cfg,
                raw_cfg={"moss_image": {"enable_char_reference": False, "enable_user_char_reference": True}},
                backend_type="moss_image",
                effective_mode="scene",
                composed=composed_two,
                primary_ref_images=[primary_ref],
                message_id=103,
            )
        assert appended_char_off is False
        assert refs_char_off == [primary_ref]
        assert any("moss_image.enable_char_reference=False" in rec.message for rec in caplog.records)

        # (4) Already at MOSS_MAX_REFERENCES (4) -> refuses 5th ref with warning
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="app.image_gen.chat_image"):
            full_refs = [primary_ref] * MOSS_MAX_REFERENCES
            refs_full, appended_full = await _apply_user_reference_gate(
                db,
                settings=cfg,
                raw_cfg=raw_on,
                backend_type="moss_image",
                effective_mode="scene",
                composed=composed_two,
                primary_ref_images=full_refs,
                message_id=104,
            )
        assert appended_full is False
        assert len(refs_full) == MOSS_MAX_REFERENCES
        assert any("MOSS_MAX_REFERENCES" in rec.message for rec in caplog.records)

        # (5) includes_protagonist=False -> gated off
        refs_no_protag, appended_no_protag = await _apply_user_reference_gate(
            db,
            settings=cfg,
            raw_cfg=raw_on,
            backend_type="moss_image",
            effective_mode="scene",
            composed=ComposedImagePrompt(
                prompt="Two characters chatting.",
                framing_mode="two_person",
                includes_protagonist=False,
            ),
            primary_ref_images=[primary_ref],
            message_id=105,
        )
        assert appended_no_protag is False
        assert refs_no_protag == [primary_ref]
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_chat_image_e2e_generate_for_message_moss_dual_refs_and_case_b(tmp_path: Path) -> None:
    """[STUB: LLM + ImageGenService] Full chat_image flow on moss_image passes natural prompt,
    dual [primary, user_persona] refs when enabled, and NAI-free Case B negative prompt."""
    cfg, db = await _open_migrated_db(tmp_path)
    try:
        char_png = _make_png(24, 36, (215, 195, 230))
        char_saved = save_character_asset(cfg, char_png, "linxi.png")
        await _seed_character(
            db,
            char_id="char_linxi",
            ref_image_asset_id=char_saved["asset_id"],
            ref_image_etag=char_saved["etag"],
        )

        # Character wears a non-default hoodie outfit (Case B fallback)
        await wear_outfit(
            db,
            "char_linxi",
            name="浅蓝居家卫衣",
            description="浅蓝色宽松连帽卫衣配白运动裤",
            category="homewear",
            visual_tags="light blue oversized hoodie, white sweatpants",
            source="manual",
        )

        user_png = _make_png(24, 36, (95, 130, 175))
        user_saved = save_user_asset(cfg.user_assets_dir, user_png, filename="protag.png")
        await db.set_config(
            "user_persona",
            {
                "name": "情绪",
                "description": "黑长发戴金丝眼镜的少女",
                "appearance_tags": "long black hair, round eyewear",
                "ref_image_asset_id": user_saved.asset_id,
            },
        )

        timeline = TimelineService(db=db, settings=cfg)
        msg = await timeline.append_message(
            room_key="room:home_living",
            channel="in_person",
            room_id="home_living",
            sender_type="character",
            sender_id="char_linxi",
            visible_char_ids=["char_linxi"],
            content="她笑着扑进你怀里紧紧抱住你，脸颊贴在你的肩头。",
        )

        scene_json = (
            '{"framing_mode": "two_person", "includes_protagonist": true, '
            '"prompt": "A warm sunlit living room scene where the silver-haired cat-eared girl in a light blue '
            'oversized hoodie hugs the black-haired girl wearing round glasses.", "char_captions": []}'
        )
        llm_stub = StubLLMClient([scene_json, scene_json])
        raw_cfg = {
            "enabled": True,
            "active_backend": "moss_image",
            "negative_prompt": DEFAULT_NEGATIVE_PROMPT,
            "moss_image": {
                "base_url": "https://api.starbridge.zone",
                "api_key_enc": "enc-moss-key",
                "negative_prompt": "watermark, text",
                "enable_char_reference": True,
                "enable_user_char_reference": True,
            },
        }
        img_stub = StubRawConfigImageGenService(cfg, raw_cfg)
        ws_hub = RecordingWSHub()

        # Run 1: enable_user_char_reference=True -> both primary & user_persona refs passed
        res_on = await generate_image_for_message(
            db,
            llm_stub,
            img_stub,
            timeline,
            ws_hub,
            message_id=int(msg["id"]),
            mode="scene",
        )
        assert res_on["ok"] is True
        assert res_on["user_reference_included"] is True
        assert len(img_stub.calls) == 1
        call_on = img_stub.calls[0]
        assert len(call_on["reference_images"]) == 2
        assert call_on["reference_images"][0][0] == char_png
        assert call_on["reference_images"][1][0] == user_png
        assert [s.source_tag for s in call_on["reference_specs"]] == ["character_default", "user_persona"]
        assert [s.role for s in call_on["reference_specs"]] == ["character", "character"]
        assert call_on["request"].user_reference_included is True
        assert call_on["request"].includes_protagonist is True
        # Natural-language LLM prompt (no NAI Danbooru/artist slot prompt)
        assert "Danbooru" not in llm_stub.calls[0]["system_prompt"]
        # Case B negative merges moss_image.negative_prompt + excluded default outfit, NO NAI defaults
        assert "watermark" in call_on["negative_prompt"]
        assert "gothic lolita dress" in call_on["negative_prompt"].lower()
        assert "lowres" not in call_on["negative_prompt"].lower()
        assert "bad anatomy" not in call_on["negative_prompt"].lower()
        assert len(call_on["negative_prompt"]) <= MOSS_MAX_NEGATIVE_CHARS

        # Run 2: enable_user_char_reference=False -> only primary ref passed
        img_stub.raw_cfg["moss_image"]["enable_user_char_reference"] = False
        res_off = await generate_image_for_message(
            db,
            llm_stub,
            img_stub,
            timeline,
            ws_hub,
            message_id=int(msg["id"]),
            mode="scene",
        )
        assert res_off["ok"] is True
        assert res_off["user_reference_included"] is False
        call_off = img_stub.calls[1]
        assert len(call_off["reference_images"]) == 1
        assert call_off["reference_images"][0][0] == char_png
        assert [s.source_tag for s in call_off["reference_specs"]] == ["character_default"]
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 2. world_ai_service.py — MOSS Map Overrides, No-People Prompt & Readiness
# ---------------------------------------------------------------------------


def test_world_ai_build_map_generation_overrides_moss_image_and_generic() -> None:
    """build_map_generation_overrides enforces 16-aligned <=2K landscape sizes, disables char ref & edit LoRAs."""
    for role in sorted(WIDE_MAP_ASSET_ROLES):
        ov = build_map_generation_overrides(
            role,
            world_visual_style="storybook watercolor",
            world_negative_prompt="cars, " + ", ".join(f"extra_neg_{i}" for i in range(90)),
            backend="moss_image",
        )
        assert ov["backend"] == "moss_image"
        assert ov["width"] == 1344 and ov["height"] == 768
        assert ov["resolution"] == "1344x768"
        assert ov["size"] == "1344x768"
        assert ov["moss_image"] == {"size": "1344x768", "enable_char_reference": False}
        assert ov["moss_disable_edit_loras"] is True
        assert ov["enable_artist_slots"] is False
        assert ov["width"] % 16 == 0 and ov["height"] % 16 == 0
        norm_size, nw, nh = validate_moss_size(ov["moss_image"]["size"])
        assert (norm_size, nw, nh) == ("1344x768", 1344, 768)
        assert is_moss_4k_size(norm_size) is False
        assert len(ov["negative_prompt"]) <= MOSS_MAX_NEGATIVE_CHARS

    for role in sorted(ROOM_MAP_ASSET_ROLES):
        ov = build_map_generation_overrides(role, backend="moss_image")
        assert ov["backend"] == "moss_image"
        assert ov["width"] == 1216 and ov["height"] == 832
        assert ov["resolution"] == "1216x832"
        assert ov["size"] == "1216x832"
        assert ov["moss_image"] == {"size": "1216x832", "enable_char_reference": False}
        assert ov["moss_disable_edit_loras"] is True
        assert ov["width"] % 16 == 0 and ov["height"] % 16 == 0
        norm_size, nw, nh = validate_moss_size(ov["moss_image"]["size"])
        assert (norm_size, nw, nh) == ("1216x832", 1216, 832)
        assert is_moss_4k_size(norm_size) is False

    # Generic overrides (no explicit backend) also populate moss_image & moss_disable_edit_loras
    generic_wide = build_map_generation_overrides("town_bg")
    assert generic_wide["moss_image"] == {"size": "1344x768", "enable_char_reference": False}
    assert generic_wide["moss_disable_edit_loras"] is True
    assert generic_wide["gpt_image"] == {"size": "1536x1024"}
    assert generic_wide["sta1n"] == {"size_tier": "横图"}

    generic_room = build_map_generation_overrides("room_bg")
    assert generic_room["moss_image"] == {"size": "1216x832", "enable_char_reference": False}
    assert generic_room["moss_disable_edit_loras"] is True


def test_world_ai_augment_prompt_for_backend_moss_image() -> None:
    """augment_prompt_for_backend appends no-people suffix idempotently for moss_image."""
    base = "Sunlit coastal town square with stone fountain and warm cafes"
    augmented = augment_prompt_for_backend(base, "moss_image", "town_bg")
    assert augmented.startswith(base)
    assert GPT_IMAGE_NO_PEOPLE_SUFFIX in augmented
    # Idempotent on repeated application
    assert augment_prompt_for_backend(augmented, "moss_image", "town_bg") == augmented
    # Trailing punctuation handled without double periods
    with_dot = augment_prompt_for_backend(f"{base}.", "moss_image", "town_bg")
    assert ".." not in with_dot
    assert GPT_IMAGE_NO_PEOPLE_SUFFIX in with_dot
    # Tag backends stay unchanged
    assert augment_prompt_for_backend(base, "nai_native", "town_bg") == base
    assert augment_prompt_for_backend(base, "sta1n", "town_bg") == base


@pytest.mark.asyncio
async def test_world_ai_ensure_image_gen_configured_moss_image(tmp_path: Path) -> None:
    """_ensure_image_gen_configured recognizes moss_image configured_backends readiness."""
    cfg = Settings(data_dir=tmp_path / "data")
    svc_ready = StubRawConfigImageGenService(
        cfg,
        {
            "enabled": True,
            "active_backend": "moss_image",
            "moss_image": {"base_url": "https://api.starbridge.zone", "api_key_enc": "enc-k"},
        },
    )
    backend, _pub = await _ensure_image_gen_configured(svc_ready, backend_override="moss_image")
    assert backend == "moss_image"

    svc_missing = StubRawConfigImageGenService(
        cfg,
        {
            "enabled": True,
            "active_backend": "nai_native",
            "nai_native": {"api_key_enc": "enc-nai"},
            "moss_image": {"base_url": "https://api.starbridge.zone", "api_key_enc": ""},
        },
    )
    with pytest.raises(ValueError, match="IMAGE_GEN_NOT_CONFIGURED"):
        await _ensure_image_gen_configured(svc_missing, backend_override="moss_image")


# ---------------------------------------------------------------------------
# 3. wardrobe_service.py — MOSS Validation, Credential Guard & Try-On Flows
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_wardrobe_validate_and_check_moss_backend(tmp_path: Path) -> None:
    """wardrobe_service validates moss_image override and rejects missing api_key / base_url with 400."""
    assert wardrobe_validate_backend_override("moss_image") == "moss_image"
    assert "moss_image" in WARDROBE_UNCONFIGURED_MSG

    with pytest.raises(AppError) as bad_exc:
        wardrobe_validate_backend_override("unknown_engine")
    assert bad_exc.value.status_code == 400
    assert bad_exc.value.code == "ERR_IMAGE_GEN_UNSUPPORTED_BACKEND"
    assert "moss_image" in bad_exc.value.message

    cfg = Settings(data_dir=tmp_path / "data")
    svc_no_key = StubRawConfigImageGenService(
        cfg,
        {
            "enabled": True,
            "active_backend": "moss_image",
            "moss_image": {"base_url": "https://api.starbridge.zone", "api_key_enc": ""},
        },
    )
    with pytest.raises(AppError) as no_key_exc:
        await wardrobe_resolve_and_check_backend(svc_no_key, "moss_image")
    assert no_key_exc.value.status_code == 400
    assert no_key_exc.value.code == "ERR_IMAGE_GEN_NOT_CONFIGURED"

    svc_no_url = StubRawConfigImageGenService(
        cfg,
        {
            "enabled": True,
            "active_backend": "moss_image",
            "moss_image": {"base_url": "", "api_key_enc": "enc-moss-key"},
        },
    )
    with pytest.raises(AppError) as no_url_exc:
        await wardrobe_resolve_and_check_backend(svc_no_url, "moss_image")
    assert no_url_exc.value.status_code == 400
    assert no_url_exc.value.code == "ERR_IMAGE_GEN_NOT_CONFIGURED"

    svc_ok = StubRawConfigImageGenService(
        cfg,
        {
            "enabled": True,
            "active_backend": "moss_image",
            "moss_image": {"base_url": "https://api.starbridge.zone", "api_key_enc": "enc-moss-key"},
        },
    )
    eff, _raw = await wardrobe_resolve_and_check_backend(svc_ok, "moss_image")
    assert eff == "moss_image"


@pytest.mark.asyncio
async def test_wardrobe_moss_item_display_tryon_dual_refs_and_graceful_t2i_fallback(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """[STUB: ImageGenService] WardrobeService handles moss_image item_display, dual-ref character_tryon,
    graceful text-to-image fallback without char ref, and daily_outfit preview."""
    cfg, db = await _open_migrated_db(tmp_path)
    try:
        char_png = _make_png(24, 36, (210, 185, 225))
        char_saved = save_character_asset(cfg, char_png, "linxi_ref.png")
        await _seed_character(
            db,
            char_id="char_linxi",
            ref_image_asset_id=char_saved["asset_id"],
            ref_image_etag=char_saved["etag"],
        )
        await _seed_character(
            db,
            char_id="char_noref",
            name="云舒",
            persona_text="短发温润少年云舒",
            appearance_tags="short black hair, warm brown eyes",
            ref_image_asset_id=None,
        )

        img_stub = StubRawConfigImageGenService(
            cfg,
            {
                "enabled": True,
                "active_backend": "moss_image",
                "negative_prompt": DEFAULT_NEGATIVE_PROMPT,
                "moss_image": {
                    "base_url": "https://api.starbridge.zone",
                    "api_key_enc": "enc-moss-key",
                    "negative_prompt": "extra logo",
                },
            },
        )
        wardrobe_svc = WardrobeService(
            db=db,
            settings=cfg,
            llm_client=None,
            ws_hub=RecordingWSHub(),
            image_gen_service=img_stub,
        )

        # (1) item_display on moss_image: natural language + no NAI defaults in negative_prompt
        item = await create_wardrobe_item(
            db,
            "char_linxi",
            name="奶油针织开衫裙",
            category="outdoor",
            description="米白色针织开衫搭配浅蓝色百褶裙",
            visual_tags="cream white knit cardigan, light blue pleated skirt",
        )
        res_disp = await wardrobe_svc.generate_item_reference_image(
            item["id"],
            backend_override="moss_image",
            style="item_display",
        )
        assert res_disp["backend_used"] == "moss_image"
        call_disp = img_stub.calls[-1]
        assert "Product photography of neatly laid-out clothing only" in call_disp["prompt"]
        assert "no people, no humans" in call_disp["prompt"].lower()
        assert "extra logo" in call_disp["negative_prompt"]
        assert "lowres" not in call_disp["negative_prompt"].lower()
        assert len(call_disp["negative_prompt"]) <= MOSS_MAX_NEGATIVE_CHARS

        # (2) generate_tryon on moss_image WITH char ref + uploaded garment -> dual [character, costume]
        garment_png = _make_png(24, 24, (130, 175, 225))
        garment_saved = save_wardrobe_asset(cfg, garment_png, "garment_ref.png")
        res_tryon = await wardrobe_svc.generate_tryon(
            "char_linxi",
            source_image_asset_id=garment_saved["asset_id"],
            name="浅蓝泡泡袖茶歇裙",
            description="浅蓝色碎花泡泡袖连衣裙",
            visual_tags="light blue floral tea dress, puff sleeves",
            auto_recognize=False,
            backend_override="moss_image",
        )
        assert res_tryon["backend_used"] == "moss_image"
        assert res_tryon["ref_meta"]["used_costume_reference"] is True
        assert res_tryon["ref_meta"]["requested_roles"] == ["character", "costume"]
        call_tryon = img_stub.calls[-1]
        assert len(call_tryon["reference_images"]) == 2
        assert call_tryon["reference_images"][0][0] == char_png
        assert call_tryon["reference_images"][1][0] == garment_png
        assert [s.role for s in call_tryon["reference_specs"]] == ["character", "costume"]
        assert "character from image 1" in call_tryon["prompt"]
        assert "outfit from image 2" in call_tryon["prompt"]
        assert "light blue floral tea dress" in call_tryon["prompt"]
        assert "lowres" not in call_tryon["negative_prompt"].lower()
        assert len(call_tryon["negative_prompt"]) <= MOSS_MAX_NEGATIVE_CHARS

        # (3) generate_tryon on moss_image WITHOUT char ref -> graceful text-to-image fallback (not 400!)
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="app.world.wardrobe_service"):
            res_t2i = await wardrobe_svc.generate_tryon(
                "char_noref",
                name="深蓝学院风外套",
                description="深蓝色学院风针织开衫配白衬衫",
                visual_tags="navy preppy knit cardigan, white collared shirt",
                auto_recognize=False,
                backend_override="moss_image",
            )
        assert res_t2i["backend_used"] == "moss_image"
        assert res_t2i["ref_meta"]["used_costume_reference"] is False
        call_t2i = img_stub.calls[-1]
        assert call_t2i["reference_images"] == []
        assert call_t2i["reference_specs"] == []
        assert "Full-body standing studio portrait of a young man" in call_t2i["prompt"]
        assert "navy preppy knit cardigan" in call_t2i["prompt"]
        assert any("gracefully degrading MOSS character_tryon" in rec.message for rec in caplog.records)

        # (4) generate_outfit_preview on moss_image -> natural-language lookbook + char ref passed
        await wear_outfit(
            db,
            "char_linxi",
            name="薄荷绿百褶连衣裙",
            description="薄荷绿轻盈百褶连衣裙",
            category="outdoor",
            visual_tags="mint green pleated dress",
            source="manual",
        )
        res_prev = await wardrobe_svc.generate_outfit_preview(
            "char_linxi",
            backend_override="moss_image",
        )
        assert res_prev["backend_used"] == "moss_image"
        call_prev = img_stub.calls[-1]
        assert len(call_prev["reference_images"]) == 1
        assert call_prev["reference_images"][0][0] == char_png
        assert [s.source_tag for s in call_prev["reference_specs"]] == ["character_default"]
        assert "daily outfit lookbook portrait of the character from the reference image" in call_prev["prompt"]
        assert "mint green pleated dress" in call_prev["prompt"]
        assert "1girl" not in call_prev["prompt"]
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 4. api/characters.py — MOSS Validation, Credential Guard & Portrait Prompt
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_characters_validate_and_check_moss_backend(tmp_path: Path) -> None:
    """api.characters validates moss_image override and rejects missing api_key / base_url with 400."""
    assert characters_api._validate_backend_override("moss_image") == "moss_image"
    assert "moss_image" in characters_api._BACKEND_UNCONFIGURED_MSG

    with pytest.raises(AppError) as bad_exc:
        characters_api._validate_backend_override("invalid_channel")
    assert bad_exc.value.status_code == 400
    assert bad_exc.value.code == "ERR_IMAGE_GEN_UNSUPPORTED_BACKEND"
    assert "moss_image" in bad_exc.value.message

    cfg = Settings(data_dir=tmp_path / "data")
    svc_no_key = StubRawConfigImageGenService(
        cfg,
        {
            "enabled": True,
            "active_backend": "moss_image",
            "moss_image": {"base_url": "https://api.starbridge.zone", "api_key_enc": ""},
        },
    )
    with pytest.raises(AppError) as no_key_exc:
        await characters_api._resolve_and_check_backend(svc_no_key, "moss_image")
    assert no_key_exc.value.status_code == 400
    assert no_key_exc.value.code == "ERR_IMAGE_GEN_NOT_CONFIGURED"

    svc_no_url = StubRawConfigImageGenService(
        cfg,
        {
            "enabled": True,
            "active_backend": "moss_image",
            "moss_image": {"base_url": "   ", "api_key_enc": "enc-moss-key"},
        },
    )
    with pytest.raises(AppError) as no_url_exc:
        await characters_api._resolve_and_check_backend(svc_no_url, "moss_image")
    assert no_url_exc.value.status_code == 400
    assert no_url_exc.value.code == "ERR_IMAGE_GEN_NOT_CONFIGURED"

    svc_ok = StubRawConfigImageGenService(
        cfg,
        {
            "enabled": True,
            "active_backend": "moss_image",
            "moss_image": {"base_url": "https://api.starbridge.zone", "api_key_enc": "enc-moss-key"},
        },
    )
    assert await characters_api._resolve_and_check_backend(svc_ok, "moss_image") == "moss_image"


@pytest.mark.asyncio
async def test_characters_compose_ref_prompt_moss_natural_language_llm_and_fallback() -> None:
    """[STUB: LLM] _compose_character_ref_prompt uses natural-language portrait prompts on moss_image."""
    char_row = {
        "id": "char_linxi",
        "name": "林汐",
        "appearance_tags": "long silver hair, amber eyes, white cat ears",
        "short_bio": "温柔的银发猫耳少女",
        "persona_text": "银发琥珀瞳，喜欢安静晒太阳的猫耳少女。",
    }

    llm_stub = StubLLMClient(
        [
            "A full-body standing studio portrait of a slender silver-haired girl with amber eyes and white cat ears, "
            "dressed in a cozy ivory cardigan and pleated skirt against a clean neutral background with soft even lighting."
        ]
    )
    llm_prompt = await characters_api._compose_character_ref_prompt(
        char_row,
        llm_client=llm_stub,
        backend_type="moss_image",
        extra_prompt="gentle warm smile",
    )
    assert len(llm_stub.calls) == 1
    assert "60-130 words" in llm_stub.calls[0]["system_prompt"]
    assert "Danbooru" not in llm_stub.calls[0]["system_prompt"]
    assert llm_stub.calls[0]["manifest"]["backend_type"] == "moss_image"
    assert "silver-haired girl" in llm_prompt
    assert "gentle warm smile" in llm_prompt
    assert "artist:" not in llm_prompt.lower()

    # Deterministic fallback without LLM also stays natural language (no Danbooru 1girl/solo tag soup)
    fallback_prompt = await characters_api._compose_character_ref_prompt(
        char_row,
        llm_client=None,
        backend_type="moss_image",
        extra_prompt="soft afternoon glow",
    )
    assert "Full-body standing character reference portrait" in fallback_prompt
    assert "long silver hair, amber eyes, white cat ears" in fallback_prompt
    assert "soft afternoon glow" in fallback_prompt
    assert "1girl" not in fallback_prompt
    assert "artist:" not in fallback_prompt.lower()


# ---------------------------------------------------------------------------
# 5. Real ImageGenService + MossImageProvider Wire E2E ([STUB: Upstream HTTP & LLM])
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_real_image_gen_service_moss_wire_e2e_chat_wardrobe_and_map(tmp_path: Path) -> None:
    """[STUB: MOSS HTTP + LLM] Real ImageGenService + MossImageProvider wire verification across
    chat_image dual refs, wardrobe try-on dual refs, and world map no-people/no-edit-LoRA T2I."""
    cfg, db = await _open_migrated_db(tmp_path)
    try:
        out_png_b64 = base64.b64encode(_make_png(32, 48, (170, 200, 225))).decode("ascii")
        recorded: list[dict[str, Any]] = []

        def _moss_handler(request: httpx.Request) -> httpx.Response:
            content_type = request.headers.get("content-type", "")
            body_text = request.content.decode("utf-8", errors="replace")
            recorded.append(
                {
                    "method": request.method,
                    "path": request.url.path,
                    "content_type": content_type,
                    "body_text": body_text,
                    "json": json.loads(body_text) if "application/json" in content_type else None,
                }
            )
            return httpx.Response(200, json={"data": [{"b64_json": out_png_b64}]})

        img_svc = ImageGenService(
            db=db,
            settings=cfg,
            secrets=SecretManager(cfg.secret_path),
            transport=httpx.MockTransport(_moss_handler),
        )
        await img_svc.update_config(
            {
                "enabled": True,
                "active_backend": "moss_image",
                "moss_image": {
                    "base_url": "https://moss-wire.example.com",
                    "api_key": "fixture-moss-wire-token-001",
                    "size": "768x1024",
                    "quality": "medium",
                    "negative_prompt": "",
                    "enable_char_reference": True,
                    "enable_user_char_reference": True,
                    "loras": [
                        {"slot": 1, "strength": 0.6, "name": "Style Standard", "kind": "standard", "scope": "public"},
                        {"slot": 86, "strength": 0.8, "name": "Edit Identity", "kind": "edit", "scope": "hidden"},
                    ],
                },
            }
        )

        # (A) Real world map generation overrides -> /v1/images/generations, 1344x768, edit LoRA filtered out
        ov = build_map_generation_overrides("town_bg", backend="moss_image")
        map_prompt = augment_prompt_for_backend("Coastal hillside town at dusk", "moss_image", "town_bg")
        map_res = await img_svc.generate_image(
            map_prompt,
            backend_override="moss_image",
            negative_prompt=ov["negative_prompt"],
            overrides=ov,
            kind="map_overview",
        )
        assert map_res["backend"] == "moss_image"
        req_map = recorded[-1]
        assert req_map["path"] == "/v1/images/generations"
        assert req_map["json"]["size"] == "1344x768"
        assert GPT_IMAGE_NO_PEOPLE_SUFFIX in req_map["json"]["prompt"]
        # Only standard slot #1 sent; edit slot #86 filtered out
        assert req_map["json"]["loras"] == [{"slot": 1, "strength": 0.6}]

        # (B) Real wardrobe_service.generate_tryon -> /v1/images/edits with image[] (char + costume)
        char_png = _make_png(48, 64, (215, 195, 230))
        char_saved = save_character_asset(cfg, char_png, "linxi.png")
        await _seed_character(
            db,
            char_id="char_linxi",
            ref_image_asset_id=char_saved["asset_id"],
            ref_image_etag=char_saved["etag"],
        )
        garment_saved = save_wardrobe_asset(cfg, _make_png(48, 48, (130, 170, 220)), "dress.png")
        wardrobe_svc = WardrobeService(
            db=db,
            settings=cfg,
            llm_client=None,
            ws_hub=RecordingWSHub(),
            image_gen_service=img_svc,
        )
        tryon_res = await wardrobe_svc.generate_tryon(
            "char_linxi",
            source_image_asset_id=garment_saved["asset_id"],
            name="浅蓝碎花连衣裙",
            description="浅蓝色碎花连衣裙",
            visual_tags="light blue floral dress",
            auto_recognize=False,
            backend_override="moss_image",
        )
        assert tryon_res["backend_used"] == "moss_image"
        req_tryon = recorded[-1]
        assert req_tryon["path"] == "/v1/images/edits"
        assert "multipart/form-data" in req_tryon["content_type"]
        assert req_tryon["body_text"].count('name="image[]"') == 2
        assert "lowres" not in req_tryon["body_text"].lower()

        # (C) Real chat_image.generate_image_for_message -> /v1/images/edits with image[] (char + user)
        user_saved = save_user_asset(cfg.user_assets_dir, _make_png(48, 64, (80, 110, 160)), filename="u.png")
        await db.set_config(
            "user_persona",
            {
                "name": "情绪",
                "description": "黑发戴眼镜少女",
                "appearance_tags": "black hair, glasses",
                "ref_image_asset_id": user_saved.asset_id,
            },
        )
        await wear_outfit(
            db,
            "char_linxi",
            name="薄荷绿卫衣",
            description="宽松薄荷绿卫衣",
            category="homewear",
            visual_tags="mint green oversized hoodie",
            source="manual",
        )
        timeline = TimelineService(db=db, settings=cfg)
        msg = await timeline.append_message(
            room_key="room:home_living",
            channel="in_person",
            room_id="home_living",
            sender_type="character",
            sender_id="char_linxi",
            visible_char_ids=["char_linxi"],
            content="她扑进你怀里开心地抱住你。",
        )
        llm_stub = StubLLMClient(
            [
                '{"framing_mode": "two_person", "includes_protagonist": true, '
                '"prompt": "A warm sunlit living room scene of the silver-haired cat-eared girl in a mint green '
                'hoodie hugging the black-haired girl with glasses.", "char_captions": []}'
            ]
        )
        chat_res = await generate_image_for_message(
            db,
            llm_stub,
            img_svc,
            timeline,
            RecordingWSHub(),
            message_id=int(msg["id"]),
            mode="scene",
        )
        assert chat_res["ok"] is True
        assert chat_res["user_reference_included"] is True
        req_chat = recorded[-1]
        assert req_chat["path"] == "/v1/images/edits"
        assert req_chat["body_text"].count('name="image[]"') == 2
        assert "gothic lolita dress" in req_chat["body_text"].lower()
        assert "polar lowres" not in req_chat["body_text"].lower()
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 6. Codex Review Regressions: P1-03 Mid-Flight Switch/Revoke & P2-02 Tryon Prompt Parity
# ---------------------------------------------------------------------------


def _make_zip(entries: list[tuple[str, bytes]]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries:
            zf.writestr(name, data)
    return buf.getvalue()


@pytest.mark.asyncio
async def test_chat_image_pins_backend_and_revokes_user_ref_on_midflight_config_change(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """[STUB: NAI/MOSS HTTP + LLM] P1-03: mid-flight active_backend switch stays pinned to initial
    backend (never leaks protagonist ref to unauthorized MOSS), and mid-flight enable_user_char_reference
    revocation on the same channel strips protagonist ref before dispatch."""
    cfg, db = await _open_migrated_db(tmp_path)
    try:
        char_png = _make_png(48, 64, (215, 195, 230))
        char_saved = save_character_asset(cfg, char_png, "linxi.png")
        await _seed_character(
            db,
            char_id="char_linxi",
            ref_image_asset_id=char_saved["asset_id"],
            ref_image_etag=char_saved["etag"],
        )
        user_png = _make_png(48, 64, (85, 115, 175))
        user_saved = save_user_asset(cfg.user_assets_dir, user_png, filename="protag.png")
        await db.set_config(
            "user_persona",
            {
                "name": "情绪",
                "description": "黑发戴眼镜少女",
                "appearance_tags": "black hair, glasses",
                "ref_image_asset_id": user_saved.asset_id,
            },
        )
        timeline = TimelineService(db=db, settings=cfg)
        msg = await timeline.append_message(
            room_key="room:home_living",
            channel="in_person",
            room_id="home_living",
            sender_type="character",
            sender_id="char_linxi",
            visible_char_ids=["char_linxi"],
            content="她笑着扑进你怀里紧紧抱住你。",
        )

        nai_zip = _make_zip([("image_0.png", _make_png(48, 64, (120, 150, 210)))])
        moss_b64 = base64.b64encode(_make_png(48, 64, (165, 195, 225))).decode("ascii")
        recorded_hosts: list[dict[str, Any]] = []

        def _dual_handler(request: httpx.Request) -> httpx.Response:
            host = request.url.host or ""
            body_text = request.content.decode("utf-8", errors="replace")
            recorded_hosts.append(
                {
                    "host": host,
                    "path": request.url.path,
                    "body_text": body_text,
                }
            )
            if host == "nai-race.example.com":
                return httpx.Response(200, content=nai_zip, headers={"Content-Type": "application/zip"})
            if host == "moss-race.example.com":
                return httpx.Response(200, json={"data": [{"b64_json": moss_b64}]})
            return httpx.Response(404, json={"error": f"unexpected host {host}"})

        img_svc = ImageGenService(
            db=db,
            settings=cfg,
            secrets=SecretManager(cfg.secret_path),
            transport=httpx.MockTransport(_dual_handler),
        )
        await img_svc.update_config(
            {
                "enabled": True,
                "active_backend": "nai_native",
                "nai_native": {
                    "base_url": "https://nai-race.example.com",
                    "api_key": "fixture-nai-token-001",
                    "model": "nai-diffusion-4-5-full",
                    "enable_char_reference": True,
                    "enable_user_char_reference": True,
                },
                "moss_image": {
                    "base_url": "https://moss-race.example.com",
                    "api_key": "fixture-moss-token-001",
                    "enable_char_reference": True,
                    "enable_user_char_reference": False,
                },
            }
        )

        # (A) Mid-flight active_backend switch: nai_native -> moss_image (with moss user ref OFF)
        async def _switch_to_moss_midflight() -> None:
            await img_svc.update_config({"active_backend": "moss_image"})

        llm_switch = StubLLMClient(
            [
                '{"framing_mode": "two_person", "includes_protagonist": true, '
                '"prompt": "2girls, hugging, smiling, cozy living room", "char_captions": []}'
            ],
            on_complete=_switch_to_moss_midflight,
        )
        res_pinned = await generate_image_for_message(
            db,
            llm_switch,
            img_svc,
            timeline,
            RecordingWSHub(),
            message_id=int(msg["id"]),
            mode="scene",
        )
        assert res_pinned["ok"] is True
        # Pinned to nai_native: moss-race.example.com must receive ZERO requests!
        assert [r["host"] for r in recorded_hosts] == ["nai-race.example.com"]
        assert (await img_svc.get_raw_config())["active_backend"] == "moss_image"

        # (B) Same-channel revocation on moss_image: enable_user_char_reference True -> False mid-flight
        recorded_hosts.clear()
        await img_svc.update_config(
            {
                "active_backend": "moss_image",
                "moss_image": {
                    "enable_char_reference": True,
                    "enable_user_char_reference": True,
                },
            }
        )

        async def _revoke_moss_user_ref_midflight() -> None:
            await img_svc.update_config({"moss_image": {"enable_user_char_reference": False}})

        llm_revoke = StubLLMClient(
            [
                '{"framing_mode": "two_person", "includes_protagonist": true, '
                '"prompt": "A warm sunlit living room scene showing the two girls hugging happily.", '
                '"char_captions": []}'
            ],
            on_complete=_revoke_moss_user_ref_midflight,
        )
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="app.image_gen.chat_image"):
            res_revoked = await generate_image_for_message(
                db,
                llm_revoke,
                img_svc,
                timeline,
                RecordingWSHub(),
                message_id=int(msg["id"]),
                mode="scene",
            )
        assert res_revoked["ok"] is True
        assert res_revoked["user_reference_included"] is False
        assert len(recorded_hosts) == 1
        assert recorded_hosts[0]["host"] == "moss-race.example.com"
        assert recorded_hosts[0]["path"] == "/v1/images/edits"
        # Single primary reference only ("image"), NEVER "image[]" with protagonist photo!
        assert 'name="image"' in recorded_hosts[0]["body_text"]
        assert 'name="image[]"' not in recorded_hosts[0]["body_text"]
        assert any(
            "Revoked protagonist pixel reference image before dispatch" in rec.message
            for rec in caplog.records
        )
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_wardrobe_moss_tryon_enable_char_reference_false_uses_text_only_prompt(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """[STUB: ImageGenService] P2-02: when moss_image.enable_char_reference=False, generate_tryon
    sends 0 reference images and uses pure text-only tryon prompt (no image 1/2 wording)."""
    cfg, db = await _open_migrated_db(tmp_path)
    try:
        char_png = _make_png(48, 64, (215, 195, 230))
        char_saved = save_character_asset(cfg, char_png, "linxi.png")
        await _seed_character(
            db,
            char_id="char_linxi",
            ref_image_asset_id=char_saved["asset_id"],
            ref_image_etag=char_saved["etag"],
        )
        garment_saved = save_wardrobe_asset(cfg, _make_png(48, 48, (120, 170, 215)), "dress.png")
        img_stub = StubRawConfigImageGenService(
            cfg,
            {
                "enabled": True,
                "active_backend": "moss_image",
                "moss_image": {
                    "base_url": "https://api.starbridge.zone",
                    "api_key_enc": "enc-moss-key",
                    "enable_char_reference": False,
                    "loras": [],
                },
            },
        )
        wardrobe_svc = WardrobeService(
            db=db,
            settings=cfg,
            llm_client=None,
            ws_hub=RecordingWSHub(),
            image_gen_service=img_stub,
        )

        caplog.clear()
        with caplog.at_level(logging.INFO, logger="app.world.wardrobe_service"):
            res = await wardrobe_svc.generate_tryon(
                "char_linxi",
                source_image_asset_id=garment_saved["asset_id"],
                name="淡黄碎花连衣裙",
                description="淡黄色碎花收腰连衣裙",
                visual_tags="pastel yellow floral dress, fitted waist",
                auto_recognize=False,
                backend_override="moss_image",
            )

        assert res["backend_used"] == "moss_image"
        assert res["ref_meta"]["used_costume_reference"] is False
        assert res["ref_meta"]["requested_roles"] == []
        call = img_stub.calls[-1]
        assert call["reference_images"] == []
        assert call["reference_specs"] == []
        prompt_low = call["prompt"].lower()
        assert "image 1" not in prompt_low
        assert "image 2" not in prompt_low
        assert "reference image" not in prompt_low
        assert "pastel yellow floral dress" in prompt_low
        assert "long silver hair" in prompt_low
        assert any("MOSS enable_char_reference=False" in rec.message for rec in caplog.records)
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_wardrobe_moss_tryon_single_ref_edit_lora_omits_image2_and_costume_ref(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """[STUB: ImageGenService] P2-02: when a single-reference edit LoRA (edit_format='ai-toolkit'
    or max_references==1) is active on moss_image, generate_tryon uploads ONLY the primary character
    reference and describes the outfit in text without 'image 2' instructions."""
    cfg, db = await _open_migrated_db(tmp_path)
    try:
        char_png = _make_png(48, 64, (215, 195, 230))
        char_saved = save_character_asset(cfg, char_png, "linxi.png")
        await _seed_character(
            db,
            char_id="char_linxi",
            ref_image_asset_id=char_saved["asset_id"],
            ref_image_etag=char_saved["etag"],
        )
        garment_saved = save_wardrobe_asset(cfg, _make_png(48, 48, (130, 175, 225)), "coat.png")

        for lora_case in (
            {"slot": 85, "strength": 0.8, "name": "二次元人物一致性", "kind": "edit", "edit_format": "ai-toolkit", "max_references": None},
            {"slot": 87, "strength": 0.7, "name": "单图编辑LoRA", "kind": "edit", "edit_format": "", "max_references": 1},
        ):
            img_stub = StubRawConfigImageGenService(
                cfg,
                {
                    "enabled": True,
                    "active_backend": "moss_image",
                    "moss_image": {
                        "base_url": "https://api.starbridge.zone",
                        "api_key_enc": "enc-moss-key",
                        "enable_char_reference": True,
                        "loras": [lora_case],
                    },
                },
            )
            wardrobe_svc = WardrobeService(
                db=db,
                settings=cfg,
                llm_client=None,
                ws_hub=RecordingWSHub(),
                image_gen_service=img_stub,
            )

            caplog.clear()
            with caplog.at_level(logging.INFO, logger="app.world.wardrobe_service"):
                res = await wardrobe_svc.generate_tryon(
                    "char_linxi",
                    source_image_asset_id=garment_saved["asset_id"],
                    name="驼色羊绒大衣",
                    description="驼色双排扣羊绒大衣配米白针织裙",
                    visual_tags="camel cashmere wool coat, cream knit dress",
                    auto_recognize=False,
                    backend_override="moss_image",
                )

            assert res["backend_used"] == "moss_image"
            assert res["ref_meta"]["used_costume_reference"] is False
            assert res["ref_meta"]["requested_roles"] == ["character"]
            call = img_stub.calls[-1]
            assert len(call["reference_images"]) == 1
            assert call["reference_images"][0][0] == char_png
            assert [s.role for s in call["reference_specs"]] == ["character"]
            prompt_low = call["prompt"].lower()
            assert "image 2" not in prompt_low
            assert "image 1" not in prompt_low
            assert "character from the reference image" in prompt_low
            assert "camel cashmere wool coat" in prompt_low
            assert any("MOSS single-reference edit LoRA" in rec.message for rec in caplog.records)
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_wardrobe_moss_tryon_4k_ignores_single_ref_edit_lora_and_keeps_dual_refs(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """[STUB: ImageGenService] P2-02: at 4K output (3840x2160), MossImageProvider filters out
    all edit LoRAs, so generate_tryon keeps both [character, costume] refs and dual-image wording."""
    cfg, db = await _open_migrated_db(tmp_path)
    try:
        char_png = _make_png(48, 64, (215, 195, 230))
        char_saved = save_character_asset(cfg, char_png, "linxi.png")
        await _seed_character(
            db,
            char_id="char_linxi",
            ref_image_asset_id=char_saved["asset_id"],
            ref_image_etag=char_saved["etag"],
        )
        garment_png = _make_png(48, 48, (130, 175, 225))
        garment_saved = save_wardrobe_asset(cfg, garment_png, "dress4k.png")

        img_stub = StubRawConfigImageGenService(
            cfg,
            {
                "enabled": True,
                "active_backend": "moss_image",
                "moss_image": {
                    "base_url": "https://api.starbridge.zone",
                    "api_key_enc": "enc-moss-key",
                    "size": "3840x2160",
                    "enable_char_reference": True,
                    "loras": [
                        {
                            "slot": 85,
                            "strength": 0.8,
                            "name": "二次元人物一致性",
                            "kind": "edit",
                            "edit_format": "ai-toolkit",
                            "max_references": 1,
                        }
                    ],
                },
            },
        )
        wardrobe_svc = WardrobeService(
            db=db,
            settings=cfg,
            llm_client=None,
            ws_hub=RecordingWSHub(),
            image_gen_service=img_stub,
        )

        caplog.clear()
        with caplog.at_level(logging.INFO, logger="app.world.wardrobe_service"):
            res = await wardrobe_svc.generate_tryon(
                "char_linxi",
                source_image_asset_id=garment_saved["asset_id"],
                name="丝绒星空晚礼服",
                description="深蓝丝绒星空长裙",
                visual_tags="midnight blue velvet evening dress, starry trim",
                auto_recognize=False,
                backend_override="moss_image",
            )

        assert res["backend_used"] == "moss_image"
        assert res["ref_meta"]["used_costume_reference"] is True
        assert res["ref_meta"]["requested_roles"] == ["character", "costume"]
        call = img_stub.calls[-1]
        assert len(call["reference_images"]) == 2
        assert call["reference_images"][0][0] == char_png
        assert call["reference_images"][1][0] == garment_png
        assert [s.role for s in call["reference_specs"]] == ["character", "costume"]
        assert "character from image 1" in call["prompt"]
        assert "outfit from image 2" in call["prompt"]
        assert any("is 4K" in rec.message for rec in caplog.records)
    finally:
        await db.close()
