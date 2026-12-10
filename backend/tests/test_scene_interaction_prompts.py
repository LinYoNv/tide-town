"""Comprehensive pytest suite for Track B: three-mode scene interaction prompts,
highest-authority ``user_persona`` injection, NovelAI V4.5/V5 ``char_captions`` &
``char_reference_strength_override`` wire protocol, ``ImageGenService`` params persistence,
and same-room companion fallback + API pass-through.

Scope & authenticity guarantees:
- Uses real ``Database`` + real ``SCHEMA_SQL`` / ``run_migrations``, real ``NaiNativeProvider``
  wire payload construction, real ``ImageGenService``, real ``TimelineService``, and real
  FastAPI routers (``auth``, ``chat``, ``image_gen``).
- External LLM completions and external NovelAI HTTP endpoints use explicit ``[STUB]``
  clients/transports and are clearly marked as stubs.
"""

from __future__ import annotations

import io
import json
import sqlite3
import struct
import zipfile
import zlib
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

import httpx
import pytest

from app.auth.service import AuthService
from app.chat.timeline_service import TimelineService
from app.config import AppError, Settings
from app.db.crypto import SecretManager
from app.db.database import Database, utc_now_iso
from app.db.migrations import SCHEMA_SQL, run_migrations
from app.image_gen.chat_image import (
    TWO_PERSON_CHAR_REF_STRENGTH_OVERRIDE,
    ComposedImagePrompt,
    _build_image_gen_request,
    _build_image_system_prompt,
    _canonical_tag_key,
    _extract_persona_visual_tags,
    _load_same_room_companion_chars,
    _sanitize_nai_tags,
    _split_top_level_tags,
    build_image_prompt_with_chat_main,
    compose_image_prompt_with_chat_main,
    generate_image_for_message,
)
from app.image_gen.nai_native import NaiNativeProvider
from app.image_gen.service import ImageGenService
from app.image_gen.types import (
    NAI_CHAR_REF_DEFAULT_STRENGTH,
    NAI_MAX_CHAR_CAPTIONS,
    ImageGenRequest,
    normalize_nai_char_captions,
)
from app.llm.client import LLMResult
from app.runtime import AppContainer

try:
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse
    from fastapi.testclient import TestClient

    from app.api import auth as auth_api
    from app.api import chat as chat_api
    from app.api import image_gen as image_gen_api

    _HAS_FASTAPI = True
except ImportError:  # pragma: no cover - allows non-HTTP tests on minimal local Python
    _HAS_FASTAPI = False

_SKIP_WITHOUT_FASTAPI = pytest.mark.skipif(
    not _HAS_FASTAPI,
    reason="fastapi not installed in local environment",
)

TEST_PASSWORD = "SceneInteractTest!2026"
SAMPLE_USER_PERSONA: dict[str, str] = {
    "name": "林阳",
    "description": "住在潮汐小镇的女生房东。外貌特征：170cm、黑短发、黑色眼镜、常穿藏青色针织开衫。",
}
LEGACY_UNCONDITIONAL_SOLO_LINE = "当前为单人第三人称场景：使用 1girl, solo 构图"


# ---------------------------------------------------------------------------
# Deterministic binary fixtures & explicit [STUB] LLM / NAI HTTP helpers
# ---------------------------------------------------------------------------


def _make_png(width: int = 16, height: int = 24, rgb: tuple[int, int, int] = (210, 128, 108)) -> bytes:
    """Build a valid minimal RGB PNG with controllable dimensions."""

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    row = bytes([0]) + bytes(rgb) * width
    idat = zlib.compress(row * height, level=0)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def _make_zip(entries: list[tuple[str, bytes]]) -> bytes:
    """Build a deterministic ZIP archive mirroring NovelAI ``/ai/generate-image`` output."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries:
            zf.writestr(name, data)
    return buf.getvalue()


def _make_nai_stub_transport(
    *,
    png_bytes: bytes | None = None,
    recorded_payloads: list[dict[str, Any]] | None = None,
) -> httpx.MockTransport:
    """[STUB] NovelAI HTTP transport capturing deserialized wire JSON payloads."""
    zip_body = _make_zip([("image_0.png", png_bytes or _make_png(32, 48))])

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/ai/generate-image":
            payload = json.loads(request.content.decode("utf-8"))
            if recorded_payloads is not None:
                recorded_payloads.append(payload)
            return httpx.Response(
                200,
                content=zip_body,
                headers={"Content-Type": "application/zip"},
            )
        return httpx.Response(404, json={"error": f"unexpected path {request.url.path}"})

    return httpx.MockTransport(_handler)


class StubLLMClient:
    """[STUB] Async LLM client capturing ``complete()`` prompts and returning queued outputs."""

    def __init__(self, outputs: list[str] | None = None) -> None:
        self._outputs: list[str] = list(outputs or [])
        self.complete_calls: list[dict[str, Any]] = []

    def push_output(self, text: str) -> None:
        self._outputs.append(text)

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
        content = self._outputs.pop(0) if self._outputs else ""
        return LLMResult(
            content=content,
            thought_content="",
            raw_reasoning="",
            trace_id=f"tr_stub_{len(self.complete_calls)}",
            provider_id="stub_provider",
            model_id="stub-chat-main",
            latency_ms=5,
        )


class RecordingWSHub:
    """In-memory WebSocket hub recording broadcast events in order."""

    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    async def broadcast(self, event_type: str, payload: dict[str, Any]) -> None:
        self.events.append((event_type, dict(payload)))


def _extract_tag_keys(prompt: str) -> list[str]:
    """Extract canonicalized lowercase tag keys from top-level tokens for strict assertions."""
    return [_canonical_tag_key(tok) for tok in _split_top_level_tags(prompt)]


async def _create_migrated_db(db_path: Path) -> Database:
    """Open a real SQLite ``Database`` initialized via ``SCHEMA_SQL`` + ``run_migrations``."""
    assert "CREATE TABLE IF NOT EXISTS generated_images" in SCHEMA_SQL
    db = Database(db_path)
    await db.connect()
    await run_migrations(db)
    return db


async def _seed_room_cast(
    db: Database,
    *,
    primary_ref_asset_id: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Seed 2 enabled characters in ``home_living``, 1 disabled in ``home_living``, 1 enabled in ``home_kitchen``."""
    now = utc_now_iso()
    persona_a = (
        "<Role_Profile>\n"
        "姓名：林晚\n"
        "外貌：银白长发及腰，琥珀色眼眸，带一对柔软白猫耳。\n"
        "关系：喜欢黏着男朋友，常对他撒娇。\n"
        "</Role_Profile>"
    )
    persona_b = (
        "<Role_Profile>\n"
        "姓名：苏晴\n"
        "外貌：栗色短发微卷，碧绿明亮的眼睛，笑容元气。\n"
        "</Role_Profile>"
    )
    persona_disabled = (
        "<Role_Profile>\n"
        "姓名：停用角色\n"
        "外貌：紫色双马尾，红色眼眸。\n"
        "</Role_Profile>"
    )
    persona_other = (
        "<Role_Profile>\n"
        "姓名：异房角色\n"
        "外貌：金色长发，蓝色眼眸。\n"
        "</Role_Profile>"
    )

    chars = [
        (
            "char_a",
            "林晚",
            '["晚晚"]',
            primary_ref_asset_id,
            "silver long hair, amber eyes, cat ears, anime style",
            "温柔的手冲咖啡爱好者",
            persona_a,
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
            persona_b,
            1,
            1,
            "home_living",
        ),
        (
            "char_disabled",
            "停用角色",
            "[]",
            None,
            "purple twintails, red eyes",
            "已停用的同房居民",
            persona_disabled,
            2,
            0,
            "home_living",
        ),
        (
            "char_other_room",
            "异房角色",
            "[]",
            None,
            "blonde long hair, blue eyes",
            "身处厨房的居民",
            persona_other,
            3,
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
        json={"password": TEST_PASSWORD, "device_name": "pytest-scene-interact", "issue_token": True},
    )
    assert resp.status_code == 200, resp.text
    return {"Authorization": f"Bearer {resp.json()['token']}"}


# ---------------------------------------------------------------------------
# 1. System Prompt & Highest-Authority user_persona Injection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend_type", ["nai_native", "sta1n"])
@pytest.mark.parametrize("has_companions", [False, True])
@pytest.mark.parametrize("has_user_persona", [False, True])
def test_scene_system_prompt_removes_unconditional_solo_and_guides_three_modes(
    backend_type: str,
    has_companions: bool,
    has_user_persona: bool,
) -> None:
    """Verify ``mode='scene'`` never emits unconditional solo prompt and includes all 3 modes."""
    sys_prompt = _build_image_system_prompt(
        mode="scene",
        backend_type=backend_type,
        has_companions=has_companions,
        has_user_persona=has_user_persona,
    )
    assert LEGACY_UNCONDITIONAL_SOLO_LINE not in sys_prompt
    for required_token in (
        "pov_hands",
        "two_person",
        "solo_scene",
        "pov, pov hands",
        "char_captions",
        "negative_caption",
        "framing_mode",
        "1boy",
    ):
        assert required_token in sys_prompt, f"missing {required_token!r} in scene system prompt"

    if has_user_persona:
        assert "最高权威" in sys_prompt
        assert "user_persona" in sys_prompt
        assert "覆盖角色设定" in sys_prompt
    if has_companions:
        assert "同框同伴信息" in sys_prompt

    # GPT Image natural-language backend also enforces 3 modes & user_persona authority
    gpt_sys_prompt = _build_image_system_prompt(
        mode="scene",
        backend_type="gpt_image",
        has_companions=has_companions,
        has_user_persona=has_user_persona,
    )
    assert LEGACY_UNCONDITIONAL_SOLO_LINE not in gpt_sys_prompt
    assert "pov_hands" in gpt_sys_prompt
    assert "two_person" in gpt_sys_prompt
    assert "solo_scene" in gpt_sys_prompt
    assert "user_persona" in gpt_sys_prompt

    # Reverse check: selfie mode keeps single-person selfie instructions unchanged
    selfie_sys_prompt = _build_image_system_prompt(
        mode="selfie",
        backend_type=backend_type,
        has_companions=has_companions,
        has_user_persona=has_user_persona,
    )
    assert "1girl, solo, selfie, looking at viewer" in selfie_sys_prompt
    assert "char_captions" not in selfie_sys_prompt
    assert "framing_mode" not in selfie_sys_prompt


def test_extract_persona_visual_tags_respects_eyewear_without_false_eye_color_or_1boy() -> None:
    """Verify visual tag extraction for generic ``user_persona`` and contrast cases."""
    subject, tags = _extract_persona_visual_tags(SAMPLE_USER_PERSONA["description"])
    assert subject == "1girl"
    assert subject != "1boy"
    expected_tags = {"black hair", "short hair", "black-framed eyewear", "glasses"}
    assert set(tags) == expected_tags, f"tag diff: {set(tags) ^ expected_tags}"
    assert "black eyes" not in tags
    assert "1boy" not in tags

    # Contrast 1: colored eyewear + explicit blue eyes -> extracts blue eyes, still no false eye color from eyewear
    subj_blue, tags_blue = _extract_persona_visual_tags("女生，银白短发，黑色眼镜，蓝色眼眸")
    assert subj_blue == "1girl"
    expected_blue = {"silver hair", "short hair", "black-framed eyewear", "glasses", "blue eyes"}
    assert set(tags_blue) == expected_blue, f"tag diff: {set(tags_blue) ^ expected_blue}"
    assert "black eyes" not in tags_blue

    # Contrast 2: gender-neutral description MUST NOT blindly default to 1boy
    subj_neutral, tags_neutral = _extract_persona_visual_tags("温柔安静，喜欢喝红茶")
    assert subj_neutral == "1other"
    assert tags_neutral == []

    # Contrast 3: explicit male persona maps to 1boy
    subj_male, tags_male = _extract_persona_visual_tags("男生，黑短发，黑框眼镜")
    assert subj_male == "1boy"
    expected_male = {"black hair", "short hair", "black-framed eyewear", "glasses"}
    assert set(tags_male) == expected_male, f"tag diff: {set(tags_male) ^ expected_male}"


@pytest.mark.asyncio
async def test_compose_prompt_injects_user_persona_in_scene_and_excludes_in_selfie(
    tmp_path: Path,
) -> None:
    """[STUB LLM] Real DB ``user_persona`` is injected with highest authority in scene, absent in selfie."""
    db = await _create_migrated_db(tmp_path / "persona_inject.db")
    try:
        await db.set_config("user_persona", SAMPLE_USER_PERSONA)
        chars = await _seed_room_cast(db)
        primary = chars["char_a"]

        llm = StubLLMClient(
            outputs=[
                json.dumps(
                    {
                        "framing_mode": "two_person",
                        "prompt": "2girls, hugging, smiling, upper body, cozy living room",
                        "char_captions": [
                            {
                                "char_caption": "1girl, silver long hair, amber eyes, cat ears, hugging",
                                "centers": [{"x": 0.35, "y": 0.5}],
                                "negative_caption": "black hair, glasses",
                            },
                            {
                                "char_caption": "1girl, black hair, short hair, black-framed eyewear, glasses, hugging",
                                "centers": [{"x": 0.65, "y": 0.5}],
                                "negative_caption": "silver hair, cat ears",
                            },
                        ],
                    },
                    ensure_ascii=False,
                ),
                "1girl, solo, selfie, looking at viewer, holding phone, silver long hair, amber eyes, cat ears, smiling, cozy living room",
            ]
        )

        # (a) mode="scene" MUST inject user_persona with highest authority over Role_Profile "男朋友/他"
        scene_composed = await compose_image_prompt_with_chat_main(
            db,
            llm,
            mode="scene",
            backend_type="nai_native",
            target_msg={"id": 10, "sender_id": "char_a", "content": "扑进你怀里抱紧不放！"},
            primary_char=primary,
            recent_messages=[
                {"sender_type": "user", "content": "过来抱抱"},
                {"sender_type": "character", "sender_name": "林晚", "content": "扑进你怀里抱紧不放！"},
            ],
        )
        assert isinstance(scene_composed, ComposedImagePrompt)
        scene_call = llm.complete_calls[0]
        scene_sys = scene_call["system_prompt"]
        scene_user = scene_call["messages"][0]["content"]

        assert LEGACY_UNCONDITIONAL_SOLO_LINE not in scene_sys
        assert "最高权威" in scene_sys
        assert "## 主角（对话中的「你」）" in scene_user
        assert "- 称呼：林阳" in scene_user
        assert "最高权威，覆盖角色设定中任何“男朋友/他/她”等默认泛称" in scene_user
        assert "黑短发" in scene_user
        assert "黑色眼镜" in scene_user
        assert "藏青色针织开衫" in scene_user
        assert "主角（林阳）：过来抱抱" in scene_user
        assert "black eyes" not in scene_composed.prompt.lower()
        assert "1boy" not in scene_composed.prompt.lower()

        # (b) mode="selfie" MUST NOT inject protagonist appearance block; solo selfie remains intact
        selfie_composed = await compose_image_prompt_with_chat_main(
            db,
            llm,
            mode="selfie",
            backend_type="nai_native",
            target_msg={"id": 11, "sender_id": "char_a", "content": "给你拍张自拍看看今天的样子～"},
            primary_char=primary,
            recent_messages=[
                {"sender_type": "user", "content": "发张自拍给我看看"},
            ],
        )
        selfie_call = llm.complete_calls[1]
        selfie_sys = selfie_call["system_prompt"]
        selfie_user = selfie_call["messages"][0]["content"]

        assert "## 主角（对话中的「你」）" not in selfie_user
        assert "黑短发" not in selfie_user
        assert "黑色眼镜" not in selfie_user
        assert "藏青色针织开衫" not in selfie_user
        assert "最高权威" not in selfie_user
        assert "1girl, solo, selfie, looking at viewer" in selfie_sys

        selfie_keys = set(_extract_tag_keys(selfie_composed.prompt))
        assert {"1girl", "solo", "selfie", "looking at viewer"}.issubset(selfie_keys)
        assert selfie_composed.framing_mode == "selfie"
        assert selfie_composed.char_captions == []
        assert selfie_composed.char_reference_strength_override is None
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 2. Three Framing Modes, Real Pain Points & Anti-Selfie/Solo Sanitization
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_pov_hands_rubbing_head_sanitizes_dirty_tags_and_enforces_pov_hands(
    tmp_path: Path,
) -> None:
    """[STUB LLM] 「揉揉」 scene resolves ``pov_hands``, prepends ``pov, pov hands``, strips solo/selfie/style."""
    db = await _create_migrated_db(tmp_path / "pov_hands.db")
    try:
        await db.set_config("user_persona", SAMPLE_USER_PERSONA)
        chars = await _seed_room_cast(db)

        dirty_json = json.dumps(
            {
                "framing_mode": "pov_hands",
                "prompt": (
                    "1girl, solo, solo focus, selfie, taking selfie, front camera, phone camera, "
                    "anime style, best quality, artist:noise_artist, headpat, hand on another's head, "
                    "blushing, looking up, warm bedroom"
                ),
                "char_captions": [
                    {"char_caption": "1girl, should be cleared in pov_hands", "centers": [{"x": 0.5, "y": 0.5}]}
                ],
            },
            ensure_ascii=False,
        )
        llm = StubLLMClient([dirty_json])

        composed = await compose_image_prompt_with_chat_main(
            db,
            llm,
            mode="scene",
            backend_type="nai_native",
            target_msg={"id": 21, "sender_id": "char_a", "content": "呜……别一直揉揉我的脑袋呀，头发都要乱掉啦……"},
            primary_char=chars["char_a"],
            recent_messages=[
                {"sender_type": "user", "content": "伸手揉揉你的头"},
            ],
        )

        assert composed.framing_mode == "pov_hands"
        assert composed.char_captions == []
        assert composed.char_reference_strength_override is None

        keys = _extract_tag_keys(composed.prompt)
        key_set = set(keys)
        assert "pov" in key_set
        assert "pov hands" in key_set
        assert keys[:2] == ["pov", "pov hands"]

        expected_kept = {
            "pov",
            "pov hands",
            "1girl",
            "headpat",
            "hand on another's head",
            "blushing",
            "looking up",
            "warm bedroom",
        }
        assert key_set == expected_kept, f"tag key diff: {key_set ^ expected_kept}"

        for forbidden in (
            "solo",
            "solo focus",
            "selfie",
            "taking selfie",
            "front camera",
            "phone camera",
            "anime style",
            "best quality",
            "artist:noise_artist",
        ):
            assert forbidden not in key_set

        # Verify partial POV completion helpers (only pov -> adds pov hands; only pov hands -> prepends pov)
        only_pov = _extract_tag_keys(
            _sanitize_nai_tags("pov, 1girl, solo, headpat", mode="scene", framing_mode="pov_hands")
        )
        assert only_pov == ["pov", "pov hands", "1girl", "headpat"]
        only_pov_hands = _extract_tag_keys(
            _sanitize_nai_tags("pov hands, 1girl, selfie, headpat", mode="scene", framing_mode="pov_hands")
        )
        assert only_pov_hands == ["pov", "pov hands", "1girl", "headpat"]
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_two_person_kissing_cleans_weight_blocks_and_isolates_char_captions(
    tmp_path: Path,
) -> None:
    """[STUB LLM] 「亲亲」 scene parses ``two_person``, cleans ``1.2::kissing, solo::``, keeps 2 slots, sets 0.60 override."""
    db = await _create_migrated_db(tmp_path / "two_person_kiss.db")
    try:
        await db.set_config("user_persona", SAMPLE_USER_PERSONA)
        chars = await _seed_room_cast(db)

        kiss_json = json.dumps(
            {
                "framing_mode": "two_person",
                "prompt": (
                    "2girls, 1.2::kissing, solo::, 1.3::solo, selfie::, solo, selfie, taking selfie, "
                    "front camera, anime style, best quality, embracing, blush, closed eyes, "
                    "from side, upper body, cozy living room"
                ),
                "char_captions": [
                    {
                        "char_caption": (
                            "1girl, silver long hair, amber eyes, cat ears, solo, anime style, "
                            "1.15::blush, solo::, target#kissing"
                        ),
                        "centers": [{"x": 0.35, "y": 0.5}],
                        "negative_caption": "black hair, black-framed eyewear, glasses",
                    },
                    {
                        "char_caption": (
                            "1girl, black hair, short hair, black-framed eyewear, glasses, "
                            "taking selfie, selfie, source#kissing"
                        ),
                        "centers": [{"x": 0.65, "y": 0.5}],
                        "negative_caption": "silver long hair, cat ears",
                    },
                ],
            },
            ensure_ascii=False,
        )
        llm = StubLLMClient([kiss_json])

        composed = await compose_image_prompt_with_chat_main(
            db,
            llm,
            mode="scene",
            backend_type="nai_native",
            target_msg={"id": 22, "sender_id": "char_a", "content": "唔……突然亲亲我，心跳好快……"},
            primary_char=chars["char_a"],
            recent_messages=[{"sender_type": "user", "content": "凑过去亲亲你"}],
        )

        assert composed.framing_mode == "two_person"
        assert composed.char_reference_strength_override == pytest.approx(TWO_PERSON_CHAR_REF_STRENGTH_OVERRIDE)
        assert composed.char_reference_strength_override == 0.60

        tokens = _split_top_level_tags(composed.prompt)
        assert "1.2::kissing::" in tokens
        assert "1.2::kissing, solo::" not in composed.prompt
        assert "1.3::solo, selfie::" not in composed.prompt

        prompt_keys = set(_extract_tag_keys(composed.prompt))
        for forbidden in ("solo", "selfie", "taking selfie", "front camera", "anime style", "best quality"):
            assert forbidden not in prompt_keys
        assert {"2girls", "kissing", "embracing", "blush", "closed eyes", "from side"}.issubset(prompt_keys)

        # Verify 2 normalized char_captions slots + strict equal length after NAI normalization
        assert len(composed.char_captions) == 2
        slot0 = composed.char_captions[0]
        slot1 = composed.char_captions[1]
        assert "1.15::blush::" in _split_top_level_tags(slot0["char_caption"])
        assert "solo" not in _extract_tag_keys(slot0["char_caption"])
        assert "anime style" not in _extract_tag_keys(slot0["char_caption"])
        assert "selfie" not in _extract_tag_keys(slot1["char_caption"])
        assert "taking selfie" not in _extract_tag_keys(slot1["char_caption"])
        assert "black eyes" not in slot1["char_caption"].lower()
        assert "1boy" not in slot1["char_caption"].lower()

        pos_slots, neg_slots, use_coords = normalize_nai_char_captions(composed.char_captions)
        assert len(pos_slots) == len(neg_slots) == 2
        assert use_coords is True
        assert pos_slots[0]["centers"] == [{"x": 0.35, "y": 0.5}]
        assert pos_slots[1]["centers"] == [{"x": 0.65, "y": 0.5}]
        assert neg_slots[0]["char_caption"] == "black hair, black-framed eyewear, glasses"
        assert neg_slots[1]["char_caption"] == "silver long hair, cat ears"
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_two_person_synthesizes_two_slot_fallback_captions_when_llm_omits_them(
    tmp_path: Path,
) -> None:
    """[STUB LLM] Empty/1-slot ``char_captions`` in ``two_person`` synthesizes clean 2-slot isolation from DB persona."""
    db = await _create_migrated_db(tmp_path / "two_person_synth.db")
    try:
        await db.set_config("user_persona", SAMPLE_USER_PERSONA)
        chars = await _seed_room_cast(db)

        no_caption_json = json.dumps(
            {
                "framing_mode": "two_person",
                "prompt": "2girls, kissing, embracing, blush, upper body, cozy living room",
                "char_captions": [],
            },
            ensure_ascii=False,
        )
        llm = StubLLMClient([no_caption_json])

        composed = await compose_image_prompt_with_chat_main(
            db,
            llm,
            mode="scene",
            backend_type="nai_native",
            target_msg={"id": 23, "sender_id": "char_a", "content": "踮起脚尖轻吻你的唇角。"},
            primary_char=chars["char_a"],
            recent_messages=[{"sender_type": "user", "content": "亲亲"}],
        )

        assert composed.framing_mode == "two_person"
        assert composed.char_reference_strength_override == 0.60
        assert len(composed.char_captions) == 2

        slot0, slot1 = composed.char_captions
        slot0_keys = set(_extract_tag_keys(slot0["char_caption"]))
        slot1_keys = set(_extract_tag_keys(slot1["char_caption"]))

        assert {"1girl", "silver long hair", "amber eyes", "cat ears"}.issubset(slot0_keys)
        assert "anime style" not in slot0_keys
        assert slot0["centers"] == [{"x": 0.35, "y": 0.5}]
        assert "black hair" in slot0["negative_caption"]
        assert "black-framed eyewear" in slot0["negative_caption"]

        assert {"1girl", "black hair", "short hair", "black-framed eyewear", "glasses"}.issubset(slot1_keys)
        assert "black eyes" not in slot1_keys
        assert "1boy" not in slot1_keys
        assert slot1["centers"] == [{"x": 0.65, "y": 0.5}]
        assert "silver long hair" in slot1["negative_caption"]
        assert "cat ears" in slot1["negative_caption"]
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_solo_scene_reading_book_keeps_solo_but_strips_selfie(tmp_path: Path) -> None:
    """[STUB LLM] 「独自看书」 resolves ``solo_scene``: preserves ``1girl, solo`` while forbidding ``selfie``."""
    db = await _create_migrated_db(tmp_path / "solo_reading.db")
    try:
        await db.set_config("user_persona", SAMPLE_USER_PERSONA)
        chars = await _seed_room_cast(db)

        solo_json = json.dumps(
            {
                "framing_mode": "solo_scene",
                "prompt": (
                    "1girl, solo, selfie, taking selfie, front camera, anime style, best quality, "
                    "silver long hair, amber eyes, reading book, sitting by window, afternoon sunlight"
                ),
                "char_captions": [],
            },
            ensure_ascii=False,
        )
        llm = StubLLMClient([solo_json])

        composed = await compose_image_prompt_with_chat_main(
            db,
            llm,
            mode="scene",
            backend_type="nai_native",
            target_msg={"id": 24, "sender_id": "char_a", "content": "我在窗边安安静静看了一下午旧小说。"},
            primary_char=chars["char_a"],
            recent_messages=[{"sender_type": "user", "content": "下午在做什么呀？"}],
        )

        assert composed.framing_mode == "solo_scene"
        assert composed.char_captions == []
        assert composed.char_reference_strength_override is None

        keys = set(_extract_tag_keys(composed.prompt))
        expected = {
            "1girl",
            "solo",
            "silver long hair",
            "amber eyes",
            "reading book",
            "sitting by window",
            "afternoon sunlight",
        }
        assert keys == expected, f"tag key diff: {keys ^ expected}"
        for forbidden in ("selfie", "taking selfie", "front camera", "anime style", "best quality"):
            assert forbidden not in keys
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_plaintext_fallback_with_thought_and_brace_weights_and_legacy_str_wrapper(
    tmp_path: Path,
) -> None:
    """[STUB LLM] Non-JSON output wrapped in ``<thought>`` / ``{headpat}`` degrades safely; legacy wrapper returns ``str``."""
    db = await _create_migrated_db(tmp_path / "fallback.db")
    try:
        await db.set_config("user_persona", SAMPLE_USER_PERSONA)
        chars = await _seed_room_cast(db)

        llm = StubLLMClient(
            outputs=[
                # 1. Plain text starting with `{headpat}` after `<thought>` (must not break JSON parser!)
                "<thought>主角正在揉揉她的头发，采用第一人称手部视角</thought>\n"
                "{headpat}, 1girl, solo, selfie, front camera, anime style, blushing, looking up, warm bedroom",
                # 2. Plain text for kissing dialogue wrapped in `<think>` and code fence
                "<think>两人亲吻互动</think>\n"
                "```text\n2girls, 1.2::kissing, solo::, hugging, selfie, blush, profile, living room\n```",
                # 3. For backward-compatible build_image_prompt_with_chat_main -> str
                "<thought>思考中</thought>\n{headpat}, 1girl, solo, smiling, soft light",
            ]
        )

        # Case A: `<thought>` + `{headpat}` plain-text fallback
        pov_res = await compose_image_prompt_with_chat_main(
            db,
            llm,
            mode="scene",
            backend_type="nai_native",
            target_msg={"id": 31, "sender_id": "char_a", "content": "别揉啦，头发要翘起来了～"},
            primary_char=chars["char_a"],
            recent_messages=[{"sender_type": "user", "content": "揉揉头"}],
        )
        assert pov_res.framing_mode == "pov_hands"
        assert pov_res.char_captions == []
        assert pov_res.char_reference_strength_override is None
        pov_tokens = _split_top_level_tags(pov_res.prompt)
        assert "{headpat}" in pov_tokens
        pov_keys = set(_extract_tag_keys(pov_res.prompt))
        assert {"pov", "pov hands", "headpat", "1girl", "blushing", "looking up", "warm bedroom"} == pov_keys
        for forbidden in ("solo", "selfie", "front camera", "anime style"):
            assert forbidden not in pov_keys

        # Case B: `<think>` + fenced plain-text two_person fallback
        kiss_res = await compose_image_prompt_with_chat_main(
            db,
            llm,
            mode="scene",
            backend_type="nai_native",
            target_msg={"id": 32, "sender_id": "char_a", "content": "轻轻回吻了你。"},
            primary_char=chars["char_a"],
            recent_messages=[{"sender_type": "user", "content": "亲亲"}],
        )
        assert kiss_res.framing_mode == "two_person"
        assert kiss_res.char_reference_strength_override == 0.60
        assert "1.2::kissing::" in _split_top_level_tags(kiss_res.prompt)
        assert "solo" not in _extract_tag_keys(kiss_res.prompt)
        assert "selfie" not in _extract_tag_keys(kiss_res.prompt)
        assert len(kiss_res.char_captions) == 2

        # Case C: legacy wrapper MUST still return plain `str`
        legacy_prompt = await build_image_prompt_with_chat_main(
            db,
            llm,
            mode="scene",
            backend_type="nai_native",
            target_msg={"id": 33, "sender_id": "char_a", "content": "眯起眼睛蹭了蹭你的掌心。"},
            primary_char=chars["char_a"],
            recent_messages=[{"sender_type": "user", "content": "摸摸头"}],
        )
        assert type(legacy_prompt) is str
        assert "{headpat}" in legacy_prompt
        assert "pov, pov hands" in legacy_prompt
        assert "solo" not in _extract_tag_keys(legacy_prompt)

        # Case D: gpt_image scene JSON preserves natural-language prose & omits NAI char_captions
        llm.push_output(
            json.dumps(
                {
                    "framing_mode": "two_person",
                    "prompt": "Two girls sharing a gentle kiss beside a sunlit window in a cozy living room.",
                    "char_captions": [{"char_caption": "ignored for gpt_image"}],
                },
                ensure_ascii=False,
            )
        )
        gpt_res = await compose_image_prompt_with_chat_main(
            db,
            llm,
            mode="scene",
            backend_type="gpt_image",
            target_msg={"id": 34, "sender_id": "char_a", "content": "轻轻吻住你。"},
            primary_char=chars["char_a"],
            recent_messages=[{"sender_type": "user", "content": "亲亲"}],
        )
        assert gpt_res.framing_mode == "two_person"
        assert gpt_res.prompt == "Two girls sharing a gentle kiss beside a sunlit window in a cozy living room."
        assert gpt_res.char_captions == []
        assert gpt_res.char_reference_strength_override == 0.60
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 3. NAI V5 / V4.5 / V3 Wire Protocol & ImageGenService Persistence
# ---------------------------------------------------------------------------


def test_normalize_nai_char_captions_validation_and_equal_length_invariant() -> None:
    """Verify ``normalize_nai_char_captions`` clamping, malformed-item resilience, and equal-length guarantee."""
    # Non-list input -> safe empty result
    assert normalize_nai_char_captions("not-a-list") == ([], [], False)
    assert normalize_nai_char_captions(None) == ([], [], False)

    # Clamping, skipping malformed / empty captions, boolean & NaN coords
    raw = [
        "bad-entry",
        {"char_caption": "   ", "centers": [{"x": 0.2, "y": 0.3}]},
        {
            "char_caption": "1girl, silver hair",
            "negative_caption": "black hair",
            "centers": [
                {"x": True, "y": 0.5},
                {"x": float("nan"), "y": 0.5},
                {"x": -0.25, "y": 1.75},
            ],
        },
        {
            "char_caption": "1girl, black hair",
            "negative_caption": None,
            "centers": [{"x": "invalid", "y": "bad"}],
        },
    ]
    pos, neg, use_coords = normalize_nai_char_captions(raw)
    assert len(pos) == len(neg) == 2
    assert use_coords is True
    assert pos[0] == {"char_caption": "1girl, silver hair", "centers": [{"x": 0.0, "y": 1.0}]}
    assert neg[0] == {"char_caption": "black hair", "centers": [{"x": 0.0, "y": 1.0}]}
    assert pos[1] == {"char_caption": "1girl, black hair", "centers": [{"x": 0.5, "y": 0.5}]}
    assert neg[1] == {"char_caption": "", "centers": [{"x": 0.5, "y": 0.5}]}

    # Explicit coords absent on every slot -> use_coords is False
    pos_nc, neg_nc, use_coords_nc = normalize_nai_char_captions(
        [{"char_caption": "1girl, cat ears", "negative_caption": "glasses"}]
    )
    assert len(pos_nc) == len(neg_nc) == 1
    assert use_coords_nc is False

    # Cap at NAI_MAX_CHAR_CAPTIONS (6)
    oversized = [{"char_caption": f"1girl, tag{i}", "centers": [{"x": 0.5, "y": 0.5}]} for i in range(9)]
    pos_cap, neg_cap, use_coords_cap = normalize_nai_char_captions(oversized)
    assert len(pos_cap) == len(neg_cap) == NAI_MAX_CHAR_CAPTIONS == 6
    assert use_coords_cap is True


@pytest.mark.asyncio
async def test_nai_v5_wire_payload_char_captions_and_strict_int_director_params() -> None:
    """[STUB HTTP] Real ``NaiNativeProvider`` V5 wire payload: override=0.60, strict ``int`` [0]/[1], equal-length captions."""
    recorded: list[dict[str, Any]] = []
    transport = _make_nai_stub_transport(recorded_payloads=recorded)
    ref_png = _make_png(16, 24, (190, 120, 150))

    provider = NaiNativeProvider(
        base_url="https://relay-b.example.com",
        api_key="pst-test-v5-key-0001",
        model="nai-diffusion-5-full",
        enable_char_reference=True,
        char_reference_strength=0.85,
        char_reference_fidelity=0.6,
        transport=transport,
    )

    two_slots = [
        {
            "char_caption": "1girl, silver long hair, amber eyes, cat ears, target#kissing",
            "centers": [{"x": 0.35, "y": 0.5}],
            "negative_caption": "black hair, glasses",
        },
        {
            "char_caption": "1girl, black hair, short hair, black-framed eyewear, glasses, source#kissing",
            "centers": [{"x": 0.65, "y": 0.5}],
            "negative_caption": "silver long hair, cat ears",
        },
    ]
    req = ImageGenRequest(
        prompt="2girls, 1.2::kissing::, embracing, blush, upper body, warm room",
        negative_prompt="lowres, bad anatomy",
        model="nai-diffusion-5-full",
        noise_schedule="native",
        reference_images=[(ref_png, "image/png")],
        char_captions=two_slots,
        char_reference_strength_override=0.60,
    )

    result = await provider.generate(req)
    assert len(recorded) == 1
    payload = recorded[0]
    params = payload["parameters"]

    assert payload["model"] == "nai-diffusion-5-full"
    assert params["noise_schedule"] == "karras"

    # Strength override effective + strict Python `int` (not float/bool) for V5 fixed director params
    assert params["director_reference_strength_values"] == [0.6]
    sec_vals = params["director_reference_secondary_strength_values"]
    info_vals = params["director_reference_information_extracted"]
    assert sec_vals == [0]
    assert info_vals == [1]
    assert all(type(v) is int for v in sec_vals), f"expected int elements, got {[type(v) for v in sec_vals]}"
    assert all(type(v) is int for v in info_vals), f"expected int elements, got {[type(v) for v in info_vals]}"

    # Equal-length v4_prompt / v4_negative_prompt char_captions with use_coords=True & use_order=True
    v4_prompt = params["v4_prompt"]
    v4_neg = params["v4_negative_prompt"]
    pos_caps = v4_prompt["caption"]["char_captions"]
    neg_caps = v4_neg["caption"]["char_captions"]
    assert len(pos_caps) == len(neg_caps) == 2
    assert v4_prompt["use_coords"] is True
    assert v4_prompt["use_order"] is True
    assert pos_caps[0]["centers"] == neg_caps[0]["centers"] == [{"x": 0.35, "y": 0.5}]
    assert pos_caps[1]["centers"] == neg_caps[1]["centers"] == [{"x": 0.65, "y": 0.5}]
    assert neg_caps[0]["char_caption"] == "black hair, glasses"
    assert neg_caps[1]["char_caption"] == "silver long hair, cat ears"

    # Result metadata matches wire execution
    assert result.meta["char_reference_used"] is True
    assert result.meta["char_reference_strength"] == 0.6
    assert result.meta["char_captions_count"] == 2


@pytest.mark.asyncio
async def test_nai_v45_override_applies_and_subsequent_request_recovers_default_085() -> None:
    """[STUB HTTP] NAI V4.5 applies per-request override 0.60 without mutating configured 0.85."""
    recorded: list[dict[str, Any]] = []
    transport = _make_nai_stub_transport(recorded_payloads=recorded)
    ref_png = _make_png(16, 24, (130, 175, 220))

    provider = NaiNativeProvider(
        base_url="https://image.novelai.net",
        api_key="pst-test-v45-key-0002",
        model="nai-diffusion-4-5-full",
        enable_char_reference=True,
        char_reference_strength=NAI_CHAR_REF_DEFAULT_STRENGTH,
        char_reference_fidelity=0.6,
        transport=transport,
    )
    assert provider.char_reference_strength == 0.85

    # Call 1: with explicit strength override=0.60
    res_override = await provider.generate(
        ImageGenRequest(
            prompt="2girls, hugging, blush",
            model="nai-diffusion-4-5-full",
            reference_images=[(ref_png, "image/png")],
            char_captions=[
                {"char_caption": "1girl, silver hair", "centers": [{"x": 0.35, "y": 0.5}], "negative_caption": "black hair"},
                {"char_caption": "1girl, black hair", "centers": [{"x": 0.65, "y": 0.5}], "negative_caption": "silver hair"},
            ],
            char_reference_strength_override=0.60,
        )
    )
    assert provider.char_reference_strength == 0.85
    p1 = recorded[0]["parameters"]
    assert p1["director_reference_strength_values"] == [0.6]
    assert p1["director_reference_secondary_strength_values"] == [0.4]
    assert p1["director_reference_information_extracted"] == [1.0]
    assert len(p1["v4_prompt"]["caption"]["char_captions"]) == 2
    assert len(p1["v4_negative_prompt"]["caption"]["char_captions"]) == 2
    assert res_override.meta["char_reference_strength"] == 0.6
    assert res_override.meta["char_captions_count"] == 2

    # Call 2: no override -> MUST recover default 0.85
    res_default = await provider.generate(
        ImageGenRequest(
            prompt="1girl, solo, reading book",
            model="nai-diffusion-4-5-full",
            reference_images=[(ref_png, "image/png")],
            char_captions=[],
            char_reference_strength_override=None,
        )
    )
    p2 = recorded[1]["parameters"]
    assert p2["director_reference_strength_values"] == [0.85]
    assert p2["v4_prompt"]["caption"]["char_captions"] == []
    assert p2["v4_negative_prompt"]["caption"]["char_captions"] == []
    assert p2["v4_prompt"]["use_coords"] is False
    assert p2["v4_prompt"]["use_order"] is True
    assert res_default.meta["char_reference_strength"] == 0.85
    assert res_default.meta["char_captions_count"] == 0
    assert provider.char_reference_strength == 0.85

    # Call 3: invalid boolean override ignored -> still uses 0.85
    res_bad_override = await provider.generate(
        ImageGenRequest(
            prompt="1girl, solo, drinking tea",
            model="nai-diffusion-4-5-full",
            reference_images=[(ref_png, "image/png")],
            char_reference_strength_override=True,  # type: ignore[arg-type]
        )
    )
    assert recorded[2]["parameters"]["director_reference_strength_values"] == [0.85]
    assert res_bad_override.meta["char_reference_strength"] == 0.85


@pytest.mark.asyncio
async def test_nai_v3_omits_v4_prompt_and_director_reference_without_error() -> None:
    """[STUB HTTP] NAI V3 skips ``v4_prompt`` / ``v4_negative_prompt`` / ``director_reference_*`` cleanly."""
    recorded: list[dict[str, Any]] = []
    transport = _make_nai_stub_transport(recorded_payloads=recorded)
    ref_png = _make_png(16, 24, (140, 140, 210))

    provider = NaiNativeProvider(
        base_url="https://image.novelai.net",
        api_key="pst-test-v3-key-0003",
        model="nai-diffusion-3",
        enable_char_reference=True,
        char_reference_strength=0.85,
        transport=transport,
    )

    result = await provider.generate(
        ImageGenRequest(
            prompt="2girls, kissing, cozy living room",
            negative_prompt="lowres",
            model="nai-diffusion-3",
            reference_images=[(ref_png, "image/png")],
            char_captions=[
                {"char_caption": "1girl, silver hair", "centers": [{"x": 0.35, "y": 0.5}]},
                {"char_caption": "1girl, black hair", "centers": [{"x": 0.65, "y": 0.5}]},
            ],
            char_reference_strength_override=0.60,
        )
    )

    assert len(recorded) == 1
    params = recorded[0]["parameters"]
    assert "v4_prompt" not in params
    assert "v4_negative_prompt" not in params
    assert "director_reference_images" not in params
    assert "director_reference_strength_values" not in params
    assert result.meta["char_captions_count"] == 0
    assert result.meta["char_reference_used"] is False
    assert result.meta["char_reference_strength"] is None


@pytest.mark.asyncio
async def test_image_gen_service_persists_scene_params_and_does_not_mutate_db_strength(
    tmp_path: Path,
) -> None:
    """[STUB HTTP] Real ``ImageGenService`` persists ``scene_framing_mode``, ``char_reference_strength``, ``char_captions_count``."""
    cfg = Settings(data_dir=tmp_path / "data", admin_password=TEST_PASSWORD)
    cfg.ensure_data_dirs()
    db = await _create_migrated_db(cfg.db_path)
    recorded: list[dict[str, Any]] = []
    transport = _make_nai_stub_transport(recorded_payloads=recorded)

    try:
        secrets = SecretManager(cfg.secret_path)
        svc = ImageGenService(db=db, settings=cfg, secrets=secrets, transport=transport)
        await svc.update_config(
            {
                "enabled": True,
                "active_backend": "nai_native",
                "nai_native": {
                    "base_url": "https://relay-b.example.com",
                    "api_key": "pst-service-test-key-0004",
                    "model": "nai-diffusion-5-full",
                    "protocol_mode": "native_ai",
                    "proxy_url": "",
                    "enable_char_reference": True,
                    "char_reference_strength": 0.85,
                    "char_reference_fidelity": 0.6,
                },
            }
        )

        ref_png = _make_png(20, 30, (180, 120, 140))

        # 1. two_person generation with 2 char_captions & 0.60 strength override
        req_two = ImageGenRequest(
            prompt="2girls, 1.2::kissing::, embracing, warm living room",
            kind="chat_scene",
            reference_images=[(ref_png, "image/png")],
            char_captions=[
                {
                    "char_caption": "1girl, silver long hair, amber eyes",
                    "centers": [{"x": 0.35, "y": 0.5}],
                    "negative_caption": "black hair, glasses",
                },
                {
                    "char_caption": "1girl, black hair, short hair, black-framed eyewear, glasses",
                    "centers": [{"x": 0.65, "y": 0.5}],
                    "negative_caption": "silver long hair",
                },
            ],
            char_reference_strength_override=0.60,
            extra={"scene_framing_mode": "two_person"},
        )
        res_two = await svc.generate_image(prompt=req_two, kind="chat_scene")
        asset_two_id = res_two["asset_id"]

        row_two = await db.fetchone(
            "SELECT params_json FROM generated_images WHERE id = ?",
            (asset_two_id,),
        )
        assert row_two is not None
        params_two = json.loads(row_two["params_json"])
        assert params_two["scene_framing_mode"] == "two_person"
        assert params_two["char_reference_strength"] == 0.6
        assert params_two["char_captions_count"] == 2
        assert params_two["char_reference_used"] is True

        # Persistent DB config MUST remain untouched at 0.85
        raw_cfg = await svc.get_raw_config()
        assert raw_cfg["nai_native"]["char_reference_strength"] == 0.85

        # 2. Subsequent pov_hands generation with no override -> recovers 0.85 in wire & DB params_json
        req_pov = ImageGenRequest(
            prompt="pov, pov hands, headpat, 1girl, blushing",
            kind="chat_scene",
            reference_images=[(ref_png, "image/png")],
            char_captions=[],
            char_reference_strength_override=None,
            extra={"scene_framing_mode": "pov_hands"},
        )
        res_pov = await svc.generate_image(prompt=req_pov, kind="chat_scene")
        row_pov = await db.fetchone(
            "SELECT params_json FROM generated_images WHERE id = ?",
            (res_pov["asset_id"],),
        )
        assert row_pov is not None
        params_pov = json.loads(row_pov["params_json"])
        assert params_pov["scene_framing_mode"] == "pov_hands"
        assert params_pov["char_reference_strength"] == 0.85
        assert params_pov["char_captions_count"] == 0
        assert recorded[1]["parameters"]["director_reference_strength_values"] == [0.85]
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 4. Same-Room Companion Fallback, Explicit Empty List & Phone Isolation + API
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_same_room_companion_fallback_explicit_empty_and_phone_isolation(
    tmp_path: Path,
) -> None:
    """[STUB LLM & HTTP] Verify ``generate_image_for_message`` companion resolution across all 3 paths."""
    cfg = Settings(data_dir=tmp_path / "data", admin_password=TEST_PASSWORD)
    cfg.ensure_data_dirs()
    db = await _create_migrated_db(cfg.db_path)
    recorded_wire: list[dict[str, Any]] = []
    transport = _make_nai_stub_transport(recorded_payloads=recorded_wire)
    ws_hub = RecordingWSHub()

    try:
        await db.set_config("user_persona", SAMPLE_USER_PERSONA)

        # Save a real PNG character reference image on disk for char_a
        ref_asset_id = "ref_char_a_01"
        (cfg.character_assets_dir / f"{ref_asset_id}.png").write_bytes(_make_png(24, 36, (215, 145, 165)))
        await _seed_room_cast(db, primary_ref_asset_id=ref_asset_id)

        secrets = SecretManager(cfg.secret_path)
        image_gen_service = ImageGenService(db=db, settings=cfg, secrets=secrets, transport=transport)
        await image_gen_service.update_config(
            {
                "enabled": True,
                "active_backend": "nai_native",
                "nai_native": {
                    "base_url": "https://relay-b.example.com",
                    "api_key": "pst-companion-test-key-0005",
                    "model": "nai-diffusion-5-full",
                    "protocol_mode": "native_ai",
                    "proxy_url": "",
                    "enable_char_reference": True,
                    "char_reference_strength": 0.85,
                    "char_reference_fidelity": 0.6,
                },
            }
        )

        timeline = TimelineService(db=db, settings=cfg)
        in_person_msg = await timeline.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a", "char_b"],
            content="苏晴刚端来热茶，我们一起坐在客厅沙发上聊天。",
        )
        phone_msg = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            room_id=None,
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="手机上给你发消息呢，我在窗边看云。",
        )
        phone_msg_with_room = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            room_id="home_living",
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="就算记录里带了房间号，手机频道也不应该查同房伴侣。",
        )

        llm = StubLLMClient(
            outputs=[
                json.dumps(
                    {
                        "framing_mode": "two_person",
                        "prompt": "2girls, sitting on sofa, drinking tea, warm living room",
                        "char_captions": [
                            {
                                "char_caption": "1girl, silver long hair, amber eyes, cat ears",
                                "centers": [{"x": 0.35, "y": 0.5}],
                                "negative_caption": "short brown hair",
                            },
                            {
                                "char_caption": "1girl, short brown hair, green eyes, hairclip",
                                "centers": [{"x": 0.65, "y": 0.5}],
                                "negative_caption": "silver long hair, cat ears",
                            },
                        ],
                    },
                    ensure_ascii=False,
                ),
                json.dumps(
                    {
                        "framing_mode": "solo_scene",
                        "prompt": "1girl, solo, silver long hair, amber eyes, sitting on sofa, living room",
                        "char_captions": [],
                    },
                    ensure_ascii=False,
                ),
                json.dumps(
                    {
                        "framing_mode": "solo_scene",
                        "prompt": "1girl, solo, silver long hair, looking out window, soft daylight",
                        "char_captions": [],
                    },
                    ensure_ascii=False,
                ),
                json.dumps(
                    {
                        "framing_mode": "solo_scene",
                        "prompt": "1girl, solo, silver long hair, drinking tea, quiet afternoon",
                        "char_captions": [],
                    },
                    ensure_ascii=False,
                ),
            ]
        )

        # (A) companion_char_ids=None on real physical room -> precisely discovers enabled same-room char_b ONLY
        res_fallback = await generate_image_for_message(
            db=db,
            llm_client=llm,
            image_gen_service=image_gen_service,
            timeline_service=timeline,
            ws_hub=ws_hub,
            message_id=int(in_person_msg["id"]),
            mode="scene",
            companion_char_ids=None,
        )
        call_a = llm.complete_calls[0]
        assert call_a["manifest"]["companion_char_ids"] == ["char_b"]
        user_prompt_a = call_a["messages"][0]["content"]
        assert "## 同框同伴信息" in user_prompt_a
        assert "苏晴" in user_prompt_a
        assert "停用角色" not in user_prompt_a
        assert "异房角色" not in user_prompt_a

        # End-to-end verification: wire payload & DB params_json reflect two_person + 0.60 + 2 captions
        assert res_fallback["scene_framing_mode"] == "two_person"
        wire_a = recorded_wire[0]["parameters"]
        assert wire_a["director_reference_strength_values"] == [0.6]
        assert wire_a["director_reference_secondary_strength_values"] == [0]
        assert all(type(v) is int for v in wire_a["director_reference_secondary_strength_values"])
        assert wire_a["director_reference_information_extracted"] == [1]
        assert all(type(v) is int for v in wire_a["director_reference_information_extracted"])
        assert len(wire_a["v4_prompt"]["caption"]["char_captions"]) == 2
        assert len(wire_a["v4_negative_prompt"]["caption"]["char_captions"]) == 2

        asset_a_id = res_fallback["attachment"]["asset_id"]
        row_a = await db.fetchone("SELECT params_json FROM generated_images WHERE id = ?", (asset_a_id,))
        assert row_a is not None
        params_a = json.loads(row_a["params_json"])
        assert params_a["scene_framing_mode"] == "two_person"
        assert params_a["char_reference_strength"] == 0.6
        assert params_a["char_captions_count"] == 2

        # (B) Explicit companion_char_ids=[] -> MUST stay empty (NEVER overwritten by DB fallback)
        await generate_image_for_message(
            db=db,
            llm_client=llm,
            image_gen_service=image_gen_service,
            timeline_service=timeline,
            ws_hub=ws_hub,
            message_id=int(in_person_msg["id"]),
            mode="scene",
            companion_char_ids=[],
        )
        call_b = llm.complete_calls[1]
        assert call_b["manifest"]["companion_char_ids"] == []
        user_prompt_b = call_b["messages"][0]["content"]
        assert "## 同框同伴信息" not in user_prompt_b
        assert "苏晴" not in user_prompt_b.split("## 近期对话上下文")[0]

        # (C) Phone channel (both room_id=None and defensive room_id="home_living") -> MUST NOT query companions
        for call_idx, msg_obj in enumerate((phone_msg, phone_msg_with_room), start=2):
            await generate_image_for_message(
                db=db,
                llm_client=llm,
                image_gen_service=image_gen_service,
                timeline_service=timeline,
                ws_hub=ws_hub,
                message_id=int(msg_obj["id"]),
                mode="scene",
                companion_char_ids=None,
            )
            phone_call = llm.complete_calls[call_idx]
            assert phone_call["manifest"]["companion_char_ids"] == []
            assert "## 同框同伴信息" not in phone_call["messages"][0]["content"]
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_load_same_room_companion_chars_and_request_builder_direct(tmp_path: Path) -> None:
    """Verify ``_load_same_room_companion_chars`` filtering & ``_build_image_gen_request`` wiring directly."""
    db = await _create_migrated_db(tmp_path / "companion_direct.db")
    try:
        await _seed_room_cast(db)

        companions = await _load_same_room_companion_chars(
            db,
            room_id="home_living",
            primary_char_id="char_a",
        )
        assert [str(c["id"]) for c in companions] == ["char_b"]

        # Empty room_id returns [] safely
        assert await _load_same_room_companion_chars(db, room_id="", primary_char_id="char_a") == []

        # Room with only char_other_room returns [] when char_other_room is primary
        assert (
            await _load_same_room_companion_chars(
                db, room_id="home_kitchen", primary_char_id="char_other_room"
            )
            == []
        )

        # _build_image_gen_request passes scene_framing_mode, char_captions, and strength override cleanly
        req_two = _build_image_gen_request(
            prompt="2girls, kissing",
            kind="chat_scene",
            reference_images=[(_make_png(), "image/png")],
            framing_mode="two_person",
            char_captions=[
                {"char_caption": "1girl, silver hair", "centers": [{"x": 0.35, "y": 0.5}]},
                {"char_caption": "1girl, black hair", "centers": [{"x": 0.65, "y": 0.5}]},
            ],
            char_reference_strength_override=0.60,
        )
        assert req_two.extra == {"scene_framing_mode": "two_person"}
        assert len(req_two.char_captions) == 2
        assert req_two.char_reference_strength_override == 0.60

        req_selfie = _build_image_gen_request(
            prompt="1girl, solo, selfie",
            kind="chat_selfie",
            reference_images=[],
            framing_mode=None,
            char_captions=[],
            char_reference_strength_override=None,
        )
        assert req_selfie.extra == {}
        assert req_selfie.char_captions == []
        assert req_selfie.char_reference_strength_override is None
    finally:
        await db.close()


@_SKIP_WITHOUT_FASTAPI
@pytest.mark.asyncio
async def test_api_helper_resolve_same_room_companion_ids_filters_disabled_other_room_and_phone(
    tmp_path: Path,
) -> None:
    """Verify ``api.chat._resolve_same_room_companion_ids`` exact filtering rules against real SQLite."""
    cfg = Settings(data_dir=tmp_path / "data", admin_password=TEST_PASSWORD)
    cfg.ensure_data_dirs()
    db = await _create_migrated_db(cfg.db_path)
    try:
        await _seed_room_cast(db)
        timeline = TimelineService(db=db, settings=cfg)

        msg_room = await timeline.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a", "char_b"],
            content="客厅里很暖和。",
        )
        msg_phone = await timeline.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            room_id=None,
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="手机发来一条消息。",
        )
        msg_user = await timeline.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a", "char_b"],
            content="大家好呀",
        )
        msg_recalled = await timeline.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="这条消息稍后撤回。",
        )
        await timeline.recall_message(int(msg_recalled["id"]), recall_pair=False)

        assert await chat_api._resolve_same_room_companion_ids(db, int(msg_room["id"])) == ["char_b"]
        assert await chat_api._resolve_same_room_companion_ids(db, int(msg_phone["id"])) is None
        assert await chat_api._resolve_same_room_companion_ids(db, int(msg_user["id"])) is None
        assert await chat_api._resolve_same_room_companion_ids(db, int(msg_recalled["id"])) is None
    finally:
        await db.close()


@_SKIP_WITHOUT_FASTAPI
def test_rest_generate_message_image_api_companion_passthrough_and_e2e_wire(tmp_path: Path) -> None:
    """[STUB LLM & HTTP] Real FastAPI ``POST /api/chat/messages/{id}/generate-image`` pass-through & wire verification."""
    cfg = Settings(data_dir=tmp_path / "data", admin_password=TEST_PASSWORD)
    recorded_wire: list[dict[str, Any]] = []
    nai_transport = _make_nai_stub_transport(png_bytes=_make_png(32, 48), recorded_payloads=recorded_wire)
    ws_hub = RecordingWSHub()
    holder: dict[str, Any] = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        cfg.ensure_data_dirs()
        db = await _create_migrated_db(cfg.db_path)
        await db.set_config("user_persona", SAMPLE_USER_PERSONA)

        ref_asset_id = "ref_api_char_a"
        (cfg.character_assets_dir / f"{ref_asset_id}.png").write_bytes(_make_png(24, 36, (210, 150, 175)))
        await _seed_room_cast(db, primary_ref_asset_id=ref_asset_id)

        secrets = SecretManager(cfg.secret_path)
        auth_service = AuthService(db=db, settings=cfg)
        await auth_service.ensure_password_initialized()
        timeline_service = TimelineService(db=db, settings=cfg)
        image_gen_service = ImageGenService(
            db=db,
            settings=cfg,
            secrets=secrets,
            transport=nai_transport,
        )
        llm_client = StubLLMClient(
            outputs=[
                # 1. In-person scene -> two_person with 2 slots + dirty weight block
                json.dumps(
                    {
                        "framing_mode": "two_person",
                        "prompt": "2girls, 1.2::kissing, solo::, embracing, selfie, upper body, cozy living room",
                        "char_captions": [
                            {
                                "char_caption": "1girl, silver long hair, amber eyes, cat ears, target#kissing",
                                "centers": [{"x": 0.35, "y": 0.5}],
                                "negative_caption": "black hair, black-framed eyewear, glasses",
                            },
                            {
                                "char_caption": "1girl, black hair, short hair, black-framed eyewear, glasses, source#kissing",
                                "centers": [{"x": 0.65, "y": 0.5}],
                                "negative_caption": "silver long hair, cat ears",
                            },
                        ],
                    },
                    ensure_ascii=False,
                ),
                # 2. In-person selfie -> solo selfie without user_persona or companions
                "1girl, solo, selfie, looking at viewer, holding phone, silver long hair, amber eyes, cat ears, cozy living room",
                # 3. Phone scene -> solo_scene with NO same-room companions
                json.dumps(
                    {
                        "framing_mode": "solo_scene",
                        "prompt": "1girl, solo, silver long hair, amber eyes, reading book by window",
                        "char_captions": [],
                    },
                    ensure_ascii=False,
                ),
            ]
        )

        in_person_msg = await timeline_service.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a", "char_b"],
            content="凑近轻轻亲了你一下，苏晴在旁边假装没看见。",
        )
        phone_msg = await timeline_service.append_message(
            channel="phone",
            room_key="phone:dm:char_a",
            room_id=None,
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="手机发消息告诉你我在窗边看书。",
        )

        holder.update(
            {
                "db": db,
                "llm_client": llm_client,
                "in_person_msg_id": int(in_person_msg["id"]),
                "phone_msg_id": int(phone_msg["id"]),
            }
        )

        app.state.container = AppContainer(
            settings=cfg,
            db=db,
            secrets=secrets,
            auth_service=auth_service,
            llm_client=llm_client,
            timeline_service=timeline_service,
            ws_hub=ws_hub,
            image_gen_service=image_gen_service,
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
    app.include_router(chat_api.router)
    app.include_router(image_gen_api.router)

    with TestClient(app) as client:
        headers = _login(client)
        llm_client: StubLLMClient = holder["llm_client"]

        # Enable nai_native V5 channel via real REST API
        cfg_resp = client.put(
            "/api/image-gen/config",
            json={
                "enabled": True,
                "active_backend": "nai_native",
                "nai_native": {
                    "base_url": "https://relay-b.example.com",
                    "api_key": "pst-rest-e2e-key-0006",
                    "model": "nai-diffusion-5-full",
                    "protocol_mode": "native_ai",
                    "proxy_url": "",
                    "enable_char_reference": True,
                    "char_reference_strength": 0.85,
                    "char_reference_fidelity": 0.6,
                },
            },
            headers=headers,
        )
        assert cfg_resp.status_code == 200, cfg_resp.text

        # 1. In-person scene via REST -> passes same-room enabled companion char_b, injects user_persona, sends V5 wire payload
        resp_scene = client.post(
            f"/api/chat/messages/{holder['in_person_msg_id']}/generate-image",
            json={"mode": "scene"},
            headers=headers,
        )
        assert resp_scene.status_code == 200, resp_scene.text
        scene_body = resp_scene.json()
        assert scene_body["ok"] is True
        assert scene_body["mode"] == "scene"
        assert "1.2::kissing::" in scene_body["final_prompt"]
        assert "solo" not in _extract_tag_keys(scene_body["final_prompt"])
        assert "selfie" not in _extract_tag_keys(scene_body["final_prompt"])

        scene_call = llm_client.complete_calls[0]
        assert scene_call["manifest"]["companion_char_ids"] == ["char_b"]
        scene_user_prompt = scene_call["messages"][0]["content"]
        assert "## 主角（对话中的「你」）" in scene_user_prompt
        assert "- 称呼：林阳" in scene_user_prompt
        assert "## 同框同伴信息" in scene_user_prompt
        assert "苏晴" in scene_user_prompt
        assert "停用角色" not in scene_user_prompt
        assert "异房角色" not in scene_user_prompt

        wire_scene = recorded_wire[0]["parameters"]
        assert wire_scene["director_reference_strength_values"] == [0.6]
        assert wire_scene["director_reference_secondary_strength_values"] == [0]
        assert all(type(v) is int for v in wire_scene["director_reference_secondary_strength_values"])
        assert wire_scene["director_reference_information_extracted"] == [1]
        assert all(type(v) is int for v in wire_scene["director_reference_information_extracted"])
        assert len(wire_scene["v4_prompt"]["caption"]["char_captions"]) == 2
        assert len(wire_scene["v4_negative_prompt"]["caption"]["char_captions"]) == 2
        assert wire_scene["v4_prompt"]["use_coords"] is True
        assert wire_scene["v4_prompt"]["use_order"] is True

        # Verify persisted generated_images.params_json in real SQLite after REST call
        asset_scene_id = scene_body["attachment"]["asset_id"]
        with sqlite3.connect(cfg.db_path) as sconn:
            row = sconn.execute(
                "SELECT params_json FROM generated_images WHERE id = ?",
                (asset_scene_id,),
            ).fetchone()
        assert row is not None
        persisted_params = json.loads(row[0])
        assert persisted_params["scene_framing_mode"] == "two_person"
        assert persisted_params["char_reference_strength"] == 0.6
        assert persisted_params["char_captions_count"] == 2

        # 2. In-person selfie via REST -> NO companions, NO user_persona block, default strength 0.85 recovered
        resp_selfie = client.post(
            f"/api/chat/messages/{holder['in_person_msg_id']}/generate-image",
            json={"mode": "selfie"},
            headers=headers,
        )
        assert resp_selfie.status_code == 200, resp_selfie.text
        selfie_call = llm_client.complete_calls[1]
        assert selfie_call["manifest"]["companion_char_ids"] == []
        selfie_user_prompt = selfie_call["messages"][0]["content"]
        assert "## 主角（对话中的「你」）" not in selfie_user_prompt
        assert "## 同框同伴信息" not in selfie_user_prompt
        assert recorded_wire[1]["parameters"]["director_reference_strength_values"] == [0.85]

        # 3. Phone channel scene via REST -> NO same-room companions looked up
        resp_phone = client.post(
            f"/api/chat/messages/{holder['phone_msg_id']}/generate-image",
            json={"mode": "scene"},
            headers=headers,
        )
        assert resp_phone.status_code == 200, resp_phone.text
        phone_call = llm_client.complete_calls[2]
        assert phone_call["manifest"]["companion_char_ids"] == []
        assert "## 同框同伴信息" not in phone_call["messages"][0]["content"]
