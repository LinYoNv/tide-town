"""Regression tests for phone casual typing mode (config, migrations, PromptComposer & API).

Covers:
1. `channel="phone"` + `phone_casual_mode=True` (default):
   - Byte-for-byte & SHA-256 identical `static_prefix` vs `in_person` (KV-Cache invariant)
   - `<live_state>` suppresses character-card bracket actions/inner thoughts, discourages essays &
     habitual polite trailing questions, documents `|||` multi-bubble splitting (<=3 bubbles,
     forbidden inside `<voice>`), and removes `"与你这头环境的描写"`
   - `manifest["phone_casual_mode"] is True`
2. `channel="phone"` + `phone_casual_mode=False` (bool and stringified legacy `"false"`):
   - Restores legacy phone RP prompt copy (`"与你这头环境的描写"`), omits pause-brackets & `|||`
   - `static_prefix` remains byte-identical; `manifest["phone_casual_mode"] is False`
3. `channel="in_person"` (even when `phone_casual_mode=True`):
   - Preserves face-to-face RP untouched (no pause-brackets, no `|||`); `manifest["phone_casual_mode"] is False`
4. Transit (`dressing` cross-room / same-room & `walking`) phone prompt wording under both modes
5. Tight `live_state` `max_chars` budget reservation (with & without `voice_directive`) and
   `<system_note>` fallback when `live_state` slot is disabled (`enabled=0`)
6. Fresh migration defaults (`phone_casual_mode=True`, `phone_debounce_ms=2200`) & legacy DB
   `INSERT OR IGNORE` non-overwrite guarantee
7. Real FastAPI `GET/PUT /api/system/config` read/write, strict boolean validation, atomic rollback,
   and legacy missing/stringified row fallback
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import pytest

try:
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse

    _HAS_FASTAPI = True
except ImportError:  # pragma: no cover - local runs without fastapi still execute core tests
    FastAPI = None  # type: ignore[assignment,misc]
    Request = None  # type: ignore[assignment,misc]
    JSONResponse = None  # type: ignore[assignment,misc]
    _HAS_FASTAPI = False

from app.config import APP_VERSION, AppError, Settings
from app.db.crypto import SecretManager
from app.db.database import Database, utc_now_iso
from app.db.migrations import DEFAULT_SYSTEM_CONFIG, run_migrations
from app.prompt.composer import PHONE_CASUAL_MODE_DIRECTIVE, PromptComposer
from app.prompt.templates import AETHER_LIVE_BLOCK_RE, split_system_like_aether_8320

SH_TZ = ZoneInfo("Asia/Shanghai")
TEST_PASSWORD = "PhoneCasualTestPassword!2026"


class _StubTransitService:
    """Minimal transit double returning a configurable active transit dict for a character."""

    def __init__(self, transit_by_char: dict[str, dict[str, Any]] | None = None) -> None:
        self._transit_by_char = dict(transit_by_char or {})

    def get_transit(self, character_id: str) -> dict[str, Any] | None:
        return self._transit_by_char.get(character_id)

    def get_characters_heading_to(self, _room_id: str) -> list[str]:
        return []


async def _init_world_db(tmp_path: Path) -> tuple[Database, Settings]:
    settings = Settings(
        data_dir=tmp_path / "data",
        admin_password=TEST_PASSWORD,
        cookie_secure=False,
    )
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    await run_migrations(db)

    now = utc_now_iso()
    await db.set_config("system_timezone", "Asia/Shanghai")
    await db.set_config("user_persona", {"name": "林阳", "description": "住在海边小镇的自由插画师。"})
    await db.set_config("user_room_id", "home_living")

    persona_with_st_brackets = (
        "  你是苏小满，性格直爽爱吐槽，和{{user}}住在同一个屋檐下。\n"
        "【扮演规范】每次回复都必须带上（动作描写）和【内心想法】，保持生动画面感。"
    )
    async with db.write_transaction() as conn:
        await conn.execute(
            """
            INSERT OR IGNORE INTO characters
              (id, name, aliases_json, short_bio, persona_text, sort_order, enabled, created_at, updated_at)
            VALUES
              ('char_a', '苏小满', '["小满"]', '直爽室友', ?, 0, 1, ?, ?)
            """,
            (persona_with_st_brackets, now, now),
        )
        await conn.execute(
            """
            INSERT OR IGNORE INTO character_states
              (character_id, room_id, activity_text, mood_updated_at, updated_at)
            VALUES
              ('char_a', 'home_char_a_bedroom', '在卧室听歌', ?, ?)
            """,
            (now, now),
        )
    return db, settings


def _extract_static_and_live(system_prompt: str) -> tuple[str, str]:
    static_prefix, live_blocks = split_system_like_aether_8320(system_prompt)
    live_state = next(b for b in live_blocks if b.startswith("<live_state>"))
    assert "\n\n" not in live_state
    assert AETHER_LIVE_BLOCK_RE.match(live_state)
    return static_prefix, live_state


# ===========================================================================
# 1. Phone casual mode ON vs OFF vs in_person + KV-Cache static_prefix invariant
# ===========================================================================


@pytest.mark.asyncio
async def test_phone_casual_mode_enabled_prompt_and_kv_cache_invariant(tmp_path: Path) -> None:
    """Phone channel with phone_casual_mode=True injects casual typing override in <live_state>
    while preserving byte-identical static_prefix with in_person.
    """
    db, settings = await _init_world_db(tmp_path)
    try:
        composer = PromptComposer(db, settings)
        now_utc = datetime(2026, 6, 10, 21, 15, tzinfo=SH_TZ).astimezone(timezone.utc)

        # Default config after fresh migration must enable phone_casual_mode
        assert await db.get_config("phone_casual_mode") is True

        phone_composed = await composer.build(
            character_id="char_a",
            channel="phone",
            room_key="phone:dm:char_a",
            now_utc=now_utc,
        )
        in_person_composed = await composer.build(
            character_id="char_a",
            channel="in_person",
            room_id="home_char_a_bedroom",
            now_utc=now_utc,
        )

        phone_static, phone_live = _extract_static_and_live(phone_composed.system_prompt)
        in_person_static, in_person_live = _extract_static_and_live(in_person_composed.system_prompt)

        # KV-Cache iron law: static_prefix must be 100% byte-identical across phone and in_person!
        assert phone_static == in_person_static
        assert (
            hashlib.sha256(phone_static.encode("utf-8")).hexdigest()
            == hashlib.sha256(in_person_static.encode("utf-8")).hexdigest()
        )
        assert "手机/QQ真人打字模式" not in phone_static
        assert "|||" not in phone_static
        assert "暂停角色卡" not in phone_static

        # Manifest flag
        assert phone_composed.manifest["phone_casual_mode"] is True
        assert in_person_composed.manifest["phone_casual_mode"] is False

        # Phone <live_state> checks when phone_casual_mode=True
        assert "正在通过手机发消息联系（勿描写跨房间直接肢体接触）。" in phone_live
        assert "与你这头环境的描写" not in phone_live
        assert PHONE_CASUAL_MODE_DIRECTIVE in phone_live
        assert "暂停角色卡中要求附带的（动作）、*动作*、【心理】" in phone_live
        assert "礼貌反问" in phone_live
        assert "小作文" in phone_live
        assert "|||" in phone_live
        assert "最多 3 条" in phone_live
        assert "<voice>" in phone_live

        # in_person <live_state> and full prompt must NEVER inject casual override or |||
        assert PHONE_CASUAL_MODE_DIRECTIVE not in in_person_live
        assert "手机/QQ真人打字模式" not in in_person_composed.system_prompt
        assert "暂停角色卡" not in in_person_composed.system_prompt
        assert "|||" not in in_person_composed.system_prompt
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_phone_casual_mode_disabled_preserves_legacy_rp_and_kv_cache(tmp_path: Path) -> None:
    """Setting phone_casual_mode=False (or legacy stringified 'false') restores traditional phone RP
    wording, omits pause-brackets & |||, and preserves byte-identical static_prefix.
    """
    db, settings = await _init_world_db(tmp_path)
    try:
        composer = PromptComposer(db, settings)
        now_utc = datetime(2026, 6, 10, 21, 15, tzinfo=SH_TZ).astimezone(timezone.utc)

        on_composed = await composer.build(
            character_id="char_a",
            channel="phone",
            room_key="phone:dm:char_a",
            now_utc=now_utc,
        )
        on_static, _ = _extract_static_and_live(on_composed.system_prompt)

        for disabled_value in (False, "false", "0"):
            await db.set_config("phone_casual_mode", disabled_value)
            off_composed = await composer.build(
                character_id="char_a",
                channel="phone",
                room_key="phone:dm:char_a",
                now_utc=now_utc,
            )
            off_static, off_live = _extract_static_and_live(off_composed.system_prompt)

            assert off_static == on_static
            assert off_composed.manifest["phone_casual_mode"] is False
            assert "请保持自然的文字回复与你这头环境的描写，勿描写跨房间直接肢体接触" in off_live
            assert PHONE_CASUAL_MODE_DIRECTIVE not in off_live
            assert "手机/QQ真人打字模式" not in off_composed.system_prompt
            assert "暂停角色卡" not in off_composed.system_prompt
            assert "|||" not in off_composed.system_prompt
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_phone_casual_mode_transit_dressing_and_walking_branches(tmp_path: Path) -> None:
    """Phone transit branches (dressing cross-room, dressing same-room, walking) cleanly drop
    environment/narrative prompts when phone_casual_mode=True and preserve them when False.
    """
    db, settings = await _init_world_db(tmp_path)
    try:
        now_utc = datetime(2026, 6, 10, 21, 20, tzinfo=SH_TZ).astimezone(timezone.utc)
        base_composer = PromptComposer(db, settings)
        base_static, _ = _extract_static_and_live(
            (
                await base_composer.build(
                    character_id="char_a",
                    channel="in_person",
                    room_id="home_char_a_bedroom",
                    now_utc=now_utc,
                )
            ).system_prompt
        )

        # 1. Dressing cross-room
        dressing_transit = {
            "phase": "dressing",
            "dress_label": "整理衣衫",
            "from_place_id": "home",
            "from_place_name": "主角的家",
            "from_room_id": "home_char_a_bedroom",
            "from_room_name": "角色A的卧室",
            "to_place_id": "cafe",
            "to_place_name": "海风咖啡馆",
            "to_room_id": "cafe_bar",
            "to_room_name": "吧台座位",
        }
        composer_dressing = PromptComposer(
            db,
            settings,
            transit_service=_StubTransitService({"char_a": dressing_transit}),
        )

        await db.set_config("phone_casual_mode", True)
        dress_on_static, dress_on_live = _extract_static_and_live(
            (
                await composer_dressing.build(
                    character_id="char_a",
                    channel="phone",
                    room_key="phone:dm:char_a",
                    now_utc=now_utc,
                )
            ).system_prompt
        )
        assert dress_on_static == base_static
        assert "正在通过手机发消息联系（勿描写跨房间直接肢体接触）。" in dress_on_live
        assert "与你这头环境的描写" not in dress_on_live
        assert PHONE_CASUAL_MODE_DIRECTIVE in dress_on_live

        await db.set_config("phone_casual_mode", False)
        _, dress_off_live = _extract_static_and_live(
            (
                await composer_dressing.build(
                    character_id="char_a",
                    channel="phone",
                    room_key="phone:dm:char_a",
                    now_utc=now_utc,
                )
            ).system_prompt
        )
        assert "与你这头环境的描写" in dress_off_live
        assert "|||" not in dress_off_live

        # 2. Dressing same-room
        await db.set_config("user_room_id", "home_char_a_bedroom")
        await db.set_config("phone_casual_mode", True)
        _, same_room_on_live = _extract_static_and_live(
            (
                await composer_dressing.build(
                    character_id="char_a",
                    channel="phone",
                    room_key="phone:dm:char_a",
                    now_utc=now_utc,
                )
            ).system_prompt
        )
        assert "同一房间，你们通过手机发消息联系。" in same_room_on_live
        assert "与你这头环境的描写" not in same_room_on_live
        assert PHONE_CASUAL_MODE_DIRECTIVE in same_room_on_live

        # 3. Walking transit
        await db.set_config("user_room_id", "home_living")
        walking_transit = {
            **dressing_transit,
            "phase": "walking",
        }
        composer_walking = PromptComposer(
            db,
            settings,
            transit_service=_StubTransitService({"char_a": walking_transit}),
        )
        await db.set_config("phone_casual_mode", True)
        walk_on_static, walk_on_live = _extract_static_and_live(
            (
                await composer_walking.build(
                    character_id="char_a",
                    channel="phone",
                    room_key="phone:dm:char_a",
                    now_utc=now_utc,
                )
            ).system_prompt
        )
        assert walk_on_static == base_static
        assert "正在通过手机发消息联系（勿描写跨房间直接肢体接触）。" in walk_on_live
        assert "步行途中的状态" not in walk_on_live
        assert PHONE_CASUAL_MODE_DIRECTIVE in walk_on_live

        await db.set_config("phone_casual_mode", False)
        _, walk_off_live = _extract_static_and_live(
            (
                await composer_walking.build(
                    character_id="char_a",
                    channel="phone",
                    room_key="phone:dm:char_a",
                    now_utc=now_utc,
                )
            ).system_prompt
        )
        assert "步行途中的状态" in walk_off_live
        assert "|||" not in walk_off_live
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_phone_casual_directive_reserved_under_tight_live_state_max_chars(tmp_path: Path) -> None:
    """Long room descriptions + small live_state max_chars truncate base body while preserving
    PHONE_CASUAL_MODE_DIRECTIVE (and optional voice_directive) 100% intact & static_prefix unchanged.
    """
    db, settings = await _init_world_db(tmp_path)
    try:
        long_room_desc = "窗边摆着原木书桌与满满一排画册和手办，" * 60  # > 1000 chars
        await db.execute_write(
            "UPDATE rooms SET description = ? WHERE id = 'home_char_a_bedroom'",
            (long_room_desc,),
        )
        await db.execute_write(
            "UPDATE prompt_slots SET max_chars = 420 WHERE slot_key = 'live_state'"
        )
        composer = PromptComposer(db, settings)
        now_utc = datetime(2026, 6, 10, 21, 30, tzinfo=SH_TZ).astimezone(timezone.utc)

        in_person_composed = await composer.build(
            character_id="char_a",
            channel="in_person",
            room_id="home_char_a_bedroom",
            now_utc=now_utc,
        )
        in_person_static, _ = _extract_static_and_live(in_person_composed.system_prompt)

        # Case A: tight max_chars=420 with long room description -> base truncated, directive intact
        phone_composed = await composer.build(
            character_id="char_a",
            channel="phone",
            room_key="phone:dm:char_a",
            now_utc=now_utc,
        )
        phone_static, phone_live = _extract_static_and_live(phone_composed.system_prompt)
        assert phone_static == in_person_static
        assert phone_composed.manifest["phone_casual_mode"] is True
        live_slot_meta = next(
            s for s in phone_composed.manifest["slots"] if s["slot_key"] == "live_state"
        )
        assert live_slot_meta["truncated"] is True
        assert any(
            d.get("source") == "live_state" and d.get("reason") == "slot_max_chars_exceeded"
            for d in phone_composed.manifest["dropped_items"]
        )
        assert PHONE_CASUAL_MODE_DIRECTIVE in phone_live
        assert "暂停角色卡中要求附带的（动作）、*动作*、【心理】" in phone_live
        assert "|||" in phone_live
        assert "最多 3 条" in phone_live

        # Case B: both phone casual directive and voice_directive active under tight max_chars
        voice_hint = "语音指令：用户明确要求发送语音。本轮必须在回复中使用 <voice>口语台词</voice>。"
        phone_with_voice = await composer.build(
            character_id="char_a",
            channel="phone",
            room_key="phone:dm:char_a",
            now_utc=now_utc,
            voice_directive=voice_hint,
        )
        pv_static, pv_live = _extract_static_and_live(phone_with_voice.system_prompt)
        assert pv_static == in_person_static
        assert PHONE_CASUAL_MODE_DIRECTIVE in pv_live
        assert voice_hint in pv_live

        # Case C: ultra-tight max_chars smaller than directive itself -> directive still completely intact
        await db.execute_write(
            "UPDATE prompt_slots SET max_chars = 160 WHERE slot_key = 'live_state'"
        )
        ultra_tight = await composer.build(
            character_id="char_a",
            channel="phone",
            room_key="phone:dm:char_a",
            now_utc=now_utc,
        )
        ut_static, ut_live = _extract_static_and_live(ultra_tight.system_prompt)
        assert ut_static == in_person_static
        assert PHONE_CASUAL_MODE_DIRECTIVE in ut_live
        assert "|||" in ut_live
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_phone_casual_directive_fallback_when_live_state_slot_disabled(tmp_path: Path) -> None:
    """When prompt_slots.live_state is disabled (enabled=0), phone_casual_mode=True injects
    PHONE_CASUAL_MODE_DIRECTIVE via a dynamic <system_note> fallback without touching static_prefix.
    """
    db, settings = await _init_world_db(tmp_path)
    try:
        await db.execute_write(
            "UPDATE prompt_slots SET enabled = 0 WHERE slot_key = 'live_state'"
        )
        composer = PromptComposer(db, settings)
        now_utc = datetime(2026, 6, 10, 21, 35, tzinfo=SH_TZ).astimezone(timezone.utc)

        phone_on = await composer.build(
            character_id="char_a",
            channel="phone",
            room_key="phone:dm:char_a",
            now_utc=now_utc,
        )
        in_person = await composer.build(
            character_id="char_a",
            channel="in_person",
            room_id="home_char_a_bedroom",
            now_utc=now_utc,
        )

        phone_static, phone_live_blocks = split_system_like_aether_8320(phone_on.system_prompt)
        in_person_static, in_person_live_blocks = split_system_like_aether_8320(in_person.system_prompt)

        # KV-Cache invariant holds even when live_state is disabled
        assert phone_static == in_person_static
        assert (
            hashlib.sha256(phone_static.encode("utf-8")).hexdigest()
            == hashlib.sha256(in_person_static.encode("utf-8")).hexdigest()
        )
        assert "|||" not in phone_static
        assert "手机/QQ真人打字模式" not in phone_static

        # No <live_state> emitted; fallback <system_note> carries full directive
        assert not any(b.startswith("<live_state>") for b in phone_live_blocks)
        fallback_notes = [b for b in phone_live_blocks if b.startswith("<system_note>")]
        assert len(fallback_notes) == 1
        assert "\n\n" not in fallback_notes[0]
        assert AETHER_LIVE_BLOCK_RE.match(fallback_notes[0])
        assert PHONE_CASUAL_MODE_DIRECTIVE in fallback_notes[0]
        assert phone_on.manifest["phone_casual_mode"] is True

        # Both phone_casual_mode and voice_directive fallback cleanly together
        voice_hint = "语音提示：本轮仅用纯文字回复，不要使用 <voice> 标签。"
        phone_on_voice = await composer.build(
            character_id="char_a",
            channel="phone",
            room_key="phone:dm:char_a",
            now_utc=now_utc,
            voice_directive=voice_hint,
        )
        pv_static, pv_live_blocks = split_system_like_aether_8320(phone_on_voice.system_prompt)
        assert pv_static == in_person_static
        pv_notes = [b for b in pv_live_blocks if b.startswith("<system_note>")]
        assert any(PHONE_CASUAL_MODE_DIRECTIVE in b for b in pv_notes)
        assert any(voice_hint in b for b in pv_notes)

        # in_person must NOT emit fallback even with phone_casual_mode=True
        assert in_person.manifest["phone_casual_mode"] is False
        assert not any(PHONE_CASUAL_MODE_DIRECTIVE in b for b in in_person_live_blocks)
        assert "|||" not in in_person.system_prompt

        # phone + phone_casual_mode=False must NOT emit fallback either
        await db.set_config("phone_casual_mode", False)
        phone_off = await composer.build(
            character_id="char_a",
            channel="phone",
            room_key="phone:dm:char_a",
            now_utc=now_utc,
        )
        phone_off_static, phone_off_live_blocks = split_system_like_aether_8320(phone_off.system_prompt)
        assert phone_off_static == in_person_static
        assert phone_off.manifest["phone_casual_mode"] is False
        assert not any(PHONE_CASUAL_MODE_DIRECTIVE in b for b in phone_off_live_blocks)
        assert "|||" not in phone_off.system_prompt
    finally:
        await db.close()


# ===========================================================================
# 2. Migrations default config & legacy DB non-overwrite guarantee
# ===========================================================================


@pytest.mark.asyncio
async def test_migrations_defaults_and_legacy_non_overwrite(tmp_path: Path) -> None:
    """Fresh DB gets phone_casual_mode=True and phone_debounce_ms=2200; re-running migrations on an
    existing DB preserves user-customized phone_debounce_ms / phone_casual_mode via INSERT OR IGNORE.
    """
    assert DEFAULT_SYSTEM_CONFIG["phone_casual_mode"] is True
    assert DEFAULT_SYSTEM_CONFIG["phone_debounce_ms"] == 2200

    settings = Settings(data_dir=tmp_path / "mig_data", admin_password=TEST_PASSWORD, cookie_secure=False)
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    try:
        await run_migrations(db)
        assert await db.get_config("phone_casual_mode") is True
        assert await db.get_config("phone_debounce_ms") == 2200

        # Simulate legacy DB: custom phone_debounce_ms=1800 and missing phone_casual_mode
        await db.set_config("phone_debounce_ms", 1800)
        await db.execute_write("DELETE FROM system_config WHERE key = 'phone_casual_mode'")
        await run_migrations(db)

        assert await db.get_config("phone_debounce_ms") == 1800
        assert await db.get_config("phone_casual_mode") is True

        # Simulate user explicitly disabling phone_casual_mode and customising debounce
        await db.set_config("phone_casual_mode", False)
        await db.set_config("phone_debounce_ms", 3100)
        await run_migrations(db)

        assert await db.get_config("phone_casual_mode") is False
        assert await db.get_config("phone_debounce_ms") == 3100
    finally:
        await db.close()


# ===========================================================================
# 3. Real FastAPI GET/PUT /api/system/config E2E validation
# ===========================================================================


@pytest.mark.skipif(not _HAS_FASTAPI, reason="fastapi not installed in local environment")
@pytest.mark.asyncio
async def test_system_config_api_phone_casual_mode_read_write_and_validation(tmp_path: Path) -> None:
    """GET/PUT /api/system/config exposes phone_casual_mode (default True) & phone_debounce_ms
    (default 2200), enforces strict bool validation, rolls back atomically, and handles legacy rows.
    """
    from app.api.auth import router as auth_router
    from app.api.system import PUBLIC_CONFIG_KEYS, router as system_router
    from app.auth.service import AuthService
    from app.runtime import AppContainer

    settings = Settings(data_dir=tmp_path / "api_data", admin_password=TEST_PASSWORD, cookie_secure=False)
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    await run_migrations(db)

    secrets = SecretManager(settings.secret_path)
    auth_service = AuthService(db, settings)
    container = AppContainer(settings=settings, db=db, secrets=secrets, auth_service=auth_service)

    app = FastAPI(version=APP_VERSION)
    app.state.container = container

    @app.exception_handler(AppError)
    async def handle_app_error(_request: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content=exc.to_dict())

    app.include_router(auth_router)
    app.include_router(system_router)

    try:
        assert "phone_casual_mode" in PUBLIC_CONFIG_KEYS

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
            trust_env=False,
        ) as client:
            login_resp = await client.post(
                "/api/auth/login",
                json={"password": TEST_PASSWORD, "issue_token": True},
            )
            assert login_resp.status_code == 200
            headers = {"Authorization": f"Bearer {login_resp.json()['token']}"}

            # 1. Defaults on fresh DB
            cfg0 = (await client.get("/api/system/config", headers=headers)).json()
            assert cfg0["phone_casual_mode"] is True
            assert cfg0["phone_debounce_ms"] == 2200

            # 2. Valid bool toggles False -> True
            for target_val in (False, True):
                put_resp = await client.put(
                    "/api/system/config",
                    headers=headers,
                    json={"phone_casual_mode": target_val},
                )
                assert put_resp.status_code == 200
                assert put_resp.json()["phone_casual_mode"] is target_val
                get_resp = await client.get("/api/system/config", headers=headers)
                assert get_resp.status_code == 200
                assert get_resp.json()["phone_casual_mode"] is target_val

            # 3. Strict boolean type validation rejects non-bool values
            for bad_val in ("true", "false", 1, 0, None, [], {}):
                bad_resp = await client.put(
                    "/api/system/config",
                    headers=headers,
                    json={"phone_casual_mode": bad_val},
                )
                assert bad_resp.status_code == 400, f"Expected 400 for phone_casual_mode={bad_val!r}"
                assert bad_resp.json()["error"]["code"] == "ERR_INVALID_CONFIG"
            assert await db.get_config("phone_casual_mode") is True

            # 4. Atomic rejection: mixing valid phone_casual_mode with invalid key writes neither
            atomic_resp = await client.put(
                "/api/system/config",
                headers=headers,
                json={"phone_casual_mode": False, "phone_debounce_ms": 999_999},
            )
            assert atomic_resp.status_code == 400
            assert await db.get_config("phone_casual_mode") is True

            # 5. Legacy DB missing-row fallback on GET
            await db.execute_write(
                "DELETE FROM system_config WHERE key IN ('phone_casual_mode', 'phone_debounce_ms')"
            )
            cfg_fb = (await client.get("/api/system/config", headers=headers)).json()
            assert cfg_fb["phone_casual_mode"] is True
            assert cfg_fb["phone_debounce_ms"] == 2200

            # 6. Legacy stringified boolean row normalized safely on GET
            await db.execute_write(
                """
                INSERT INTO system_config (key, value_json, updated_at)
                VALUES ('phone_casual_mode', ?, ?)
                ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at
                """,
                (json.dumps("false"), utc_now_iso()),
            )
            cfg_str = (await client.get("/api/system/config", headers=headers)).json()
            assert cfg_str["phone_casual_mode"] is False
    finally:
        await db.close()
