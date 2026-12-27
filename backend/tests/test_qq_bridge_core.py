"""Unit tests for QQ OneBot v11 bridge core modules (config, protocol, connection)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from app.config import AppError
from app.db.crypto import ENC_PREFIX, SecretManager, mask_secret_tail
from app.db.database import Database
from app.db.migrations import run_migrations
from app.qq_bridge import (
    DEFAULT_QQ_BRIDGE_CONFIG,
    ERR_INVALID_QQ_BRIDGE_CONFIG,
    ERR_INVALID_QQ_TARGET,
    ERR_QQ_API_FAILED,
    ERR_QQ_API_TIMEOUT,
    ERR_QQ_BOT_OFFLINE,
    QQ_BRIDGE_CONFIG_KEY,
    QQ_BRIDGE_RUNTIME_STATE_KEY,
    VALID_MODES,
    InboundRoute,
    MessageIdBridge,
    OneBotConnectionHub,
    OutboundTarget,
    build_image_segments,
    build_record_segments,
    build_text_segments,
    format_character_text,
    load_qq_bridge_config,
    parse_onebot_message,
    parse_single_bot_command,
    resolve_inbound_route,
    resolve_outbound_target,
    rotate_qq_bridge_token,
    save_qq_bridge_config,
    select_primary_group_receiver,
    verify_access_token,
)


async def _make_db_and_secrets(tmp_path: Path) -> tuple[Database, SecretManager]:
    db = Database(tmp_path / "rp_town.db")
    await db.connect()
    await run_migrations(db)
    secrets = SecretManager(tmp_path / "app.secret")
    return db, secrets


class FakeWebSocket:
    """In-memory fake WebSocket supporting controlled OneBot echo responses and close tracking."""

    def __init__(
        self,
        *,
        on_send: Any = None,
        fail_send: Exception | None = None,
    ) -> None:
        self.sent: list[dict[str, Any]] = []
        self.closed = False
        self.close_count = 0
        self.close_args: tuple[int, str] | None = None
        self._on_send = on_send
        self._fail_send = fail_send

    async def send_json(self, data: dict[str, Any]) -> None:
        if self._fail_send is not None:
            raise self._fail_send
        self.sent.append(data)
        if self._on_send is not None:
            res = self._on_send(data)
            if asyncio.iscoroutine(res):
                await res

    async def close(self, code: int = 1000, reason: str = "") -> None:
        self.closed = True
        self.close_count += 1
        self.close_args = (code, reason)


# ---------------------------------------------------------------------------
# 1. Config persistence, encryption, rotation, and fail-closed token verification
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_config_defaults_and_token_encryption_lifecycle(tmp_path: Path) -> None:
    db, secrets = await _make_db_and_secrets(tmp_path)
    try:
        # Verify default export completeness
        assert VALID_MODES == frozenset({"single_bot", "multi_bot"})
        expected_default_keys = {
            "enabled",
            "mode",
            "owner_qq_ids",
            "access_token_enc",
            "single_bot_qq",
            "single_dm_group_map",
            "single_group_id",
            "single_default_char_id",
            "single_allow_private_switch",
            "multi_bot_accounts",
            "multi_group_id",
            "multi_fallback_bot_qq",
            "receive_images",
            "send_images",
            "send_voice",
            "suppress_ntfy_on_delivered",
            "bypass_same_room_guard",
            "require_at_in_group",
            "prefix_in_group",
            "prefix_in_dm",
        }
        assert set(DEFAULT_QQ_BRIDGE_CONFIG.keys()) == expected_default_keys

        # Initial load returns sanitized defaults without access_token_enc
        cfg0 = await load_qq_bridge_config(db, secrets)
        assert cfg0["enabled"] is False
        assert cfg0["mode"] == "single_bot"
        assert cfg0["owner_qq_ids"] == []
        assert cfg0["has_access_token"] is False
        assert cfg0["access_token_hint"] is None
        assert "access_token_enc" not in cfg0
        assert "_access_token_plaintext" not in cfg0

        # Save settings + plaintext access_token -> stored encrypted as enc:v1:
        raw_secret = "qqb_synthetic_secret_token_9876"
        saved = await save_qq_bridge_config(
            db,
            secrets,
            {
                "enabled": True,
                "owner_qq_ids": ["10001", "10002", "10001"],  # duplicate removed preserving order
                "single_bot_qq": "20001",
                "single_group_id": "90001",
                "single_dm_group_map": {"char_a": "90002", "char_b": ""},
                "single_default_char_id": "char_a",
                "access_token": raw_secret,
            },
        )
        assert saved["enabled"] is True
        assert saved["owner_qq_ids"] == ["10001", "10002"]
        assert saved["single_dm_group_map"] == {"char_a": "90002"}
        assert saved["has_access_token"] is True
        assert saved["access_token_hint"] == mask_secret_tail(raw_secret)
        assert "access_token_enc" not in saved
        assert "_access_token_plaintext" not in saved

        # Verify raw DB payload encrypts token and never stores plaintext
        raw_db = await db.get_config(QQ_BRIDGE_CONFIG_KEY)
        assert isinstance(raw_db, dict)
        assert "access_token" not in raw_db
        assert str(raw_db["access_token_enc"]).startswith(ENC_PREFIX)
        assert raw_secret not in str(raw_db["access_token_enc"])

        # Subsequent partial update without access_token preserves encrypted token
        saved2 = await save_qq_bridge_config(db, secrets, {"prefix_in_dm": True})
        assert saved2["prefix_in_dm"] is True
        assert saved2["has_access_token"] is True
        loaded_with_pt = await load_qq_bridge_config(db, secrets, include_decrypted_token=True)
        assert loaded_with_pt["_access_token_plaintext"] == raw_secret
        assert "access_token_enc" not in loaded_with_pt

        # Rotate generates qqb_* token, encrypts in DB, preserves other config fields
        rotated = await rotate_qq_bridge_token(db, secrets)
        new_token = rotated["access_token"]
        assert new_token.startswith("qqb_")
        assert len(new_token) >= 24
        assert new_token != raw_secret
        assert rotated["has_access_token"] is True
        assert rotated["access_token_hint"] == mask_secret_tail(new_token)

        after_rotate = await load_qq_bridge_config(db, secrets, include_decrypted_token=True)
        assert after_rotate["_access_token_plaintext"] == new_token
        assert after_rotate["owner_qq_ids"] == ["10001", "10002"]
        assert after_rotate["single_group_id"] == "90001"

        # Clear token via clear_access_token=True
        cleared = await save_qq_bridge_config(db, secrets, {"clear_access_token": True})
        assert cleared["has_access_token"] is False
        assert cleared["access_token_hint"] is None
        after_clear = await load_qq_bridge_config(db, secrets, include_decrypted_token=True)
        assert after_clear["_access_token_plaintext"] is None

        # Set and clear via empty access_token=""
        await save_qq_bridge_config(db, secrets, {"access_token": "qqb_temp_token_4321"})
        cleared2 = await save_qq_bridge_config(db, secrets, {"access_token": ""})
        assert cleared2["has_access_token"] is False
        assert cleared2["access_token_hint"] is None

        # Corrupted ciphertext fails closed (plaintext=None, hint="****")
        corrupted_db = await db.get_config(QQ_BRIDGE_CONFIG_KEY)
        corrupted_db["access_token_enc"] = f"{ENC_PREFIX}corrupted_ciphertext"
        await db.set_config(QQ_BRIDGE_CONFIG_KEY, corrupted_db)
        loaded_corrupt = await load_qq_bridge_config(db, secrets, include_decrypted_token=True)
        assert loaded_corrupt["has_access_token"] is True
        assert loaded_corrupt["access_token_hint"] == "****"
        assert loaded_corrupt["_access_token_plaintext"] is None
        assert verify_access_token(loaded_corrupt["_access_token_plaintext"], "anything") is False
    finally:
        await db.close()


def test_verify_access_token_fail_closed() -> None:
    assert verify_access_token("qqb_valid_token_123", "qqb_valid_token_123") is True
    # Fail-closed on None, empty, whitespace, wrong value, or padded value
    assert verify_access_token(None, None) is False
    assert verify_access_token(None, "qqb_valid_token_123") is False
    assert verify_access_token("qqb_valid_token_123", None) is False
    assert verify_access_token("", "") is False
    assert verify_access_token("   ", "   ") is False
    assert verify_access_token("qqb_valid_token_123", "") is False
    assert verify_access_token("qqb_valid_token_123", "qqb_wrong_token") is False
    assert verify_access_token("qqb_valid_token_123", "qqb_valid_token_123 ") is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_updates",
    [
        {"mode": "hybrid"},
        {"owner_qq_ids": ["012345"]},  # leading zero
        {"owner_qq_ids": ["1234"]},  # too short (<5)
        {"owner_qq_ids": ["1234567890123456"]},  # too long (>15)
        {"owner_qq_ids": ["abc12345"]},  # non-digits
        {"owner_qq_ids": [""]},  # empty element
        {"owner_qq_ids": ["١٢٣٤٥"]},  # non-ASCII Unicode digits
        {"owner_qq_ids": [True]},  # bool must not be coerced as int
        {"single_bot_qq": "09999"},
        {"single_group_id": "123"},
        {"single_dm_group_map": {"char_a": "90001", "char_b": "90001"}},  # duplicate DM group
        {"single_group_id": "90001", "single_dm_group_map": {"char_a": "90001"}},  # DM group == big group
        {
            "multi_bot_accounts": [
                {"character_id": "char_a", "bot_qq": "20001", "enabled": True},
                {"character_id": "char_a", "bot_qq": "20002", "enabled": True},
            ]
        },  # duplicate enabled character_id
        {
            "multi_bot_accounts": [
                {"character_id": "char_a", "bot_qq": "20001", "enabled": True},
                {"character_id": "char_b", "bot_qq": "20001", "enabled": True},
            ]
        },  # duplicate enabled bot_qq
        {
            "multi_bot_accounts": [
                {"character_id": "char_a", "bot_qq": "", "enabled": True},
            ]
        },  # enabled account missing bot_qq
        {
            "multi_bot_accounts": [
                {"character_id": "char_a", "bot_qq": "012345", "enabled": False},
            ]
        },  # invalid non-empty bot_qq even when disabled
        {"multi_group_id": "not_a_group"},
        {"multi_fallback_bot_qq": "00001"},
        {"enabled": "yes"},  # invalid bool string
    ],
)
async def test_config_validation_rejects_invalid_updates(
    tmp_path: Path,
    bad_updates: dict[str, Any],
) -> None:
    db, secrets = await _make_db_and_secrets(tmp_path)
    try:
        with pytest.raises(AppError) as exc_info:
            await save_qq_bridge_config(db, secrets, bad_updates)
        assert exc_info.value.code == ERR_INVALID_QQ_BRIDGE_CONFIG
        assert exc_info.value.status_code == 400
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_config_cross_save_conflict_and_multi_bot_normalization(tmp_path: Path) -> None:
    db, secrets = await _make_db_and_secrets(tmp_path)
    try:
        # Persist single_dm_group_map first
        await save_qq_bridge_config(db, secrets, {"single_dm_group_map": {"char_a": "90002"}})
        # Later setting single_group_id to the same group must fail
        with pytest.raises(AppError) as exc_info:
            await save_qq_bridge_config(db, secrets, {"single_group_id": "90002"})
        assert exc_info.value.code == ERR_INVALID_QQ_BRIDGE_CONFIG

        # Disabled duplicate alongside enabled entry is allowed, and entries are normalized
        saved = await save_qq_bridge_config(
            db,
            secrets,
            {
                "mode": "multi_bot",
                "multi_bot_accounts": [
                    {"character_id": "char_a", "bot_qq": "20001", "enabled": True, "extra": "ignored"},
                    {"character_id": "char_a", "bot_qq": "20009", "enabled": False},
                    {"character_id": "char_b", "bot_qq": "", "enabled": False},
                ],
            },
        )
        assert saved["multi_bot_accounts"] == [
            {"character_id": "char_a", "bot_qq": "20001", "enabled": True},
            {"character_id": "char_a", "bot_qq": "20009", "enabled": False},
            {"character_id": "char_b", "bot_qq": "", "enabled": False},
        ]
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 2. Dual-mode inbound & outbound routing + primary group receiver
# ---------------------------------------------------------------------------


def test_resolve_inbound_route_single_bot_and_whitelist_guards() -> None:
    cfg = {
        **DEFAULT_QQ_BRIDGE_CONFIG,
        "enabled": True,
        "mode": "single_bot",
        "owner_qq_ids": ["10001"],
        "single_bot_qq": "20001",
        "single_group_id": "90001",
        "single_dm_group_map": {"char_a": "90002", "char_b": "90003"},
        "single_default_char_id": "char_b",
    }
    enabled_chars = ["char_a", "char_b"]

    # Non-owner blocked
    assert (
        resolve_inbound_route(
            cfg,
            bot_qq="20001",
            message_type="private",
            user_id="10099",
            group_id=None,
            enabled_char_ids=enabled_chars,
        )
        is None
    )
    # Self-echo blocked even if bot_qq were somehow in owner list
    cfg_self = {**cfg, "owner_qq_ids": ["10001", "20001"]}
    assert (
        resolve_inbound_route(
            cfg_self,
            bot_qq="20001",
            message_type="group",
            user_id="20001",
            group_id="90001",
            enabled_char_ids=enabled_chars,
        )
        is None
    )
    # Wrong single_bot_qq blocked
    assert (
        resolve_inbound_route(
            cfg,
            bot_qq="20002",
            message_type="private",
            user_id="10001",
            group_id=None,
            enabled_char_ids=enabled_chars,
        )
        is None
    )

    # Big group -> phone:group
    route_group = resolve_inbound_route(
        cfg,
        bot_qq="20001",
        message_type="group",
        user_id="10001",
        group_id="90001",
        enabled_char_ids=enabled_chars,
    )
    assert route_group == InboundRoute(
        room_key="phone:group",
        channel="phone",
        visible_char_ids=["char_a", "char_b"],
        kind="group",
        target_char_id=None,
    )

    # Dedicated 2-person DM group -> phone:dm:char_a
    route_dm_group = resolve_inbound_route(
        cfg,
        bot_qq="20001",
        message_type="group",
        user_id="10001",
        group_id="90002",
        enabled_char_ids=enabled_chars,
    )
    assert route_dm_group == InboundRoute(
        room_key="phone:dm:char_a",
        channel="phone",
        visible_char_ids=["char_a"],
        kind="dm",
        target_char_id="char_a",
    )

    # DM group mapped to disabled char -> None
    assert (
        resolve_inbound_route(
            cfg,
            bot_qq="20001",
            message_type="group",
            user_id="10001",
            group_id="90003",
            enabled_char_ids=["char_a"],
        )
        is None
    )

    # Unbound group -> None
    assert (
        resolve_inbound_route(
            cfg,
            bot_qq="20001",
            message_type="group",
            user_id="10001",
            group_id="99999",
            enabled_char_ids=enabled_chars,
        )
        is None
    )

    # Private message priority: active_single_dm_char_id > single_default_char_id > enabled_char_ids[0]
    route_active = resolve_inbound_route(
        cfg,
        bot_qq="20001",
        message_type="private",
        user_id="10001",
        group_id=None,
        enabled_char_ids=enabled_chars,
        active_single_dm_char_id="char_a",
    )
    assert route_active == InboundRoute(
        room_key="phone:dm:char_a",
        channel="phone",
        visible_char_ids=["char_a"],
        kind="dm",
        target_char_id="char_a",
    )

    route_default = resolve_inbound_route(
        cfg,
        bot_qq="20001",
        message_type="private",
        user_id="10001",
        group_id=None,
        enabled_char_ids=enabled_chars,
        active_single_dm_char_id=None,
    )
    assert route_default is not None
    assert route_default.target_char_id == "char_b"

    # When both active & default unset/disabled -> falls back to enabled_char_ids[0]
    cfg_no_default = {**cfg, "single_default_char_id": ""}
    route_fallback = resolve_inbound_route(
        cfg_no_default,
        bot_qq="20001",
        message_type="private",
        user_id="10001",
        group_id=None,
        enabled_char_ids=["char_a", "char_b"],
    )
    assert route_fallback is not None
    assert route_fallback.room_key == "phone:dm:char_a"


def test_resolve_inbound_route_multi_bot_and_primary_receiver() -> None:
    cfg = {
        **DEFAULT_QQ_BRIDGE_CONFIG,
        "enabled": True,
        "mode": "multi_bot",
        "owner_qq_ids": ["10001"],
        "multi_bot_accounts": [
            {"character_id": "char_a", "bot_qq": "20001", "enabled": True},
            {"character_id": "char_b", "bot_qq": "20002", "enabled": True},
            {"character_id": "char_c", "bot_qq": "20003", "enabled": False},
        ],
        "multi_group_id": "90010",
        "multi_fallback_bot_qq": "20099",
    }

    # Private DM to bot 20002 -> phone:dm:char_b
    route_dm = resolve_inbound_route(
        cfg,
        bot_qq="20002",
        message_type="private",
        user_id="10001",
        group_id=None,
        enabled_char_ids=["char_a", "char_b"],
    )
    assert route_dm == InboundRoute(
        room_key="phone:dm:char_b",
        channel="phone",
        visible_char_ids=["char_b"],
        kind="dm",
        target_char_id="char_b",
    )

    # Disabled multi-bot account ignored
    assert (
        resolve_inbound_route(
            cfg,
            bot_qq="20003",
            message_type="private",
            user_id="10001",
            group_id=None,
            enabled_char_ids=["char_a", "char_b", "char_c"],
        )
        is None
    )

    # Shared group matches multi_group_id -> phone:group
    route_grp = resolve_inbound_route(
        cfg,
        bot_qq="20001",
        message_type="group",
        user_id="10001",
        group_id="90010",
        enabled_char_ids=["char_a", "char_b"],
    )
    assert route_grp == InboundRoute(
        room_key="phone:group",
        channel="phone",
        visible_char_ids=["char_a", "char_b"],
        kind="group",
        target_char_id=None,
    )

    # Primary group receiver picks deterministically (first online enabled bot, failing over cleanly)
    assert select_primary_group_receiver(cfg, ["20002", "20001"]) == "20001"
    assert select_primary_group_receiver(cfg, ["20002", "20099"]) == "20002"
    assert select_primary_group_receiver(cfg, ["20099"]) == "20099"
    assert select_primary_group_receiver(cfg, ["20003"]) is None
    assert select_primary_group_receiver(cfg, []) is None


def test_resolve_outbound_target_single_and_multi_bot() -> None:
    single_cfg = {
        **DEFAULT_QQ_BRIDGE_CONFIG,
        "mode": "single_bot",
        "owner_qq_ids": ["10001", "10002"],
        "single_bot_qq": "20001",
        "single_group_id": "90001",
        "single_dm_group_map": {"char_a": "90002"},
        "single_default_char_id": "char_b",
        "prefix_in_group": True,
        "prefix_in_dm": False,
    }

    # Big group -> prefix_in_group=True
    assert resolve_outbound_target(
        single_cfg,
        room_key="phone:group",
        character_id="char_a",
        online_bot_qqs=["20001"],
    ) == OutboundTarget(bot_qq="20001", target_type="group", target_id="90001", add_name_prefix=True)

    # Dedicated DM group for char_a -> sends to group 90002 without prefix
    assert resolve_outbound_target(
        single_cfg,
        room_key="phone:dm:char_a",
        character_id="char_a",
        online_bot_qqs=["20001"],
    ) == OutboundTarget(bot_qq="20001", target_type="group", target_id="90002", add_name_prefix=False)

    # Private DM for default char_b -> no prefix
    assert resolve_outbound_target(
        single_cfg,
        room_key="phone:dm:char_b",
        character_id="char_b",
        online_bot_qqs=["20001"],
    ) == OutboundTarget(bot_qq="20001", target_type="private", target_id="10001", add_name_prefix=False)

    # Private DM for non-default char_c (no dedicated group) -> auto adds prefix so window isn't ambiguous
    assert resolve_outbound_target(
        single_cfg,
        room_key="phone:dm:char_c",
        character_id="char_c",
        online_bot_qqs=["20001"],
        primary_owner_qq="10002",
    ) == OutboundTarget(bot_qq="20001", target_type="private", target_id="10002", add_name_prefix=True)

    # Offline configured single_bot_qq -> None
    assert (
        resolve_outbound_target(
            single_cfg,
            room_key="phone:group",
            character_id="char_a",
            online_bot_qqs=["20002"],
        )
        is None
    )

    # Zero-config single_bot_qq="" picks first online bot seamlessly
    zero_pin_single = {**single_cfg, "single_bot_qq": "", "single_default_char_id": ""}
    assert resolve_outbound_target(
        zero_pin_single,
        room_key="phone:dm:char_b",
        character_id="char_b",
        online_bot_qqs=["20055"],
    ) == OutboundTarget(bot_qq="20055", target_type="private", target_id="10001", add_name_prefix=True)
    assert select_primary_group_receiver(zero_pin_single, ["20055", "20056"]) == "20055"

    # 1B: shared_private_char_count >= 2 forces prefix even for single_default_char_id with prefix_in_dm=False
    assert QQ_BRIDGE_RUNTIME_STATE_KEY == "qq_bridge_runtime_state"
    assert resolve_outbound_target(
        single_cfg,
        room_key="phone:dm:char_b",
        character_id="char_b",
        online_bot_qqs=["20001"],
        shared_private_char_count=2,
    ) == OutboundTarget(bot_qq="20001", target_type="private", target_id="10001", add_name_prefix=True)
    assert resolve_outbound_target(
        single_cfg,
        room_key="phone:dm:char_c",
        character_id="char_c",
        online_bot_qqs=["20001"],
        shared_private_char_count=3,
    ) == OutboundTarget(bot_qq="20001", target_type="private", target_id="10001", add_name_prefix=True)

    # 1B: shared_private_char_count == 1 respects prefix_in_dm (False -> no prefix, True -> prefix)
    assert resolve_outbound_target(
        single_cfg,
        room_key="phone:dm:char_c",
        character_id="char_c",
        online_bot_qqs=["20001"],
        shared_private_char_count=1,
    ) == OutboundTarget(bot_qq="20001", target_type="private", target_id="10001", add_name_prefix=False)
    assert resolve_outbound_target(
        {**single_cfg, "prefix_in_dm": True},
        room_key="phone:dm:char_b",
        character_id="char_b",
        online_bot_qqs=["20001"],
        shared_private_char_count=1,
    ) == OutboundTarget(bot_qq="20001", target_type="private", target_id="10001", add_name_prefix=True)

    # 1B: Dedicated 2-person DM group still respects prefix_in_dm even when >=2 other chars share private window
    assert resolve_outbound_target(
        single_cfg,
        room_key="phone:dm:char_a",
        character_id="char_a",
        online_bot_qqs=["20001"],
        shared_private_char_count=3,
    ) == OutboundTarget(bot_qq="20001", target_type="group", target_id="90002", add_name_prefix=False)
    assert resolve_outbound_target(
        {**single_cfg, "prefix_in_dm": True},
        room_key="phone:dm:char_a",
        character_id="char_a",
        online_bot_qqs=["20001"],
        shared_private_char_count=3,
    ) == OutboundTarget(bot_qq="20001", target_type="group", target_id="90002", add_name_prefix=True)

    # Multi-bot mode
    multi_cfg = {
        **DEFAULT_QQ_BRIDGE_CONFIG,
        "mode": "multi_bot",
        "owner_qq_ids": ["10001"],
        "multi_bot_accounts": [
            {"character_id": "char_a", "bot_qq": "20001", "enabled": True},
            {"character_id": "char_b", "bot_qq": "20002", "enabled": True},
        ],
        "multi_group_id": "90010",
        "multi_fallback_bot_qq": "20099",
        "prefix_in_dm": False,
    }

    # Char A online in group -> speaks as self without prefix
    assert resolve_outbound_target(
        multi_cfg,
        room_key="phone:group",
        character_id="char_a",
        online_bot_qqs=["20001", "20099"],
    ) == OutboundTarget(bot_qq="20001", target_type="group", target_id="90010", add_name_prefix=False)

    # Char A offline, fallback online -> fallback speaks with prefix=True (both group & DM)
    assert resolve_outbound_target(
        multi_cfg,
        room_key="phone:group",
        character_id="char_a",
        online_bot_qqs=["20002", "20099"],
    ) == OutboundTarget(bot_qq="20099", target_type="group", target_id="90010", add_name_prefix=True)

    assert resolve_outbound_target(
        multi_cfg,
        room_key="phone:dm:char_a",
        character_id="char_a",
        online_bot_qqs=["20002", "20099"],
    ) == OutboundTarget(bot_qq="20099", target_type="private", target_id="10001", add_name_prefix=True)

    # Char A offline and fallback offline -> None (must NOT hijack char_b's bot)
    assert (
        resolve_outbound_target(
            multi_cfg,
            room_key="phone:group",
            character_id="char_a",
            online_bot_qqs=["20002"],
        )
        is None
    )

    # Non-phone room_key -> None
    assert (
        resolve_outbound_target(
            multi_cfg,
            room_key="room:home_living",
            character_id="char_a",
            online_bot_qqs=["20001"],
        )
        is None
    )


# ---------------------------------------------------------------------------
# 3. Protocol parsing (OneBot v11 array & CQ string), builders, formatting, commands
# ---------------------------------------------------------------------------


def test_parse_onebot_message_array_and_cq_string() -> None:
    # Array format with reply, at (mapped + self), text, face, and image
    raw_arr = [
        {"type": "reply", "data": {"id": "778899"}},
        {"type": "at", "data": {"qq": "20001"}},
        {"type": "text", "data": {"text": " 你看看这张图"}},
        {"type": "face", "data": {"id": "14"}},
        {
            "type": "image",
            "data": {
                "file": "img_1.png",
                "url": "https://multimedia.nt.qq.com.cn/dl?appid=1407&rkey=abc=1",
            },
        },
    ]
    parsed_arr = parse_onebot_message(
        raw_arr,
        self_id="20001",
        bot_qq_to_char_name={"20001": "角色A"},
    )
    assert parsed_arr.text == "@角色A 你看看这张图[表情]"
    assert parsed_arr.reply_qq_msg_id == "778899"
    assert parsed_arr.at_qq_ids == ["20001"]
    assert parsed_arr.is_at_self is True
    assert parsed_arr.image_urls == ["https://multimedia.nt.qq.com.cn/dl?appid=1407&rkey=abc=1"]
    assert parsed_arr.image_files == ["img_1.png"]
    assert len(parsed_arr.raw_segments) == 5

    # CQ string format with entity escapes (including single-pass &amp;#91; safety!)
    cq_str = (
        "[CQ:reply,id=5566]"
        "[CQ:at,qq=20002] "
        "a &amp; b &#91;ok&#93; &amp;#91;raw&#93; "
        "[CQ:face,id=1]"
        "[CQ:image,file=pic&#44;1.jpg,url=https://multimedia.nt.qq.com.cn/img?a=1&amp;b=2&#44;3]"
    )
    parsed_cq = parse_onebot_message(
        cq_str,
        self_id="20001",
        bot_qq_to_char_name={"20002": "角色B"},
    )
    assert parsed_cq.text == "@角色B a & b [ok] &#91;raw] [表情]"
    assert parsed_cq.reply_qq_msg_id == "5566"
    assert parsed_cq.at_qq_ids == ["20002"]
    assert parsed_cq.is_at_self is False
    assert parsed_cq.image_files == ["pic,1.jpg"]
    assert parsed_cq.image_urls == ["https://multimedia.nt.qq.com.cn/img?a=1&b=2,3"]

    # Pure text preserves user's intentional leading/trailing whitespace & newlines
    pure_text = "  保留前后空格\n  缩进行  "
    assert parse_onebot_message(pure_text).text == pure_text
    assert parse_onebot_message([{"type": "text", "data": {"text": pure_text}}]).text == pure_text

    # Unmapped leading CQ segment removes only the CQ-induced boundary space
    parsed_unmapped = parse_onebot_message(
        "[CQ:reply,id=123][CQ:at,qq=20001] 晚安",
        self_id="20001",
    )
    assert parsed_unmapped.text == "晚安"
    assert parsed_unmapped.is_at_self is True

    # Mapped @ followed by unmapped @ avoids double space before text
    parsed_mixed_at = parse_onebot_message(
        "[CQ:at,qq=20001] [CQ:at,qq=29999] 吃饭了吗",
        self_id="20001",
        bot_qq_to_char_name={"20001": "角色A"},
    )
    assert parsed_mixed_at.text == "@角色A 吃饭了吗"
    assert parsed_mixed_at.at_qq_ids == ["20001", "29999"]
    assert parsed_mixed_at.is_at_self is True

    # Empty / None input handled cleanly without crashing
    assert parse_onebot_message(None).text == ""
    assert parse_onebot_message([]).raw_segments == []


def test_outbound_builders_formatting_and_commands() -> None:
    assert build_text_segments("你好", reply_qq_msg_id="101") == [
        {"type": "reply", "data": {"id": "101"}},
        {"type": "text", "data": {"text": "你好"}},
    ]
    assert build_text_segments("纯文本") == [{"type": "text", "data": {"text": "纯文本"}}]

    img_segs = build_image_segments("base64://QUJD", caption="配图", reply_qq_msg_id="202")
    assert img_segs == [
        {"type": "reply", "data": {"id": "202"}},
        {"type": "image", "data": {"file": "base64://QUJD"}},
        {"type": "text", "data": {"text": "配图"}},
    ]
    assert build_image_segments("data:image/png;base64,QUJD") == [
        {"type": "image", "data": {"file": "base64://QUJD"}},
    ]
    assert build_record_segments("UklGRg==") == [
        {"type": "record", "data": {"file": "base64://UklGRg=="}},
    ]
    with pytest.raises(ValueError):
        build_image_segments("   ")
    with pytest.raises(ValueError):
        build_record_segments("")

    # format_character_text: single line vs multi-line vs tv_share
    assert format_character_text("早安！", character_name="角色A", add_prefix=False) == "早安！"
    assert format_character_text("早安！", character_name="角色A", add_prefix=True) == "【角色A】早安！"
    assert (
        format_character_text("第一行\n第二行", character_name="角色A", add_prefix=True)
        == "【角色A】\n第一行\n第二行"
    )
    shared = format_character_text(
        "刚刷到一个超好看的视频",
        character_name="角色A",
        add_prefix=True,
        tv_share={"title": "海岸日落延时", "bvid": "BV1xx411c7mD"},
    )
    assert shared == (
        "【角色A】\n"
        "刚刷到一个超好看的视频\n"
        "📺 海岸日落延时\n"
        "https://www.bilibili.com/video/BV1xx411c7mD"
    )
    shared_src_url = format_character_text(
        "",
        character_name="角色B",
        add_prefix=False,
        tv_share={"title": "雨声白噪音", "source_url": "https://www.bilibili.com/video/BV1yy411c7mD"},
    )
    assert shared_src_url == "📺 雨声白噪音\nhttps://www.bilibili.com/video/BV1yy411c7mD"

    # Single-bot slash commands
    assert parse_single_bot_command("/列表") == ("list", "")
    assert parse_single_bot_command("/角色") == ("list", "")
    assert parse_single_bot_command("  /LIST  ") == ("list", "")
    assert parse_single_bot_command("/状态") == ("status", "")
    assert parse_single_bot_command("/status") == ("status", "")
    assert parse_single_bot_command("/切 角色A") == ("switch", "角色A")
    assert parse_single_bot_command("/切换 char_b") == ("switch", "char_b")
    assert parse_single_bot_command("/use 角色A 备注") == ("switch", "角色A 备注")
    assert parse_single_bot_command("/切") is None
    assert parse_single_bot_command("/未知指令") is None
    assert parse_single_bot_command("普通聊天 /列表") is None


# ---------------------------------------------------------------------------
# 4. MessageIdBridge & OneBotConnectionHub (call-response, timeout, ordering)
# ---------------------------------------------------------------------------


def test_message_id_bridge_bidirectional_and_bounded_eviction() -> None:
    bridge = MessageIdBridge(max_entries=3)
    bridge.bind("20001", "qq_1", 101)
    bridge.bind("20001", "qq_2", 102)
    bridge.bind("20002", "qq_2", 102)  # same timeline_msg_id on second bot

    assert len(bridge) == 3
    assert bridge.get_timeline_id("20001", "qq_1") == 101
    assert bridge.get_qq_id(102, bot_qq="20001") == "qq_2"
    assert bridge.get_qq_id(102, bot_qq="20002") == "qq_2"
    assert bridge.get_qq_id(102) == "qq_2"

    # Access qq_1 to bump LRU, then add qq_4 -> should evict oldest unaccessed ("20001", "qq_2")
    assert bridge.get_timeline_id("20001", "qq_1") == 101
    bridge.bind("20001", "qq_4", 104)
    assert len(bridge) == 3
    assert bridge.get_timeline_id("20001", "qq_2") is None
    assert bridge.get_qq_id(102, bot_qq="20001") is None
    assert bridge.get_timeline_id("20001", "qq_1") == 101
    assert bridge.get_timeline_id("20001", "qq_4") == 104


def test_message_id_bridge_fallback_any_bot() -> None:
    bridge = MessageIdBridge(max_entries=10)
    # Bot 20002 sends a group message bound only under ("20002", "qq_grp_1")
    bridge.bind("20002", "qq_grp_1", 501)

    # Default strict lookup under primary receiver bot 20001 misses
    assert bridge.get_timeline_id("20001", "qq_grp_1") is None
    # Fallback lookup resolves across bots to 501
    assert bridge.get_timeline_id("20001", "qq_grp_1", fallback_any_bot=True) == 501
    # Empty bot_qq still works when fallback_any_bot=True, and stays None when False
    assert bridge.get_timeline_id("", "qq_grp_1") is None
    assert bridge.get_timeline_id("", "qq_grp_1", fallback_any_bot=True) == 501
    assert bridge.get_timeline_id("20001", "", fallback_any_bot=True) is None

    # When multiple other bots bound the same qq_msg_id, fallback returns the most recently bound one
    bridge.bind("20003", "qq_shared", 601)
    bridge.bind("20004", "qq_shared", 602)
    assert bridge.get_timeline_id("20001", "qq_shared", fallback_any_bot=True) == 602

    # Exact (bot_qq, qq_msg_id) match always takes priority over another bot's newer binding
    bridge.bind("20001", "qq_priority", 701)
    bridge.bind("20002", "qq_priority", 702)
    assert bridge.get_timeline_id("20001", "qq_priority", fallback_any_bot=True) == 701
    assert bridge.get_timeline_id("20002", "qq_priority", fallback_any_bot=True) == 702


def test_message_id_bridge_character_lru_mapping() -> None:
    bridge = MessageIdBridge(max_entries=2)
    bridge.bind("20001", "qq_1", 101, char_id="char_a")
    bridge.bind_character("20001", "qq_no_mid", "char_b")

    assert bridge.get_character_id("20001", "qq_1") == "char_a"
    assert bridge.get_character_id("20001", "qq_no_mid") == "char_b"
    assert bridge.get_timeline_id("20001", "qq_no_mid") is None
    assert bridge.get_character_id("20002", "qq_no_mid") is None
    assert bridge.get_character_id("20002", "qq_no_mid", fallback_any_bot=True) == "char_b"

    # Touch qq_1 to make qq_no_mid the LRU entry, then insert a third mapping -> evicts qq_no_mid
    assert bridge.get_character_id("20001", "qq_1") == "char_a"
    bridge.bind_character("20001", "qq_3", "char_c")
    assert bridge.get_character_id("20001", "qq_no_mid") is None
    assert bridge.get_character_id("20001", "qq_1") == "char_a"
    assert bridge.get_character_id("20001", "qq_3") == "char_c"

    # Empty args are safely ignored, and clear() empties character mappings too
    bridge.bind_character("", "qq_x", "char_a")
    bridge.bind_character("20001", "", "char_a")
    bridge.bind_character("20001", "qq_x", "")
    assert bridge.get_character_id("20001", "qq_x") is None
    bridge.clear()
    assert bridge.get_character_id("20001", "qq_1") is None


@pytest.mark.asyncio
async def test_connection_hub_tracks_unregistered_websockets_and_deduplicates_close_all() -> None:
    hub = OneBotConnectionHub()
    ws_registered = FakeWebSocket()
    ws_unregistered = FakeWebSocket()
    ws_already_untracked = FakeWebSocket()

    # Simulate accept() -> track_websocket() before self_id arrives
    hub.track_websocket(ws_registered)
    hub.track_websocket(ws_unregistered)
    hub.track_websocket(ws_already_untracked)
    hub.untrack_websocket(ws_already_untracked)
    hub.untrack_websocket(ws_already_untracked)  # idempotent

    # Only ws_registered finishes registration; ws_unregistered never sent self_id
    await hub.register("20001", ws_registered, remote_addr="127.0.0.1:51001")
    assert ws_registered in hub._active_websockets
    assert ws_unregistered in hub._active_websockets
    assert ws_already_untracked not in hub._active_websockets

    # close_all kicks BOTH registered and unregistered sockets once each (no double-close)
    closed_count = await hub.close_all(code=4403, reason="token_rotated")
    assert closed_count == 2
    assert ws_registered.close_count == 1
    assert ws_registered.close_args == (4403, "token_rotated")
    assert ws_unregistered.close_count == 1
    assert ws_unregistered.close_args == (4403, "token_rotated")
    assert ws_already_untracked.close_count == 0
    assert hub.online_bot_qqs == []
    assert len(hub._active_websockets) == 0

    # Positional close_all(code, reason) also works cleanly
    ws_pos = FakeWebSocket()
    hub.track_websocket(ws_pos)
    assert await hub.close_all(1000, "manual") == 1
    assert ws_pos.close_count == 1
    assert ws_pos.close_args == (1000, "manual")


@pytest.mark.asyncio
async def test_connection_hub_register_replace_api_call_and_errors() -> None:
    hub = OneBotConnectionHub()

    def auto_responder(frame: dict[str, Any]) -> None:
        action = frame["action"]
        echo = frame["echo"]
        if action == "get_login_info":
            hub.handle_api_response(
                {
                    "status": "ok",
                    "retcode": 0,
                    "data": {"user_id": 20001, "nickname": "小镇小号"},
                    "echo": echo,
                },
                bot_qq="20001",
            )
        elif action == "get_group_list":
            hub.handle_api_response(
                {
                    "status": "ok",
                    "retcode": 0,
                    "data": [
                        {
                            "group_id": 90001,
                            "group_name": "测试大群",
                            "member_count": 3,
                            "max_member_count": 200,
                        }
                    ],
                    "echo": echo,
                },
                bot_qq="20001",
            )
        elif action == "get_image":
            hub.handle_api_response(
                {
                    "status": "ok",
                    "retcode": 0,
                    "data": {"file": frame["params"]["file"], "url": "https://example.com/pic.png"},
                    "echo": echo,
                },
                bot_qq="20001",
            )
        elif action == "fail_action":
            hub.handle_api_response(
                {
                    "status": "failed",
                    "retcode": 1400,
                    "wording": "invalid param",
                    "echo": echo,
                },
                bot_qq="20001",
            )

    ws1 = FakeWebSocket()
    await hub.register("20001", ws1, remote_addr="127.0.0.1:50001")
    assert hub.online_bot_qqs == ["20001"]

    # Reconnecting same bot_qq replaces ws1 and closes it cleanly; stale unregister does not remove ws2
    ws2 = FakeWebSocket(on_send=auto_responder)
    await hub.register("20001", ws2, remote_addr="127.0.0.1:50002")
    assert ws1.closed is True
    assert ws1.close_args == (4001, "replaced_by_new_connection")
    assert await hub.unregister("20001", websocket=ws1) is False
    assert hub.online_bot_qqs == ["20001"]

    # get_login_info updates cached nickname in list_online_bots
    info = await hub.get_login_info("20001")
    assert info == {"user_id": "20001", "nickname": "小镇小号"}
    bots = hub.list_online_bots()
    assert len(bots) == 1
    assert bots[0]["bot_qq"] == "20001"
    assert bots[0]["nickname"] == "小镇小号"
    assert bots[0]["remote_addr"] == "127.0.0.1:50002"

    # get_group_list & get_image
    groups = await hub.get_group_list("20001")
    assert groups == [
        {"group_id": "90001", "group_name": "测试大群", "member_count": 3, "max_member_count": 200}
    ]
    img_info = await hub.get_image("20001", "abc.jpg")
    assert img_info["url"] == "https://example.com/pic.png"

    # OneBot API failure envelope raises ERR_QQ_API_FAILED
    with pytest.raises(AppError) as fail_exc:
        await hub.call_api("20001", "fail_action", {})
    assert fail_exc.value.code == ERR_QQ_API_FAILED
    assert fail_exc.value.status_code == 502

    # Offline bot raises ERR_QQ_BOT_OFFLINE
    with pytest.raises(AppError) as off_exc:
        await hub.call_api("29999", "get_login_info", {})
    assert off_exc.value.code == ERR_QQ_BOT_OFFLINE
    assert off_exc.value.status_code == 503

    # Timeout cleans up pending future and raises ERR_QQ_API_TIMEOUT
    ws_silent = FakeWebSocket()
    await hub.register("20002", ws_silent)
    with pytest.raises(AppError) as timeout_exc:
        await hub.call_api("20002", "slow_action", {}, timeout=0.06)
    assert timeout_exc.value.code == ERR_QQ_API_TIMEOUT
    assert timeout_exc.value.status_code == 504
    assert len(hub._pending_calls) == 0

    # Cross-bot echo spoofing is rejected while authentic response succeeds
    cross_task = asyncio.create_task(hub.call_api("20002", "echo_check", {}, timeout=5.0))
    await asyncio.sleep(0.02)
    sent_echo = ws_silent.sent[-1]["echo"]
    assert hub.handle_api_response({"status": "ok", "retcode": 0, "echo": sent_echo}, bot_qq="20001") is False
    assert hub.handle_api_response({"post_type": "message"}, bot_qq="20002") is False
    assert hub.handle_api_response({"status": "ok", "retcode": 0, "data": {"ok": True}, "echo": sent_echo}, bot_qq="20002") is True
    cross_resp = await cross_task
    assert cross_resp["data"] == {"ok": True}

    # Send failure raises ERR_QQ_BOT_OFFLINE and cleans pending calls
    ws_broken = FakeWebSocket(fail_send=RuntimeError("socket broken"))
    await hub.register("20003", ws_broken)
    with pytest.raises(AppError) as send_err_exc:
        await hub.call_api("20003", "get_login_info", {})
    assert send_err_exc.value.code == ERR_QQ_BOT_OFFLINE
    assert len(hub._pending_calls) == 0
    await hub.unregister("20003", websocket=ws_broken)

    # Disconnect mid-flight immediately fails pending call (without waiting for timeout)
    in_flight_task = asyncio.create_task(hub.call_api("20002", "hanging_action", {}, timeout=10.0))
    await asyncio.sleep(0.02)
    assert len(hub._pending_calls) == 1
    await hub.unregister("20002", websocket=ws_silent)
    with pytest.raises(AppError) as dc_exc:
        await in_flight_task
    assert dc_exc.value.code == ERR_QQ_BOT_OFFLINE

    # Invalid target_type rejected cleanly
    with pytest.raises(AppError) as target_exc:
        await hub.send_message("20001", "broadcast", "90001", [])  # type: ignore[arg-type]
    assert target_exc.value.code == ERR_INVALID_QQ_TARGET

    # close_all closes remaining sockets
    closed_count = await hub.close_all()
    assert closed_count == 1
    assert ws2.closed is True
    assert hub.online_bot_qqs == []


@pytest.mark.asyncio
async def test_connection_hub_per_target_ordered_sending() -> None:
    hub = OneBotConnectionHub()
    events: list[str] = []
    msg_counter = 0

    async def delayed_responder(frame: dict[str, Any]) -> None:
        nonlocal msg_counter
        msg_counter += 1
        idx = msg_counter
        label = frame["params"]["message"][0]["type"]
        target = frame["params"].get("user_id") or frame["params"].get("group_id")
        events.append(f"start:{target}:{label}:{idx}")

        async def _reply() -> None:
            # Make first message slower than subsequent ones to prove locking prevents overtaking
            delay = 0.08 if label == "text" else 0.01
            await asyncio.sleep(delay)
            events.append(f"done:{target}:{label}:{idx}")
            hub.handle_api_response(
                {
                    "status": "ok",
                    "retcode": 0,
                    "data": {"message_id": 5000 + idx},
                    "echo": frame["echo"],
                },
                bot_qq="20001",
            )

        asyncio.create_task(_reply())

    ws = FakeWebSocket(on_send=delayed_responder)
    await hub.register("20001", ws)

    # Fire text -> image -> record concurrently to the SAME private target
    t1 = asyncio.create_task(
        hub.send_message("20001", "private", "10001", build_text_segments("先文字"))
    )
    await asyncio.sleep(0.005)
    t2 = asyncio.create_task(
        hub.send_message("20001", "private", "10001", build_image_segments("QUJD"))
    )
    await asyncio.sleep(0.005)
    t3 = asyncio.create_task(
        hub.send_message("20001", "private", "10001", build_record_segments("UklGRg=="))
    )
    # Meanwhile fire a message to a DIFFERENT group target; it must not be blocked by private target
    t_other = asyncio.create_task(
        hub.send_message("20001", "group", "90001", build_image_segments("QUJD"))
    )

    m1, m2, m3, m_other = await asyncio.gather(t1, t2, t3, t_other)
    assert all(m is not None for m in (m1, m2, m3, m_other))

    # For private target 10001, each message must finish strictly before the next starts
    private_events = [e for e in events if ":10001:" in e]
    assert [e.rsplit(":", 1)[0] for e in private_events] == [
        "start:10001:text",
        "done:10001:text",
        "start:10001:image",
        "done:10001:image",
        "start:10001:record",
        "done:10001:record",
    ]
    # Group target 90001 finished before private target's slow text finished (no cross-target head-of-line blocking)
    assert events.index("done:90001:image:2") < events.index("done:10001:text:1")

    # Verify atomic send_messages_ordered sequence
    events.clear()
    seq_ids = await hub.send_messages_ordered(
        "20001",
        "private",
        "10001",
        [
            build_text_segments("文字"),
            build_image_segments("QUJD"),
            build_record_segments("UklGRg=="),
        ],
    )
    assert len(seq_ids) == 3
    assert [e.split(":")[0] + ":" + e.split(":")[2] for e in events] == [
        "start:text",
        "done:text",
        "start:image",
        "done:image",
        "start:record",
        "done:record",
    ]

    await hub.close_all()
