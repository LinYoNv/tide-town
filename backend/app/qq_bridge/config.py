"""Configuration persistence, validation, and dual-mode routing for the QQ OneBot v11 bridge."""

from __future__ import annotations

import hmac
import logging
import re
import secrets as secrets_mod
from dataclasses import dataclass
from typing import Any, Literal

from app.config import AppError
from app.db.crypto import ENC_PREFIX, SecretManager, mask_secret_tail
from app.db.database import Database

logger = logging.getLogger(__name__)

QQ_BRIDGE_CONFIG_KEY = "qq_bridge_config"
QQ_BRIDGE_RUNTIME_STATE_KEY = "qq_bridge_runtime_state"
ERR_INVALID_QQ_BRIDGE_CONFIG = "ERR_INVALID_QQ_BRIDGE_CONFIG"
VALID_MODES = frozenset({"single_bot", "multi_bot"})

# 5~15 ASCII digits, must not start with '0'
_QQ_ID_RE = re.compile(r"^[1-9][0-9]{4,14}$")

_BOOL_FIELDS: tuple[str, ...] = (
    "enabled",
    "single_allow_private_switch",
    "receive_images",
    "send_images",
    "send_voice",
    "suppress_ntfy_on_delivered",
    "bypass_same_room_guard",
    "require_at_in_group",
    "prefix_in_group",
    "prefix_in_dm",
)

DEFAULT_QQ_BRIDGE_CONFIG: dict[str, Any] = {
    "enabled": False,
    "mode": "single_bot",
    "owner_qq_ids": [],
    "access_token_enc": None,
    "single_bot_qq": "",
    "single_dm_group_map": {},
    "single_group_id": "",
    "single_default_char_id": "",
    "single_allow_private_switch": True,
    "multi_bot_accounts": [],
    "multi_group_id": "",
    "multi_fallback_bot_qq": "",
    "receive_images": True,
    "send_images": True,
    "send_voice": True,
    "suppress_ntfy_on_delivered": True,
    "bypass_same_room_guard": True,
    "require_at_in_group": False,
    "prefix_in_group": True,
    "prefix_in_dm": False,
}


@dataclass(frozen=True)
class InboundRoute:
    """Resolved Tide Town destination for an inbound QQ message."""

    room_key: str
    channel: str
    visible_char_ids: list[str]
    kind: str  # "dm" | "group"
    target_char_id: str | None = None


@dataclass(frozen=True)
class OutboundTarget:
    """Resolved QQ OneBot v11 delivery target for an outbound character message."""

    bot_qq: str
    target_type: Literal["private", "group"]
    target_id: str
    add_name_prefix: bool


def _invalid_config(message: str, *, field: str | None = None, detail: dict[str, Any] | None = None) -> AppError:
    payload: dict[str, Any] = dict(detail or {})
    if field is not None and "field" not in payload:
        payload["field"] = field
    return AppError(
        ERR_INVALID_QQ_BRIDGE_CONFIG,
        message,
        status_code=400,
        detail=payload or None,
    )


def _validate_bool(value: Any, field_name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    raise _invalid_config(
        f"{field_name} 必须为布尔值，当前值：{value!r}",
        field=field_name,
        detail={"value": value},
    )


def _validate_qq_id(value: Any, field_name: str, *, allow_empty: bool = True) -> str:
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise _invalid_config(
            f"{field_name} 必须为 5~15 位不以 0 开头的纯数字 QQ 号/群号，当前值：{value!r}",
            field=field_name,
            detail={"value": value},
        )
    s = str(value).strip()
    if not s:
        if allow_empty:
            return ""
        raise _invalid_config(
            f"{field_name} 不能为空，必须为 5~15 位不以 0 开头的纯数字 QQ 号/群号",
            field=field_name,
        )
    if not _QQ_ID_RE.fullmatch(s):
        raise _invalid_config(
            f"{field_name} 格式非法（需为 5~15 位不以 0 开头的纯数字），当前值：{value!r}",
            field=field_name,
            detail={"value": value},
        )
    return s


def _validate_owner_qq_ids(value: Any) -> list[str]:
    if not isinstance(value, list):
        raise _invalid_config("owner_qq_ids 必须为 QQ 号列表", field="owner_qq_ids")
    deduped: list[str] = []
    seen: set[str] = set()
    for idx, item in enumerate(value):
        qq = _validate_qq_id(item, f"owner_qq_ids[{idx}]", allow_empty=False)
        if qq not in seen:
            seen.add(qq)
            deduped.append(qq)
    return deduped


def _validate_single_dm_group_map(value: Any) -> dict[str, str]:
    if not isinstance(value, dict):
        raise _invalid_config("single_dm_group_map 必须为角色到群号的映射对象", field="single_dm_group_map")
    normalized: dict[str, str] = {}
    group_to_char: dict[str, str] = {}
    for raw_cid, raw_gid in value.items():
        if not isinstance(raw_cid, str) or not raw_cid.strip():
            raise _invalid_config(
                f"single_dm_group_map 包含非法的角色 ID：{raw_cid!r}",
                field="single_dm_group_map",
            )
        cid = raw_cid.strip()
        if raw_gid is None:
            continue
        gid = _validate_qq_id(raw_gid, f"single_dm_group_map[{cid}]", allow_empty=True)
        if not gid:
            continue
        existing_cid = group_to_char.get(gid)
        if existing_cid is not None and existing_cid != cid:
            raise _invalid_config(
                f"专属小群群号 {gid} 不能同时绑定多个角色（{existing_cid} 与 {cid}）",
                field="single_dm_group_map",
                detail={"group_id": gid, "characters": [existing_cid, cid]},
            )
        group_to_char[gid] = cid
        normalized[cid] = gid
    return normalized


def _validate_multi_bot_accounts(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        raise _invalid_config("multi_bot_accounts 必须为数组", field="multi_bot_accounts")
    normalized: list[dict[str, Any]] = []
    seen_enabled_chars: set[str] = set()
    seen_enabled_bots: set[str] = set()

    for idx, item in enumerate(value):
        if not isinstance(item, dict):
            raise _invalid_config(
                f"multi_bot_accounts[{idx}] 必须为对象",
                field=f"multi_bot_accounts[{idx}]",
            )
        raw_cid = item.get("character_id")
        if not isinstance(raw_cid, str) or not raw_cid.strip():
            raise _invalid_config(
                f"multi_bot_accounts[{idx}].character_id 必须为非空字符串",
                field=f"multi_bot_accounts[{idx}].character_id",
            )
        cid = raw_cid.strip()

        raw_enabled = item.get("enabled", True)
        enabled = True if raw_enabled is None else _validate_bool(raw_enabled, f"multi_bot_accounts[{idx}].enabled")

        raw_bot_qq = item.get("bot_qq", "")
        if raw_bot_qq is None:
            raw_bot_qq = ""
        bot_qq = _validate_qq_id(
            raw_bot_qq,
            f"multi_bot_accounts[{idx}].bot_qq",
            allow_empty=not enabled,
        )

        if enabled:
            if cid in seen_enabled_chars:
                raise _invalid_config(
                    f"角色 {cid} 在 multi_bot_accounts 中重复启用",
                    field="multi_bot_accounts",
                    detail={"character_id": cid},
                )
            if bot_qq in seen_enabled_bots:
                raise _invalid_config(
                    f"小号 QQ {bot_qq} 在 multi_bot_accounts 中重复启用",
                    field="multi_bot_accounts",
                    detail={"bot_qq": bot_qq},
                )
            seen_enabled_chars.add(cid)
            seen_enabled_bots.add(bot_qq)

        normalized.append(
            {
                "character_id": cid,
                "bot_qq": bot_qq,
                "enabled": enabled,
            }
        )
    return normalized


def _validate_cross_field_conflicts(cfg: dict[str, Any]) -> None:
    """Enforce cross-field invariants on the merged configuration."""
    single_group_id = str(cfg.get("single_group_id") or "").strip()
    dm_map = cfg.get("single_dm_group_map") or {}

    seen_groups: dict[str, str] = {}
    for cid, gid in dm_map.items():
        if gid in seen_groups and seen_groups[gid] != cid:
            raise _invalid_config(
                f"专属小群群号 {gid} 不能同时绑定多个角色（{seen_groups[gid]} 与 {cid}）",
                field="single_dm_group_map",
                detail={"group_id": gid, "characters": [seen_groups[gid], cid]},
            )
        seen_groups[gid] = cid
        if single_group_id and gid == single_group_id:
            raise _invalid_config(
                f"角色 {cid} 的专属小群群号 {gid} 不能与单小号大群 single_group_id 相同",
                field="single_dm_group_map",
                detail={"group_id": gid, "character_id": cid},
            )


def _merge_defaults(raw: Any) -> dict[str, Any]:
    merged: dict[str, Any] = dict(DEFAULT_QQ_BRIDGE_CONFIG)
    merged["owner_qq_ids"] = []
    merged["single_dm_group_map"] = {}
    merged["multi_bot_accounts"] = []

    if isinstance(raw, dict):
        for k, v in raw.items():
            if k == "owner_qq_ids" and isinstance(v, list):
                deduped: list[str] = []
                seen: set[str] = set()
                for item in v:
                    s = str(item or "").strip()
                    if s and s not in seen:
                        seen.add(s)
                        deduped.append(s)
                merged["owner_qq_ids"] = deduped
            elif k == "single_dm_group_map" and isinstance(v, dict):
                merged["single_dm_group_map"] = {
                    str(ck).strip(): str(cv).strip()
                    for ck, cv in v.items()
                    if str(ck).strip() and str(cv or "").strip()
                }
            elif k == "multi_bot_accounts" and isinstance(v, list):
                accounts: list[dict[str, Any]] = []
                for entry in v:
                    if isinstance(entry, dict):
                        cid = str(entry.get("character_id") or "").strip()
                        bqq = str(entry.get("bot_qq") or "").strip()
                        if cid:
                            accounts.append(
                                {
                                    "character_id": cid,
                                    "bot_qq": bqq,
                                    "enabled": bool(entry.get("enabled", True)),
                                }
                            )
                merged["multi_bot_accounts"] = accounts
            elif k in merged:
                merged[k] = v
            elif k == "access_token" and v and not raw.get("access_token_enc"):
                # Defensive compatibility if a manual fixture stored plaintext access_token
                merged["_legacy_plaintext_token"] = str(v)
    return merged


def _decrypt_access_token(
    raw_cfg: dict[str, Any],
    secrets: SecretManager,
) -> tuple[str | None, bool, str | None]:
    """Return (plaintext_or_none, has_token, tail_hint) without ever logging plaintext."""
    enc = raw_cfg.get("access_token_enc")
    if isinstance(enc, str) and enc.strip():
        enc_val = enc.strip()
        try:
            if enc_val.startswith(ENC_PREFIX):
                pt = secrets.decrypt(enc_val)
                return pt, True, mask_secret_tail(pt)
            # Defensive fallback for unencrypted test fixture values
            return enc_val, True, mask_secret_tail(enc_val)
        except Exception:  # noqa: BLE001
            logger.warning("Failed to decrypt access_token_enc from system_config.qq_bridge_config")
            return None, True, "****"

    legacy_pt = raw_cfg.get("_legacy_plaintext_token")
    if isinstance(legacy_pt, str) and legacy_pt.strip():
        pt_clean = legacy_pt.strip()
        return pt_clean, True, mask_secret_tail(pt_clean)
    return None, False, None


async def load_qq_bridge_config(
    db: Database,
    secrets: SecretManager,
    *,
    include_decrypted_token: bool = False,
) -> dict[str, Any]:
    """Load QQ bridge config from system_config with defaults and sanitized/masked token."""
    raw = await db.get_config(QQ_BRIDGE_CONFIG_KEY, {})
    merged = _merge_defaults(raw)
    plaintext, has_token, hint = _decrypt_access_token(merged, secrets)

    mode_val = str(merged.get("mode") or "single_bot").strip().lower()
    if mode_val not in VALID_MODES:
        mode_val = "single_bot"

    result: dict[str, Any] = {
        "enabled": bool(merged["enabled"]),
        "mode": mode_val,
        "owner_qq_ids": list(merged["owner_qq_ids"]),
        "has_access_token": has_token,
        "access_token_hint": hint,
        "single_bot_qq": str(merged.get("single_bot_qq") or "").strip(),
        "single_dm_group_map": dict(merged["single_dm_group_map"]),
        "single_group_id": str(merged.get("single_group_id") or "").strip(),
        "single_default_char_id": str(merged.get("single_default_char_id") or "").strip(),
        "single_allow_private_switch": bool(merged["single_allow_private_switch"]),
        "multi_bot_accounts": [dict(a) for a in merged["multi_bot_accounts"]],
        "multi_group_id": str(merged.get("multi_group_id") or "").strip(),
        "multi_fallback_bot_qq": str(merged.get("multi_fallback_bot_qq") or "").strip(),
        "receive_images": bool(merged["receive_images"]),
        "send_images": bool(merged["send_images"]),
        "send_voice": bool(merged["send_voice"]),
        "suppress_ntfy_on_delivered": bool(merged["suppress_ntfy_on_delivered"]),
        "bypass_same_room_guard": bool(merged["bypass_same_room_guard"]),
        "require_at_in_group": bool(merged["require_at_in_group"]),
        "prefix_in_group": bool(merged["prefix_in_group"]),
        "prefix_in_dm": bool(merged["prefix_in_dm"]),
    }
    if include_decrypted_token:
        result["_access_token_plaintext"] = plaintext
    return result


async def save_qq_bridge_config(
    db: Database,
    secrets: SecretManager,
    updates: dict[str, Any],
) -> dict[str, Any]:
    """Validate, encrypt access_token (AES-256-GCM enc:v1:), persist, and return sanitized config."""
    if not isinstance(updates, dict):
        raise _invalid_config("配置更新必须为对象")

    raw = await db.get_config(QQ_BRIDGE_CONFIG_KEY, {})
    current = _merge_defaults(raw)

    # Upgrade any accidental legacy plaintext token on write
    legacy_pt = current.pop("_legacy_plaintext_token", None)
    if legacy_pt and not current.get("access_token_enc"):
        current["access_token_enc"] = secrets.encrypt(str(legacy_pt).strip())

    for bool_key in _BOOL_FIELDS:
        if bool_key in updates and updates[bool_key] is not None:
            current[bool_key] = _validate_bool(updates[bool_key], bool_key)

    if "mode" in updates and updates["mode"] is not None:
        if not isinstance(updates["mode"], str):
            raise _invalid_config("mode 必须为 single_bot 或 multi_bot", field="mode")
        mode_val = updates["mode"].strip().lower()
        if mode_val not in VALID_MODES:
            raise _invalid_config(
                f"mode 必须为 single_bot 或 multi_bot，当前值：{updates['mode']!r}",
                field="mode",
                detail={"allowed": sorted(VALID_MODES)},
            )
        current["mode"] = mode_val

    if "owner_qq_ids" in updates and updates["owner_qq_ids"] is not None:
        current["owner_qq_ids"] = _validate_owner_qq_ids(updates["owner_qq_ids"])

    if "single_bot_qq" in updates and updates["single_bot_qq"] is not None:
        current["single_bot_qq"] = _validate_qq_id(updates["single_bot_qq"], "single_bot_qq", allow_empty=True)

    if "single_group_id" in updates and updates["single_group_id"] is not None:
        current["single_group_id"] = _validate_qq_id(
            updates["single_group_id"], "single_group_id", allow_empty=True
        )

    if "single_default_char_id" in updates and updates["single_default_char_id"] is not None:
        if not isinstance(updates["single_default_char_id"], str):
            raise _invalid_config("single_default_char_id 必须为字符串", field="single_default_char_id")
        current["single_default_char_id"] = updates["single_default_char_id"].strip()

    if "single_dm_group_map" in updates and updates["single_dm_group_map"] is not None:
        current["single_dm_group_map"] = _validate_single_dm_group_map(updates["single_dm_group_map"])

    if "multi_bot_accounts" in updates and updates["multi_bot_accounts"] is not None:
        current["multi_bot_accounts"] = _validate_multi_bot_accounts(updates["multi_bot_accounts"])

    if "multi_group_id" in updates and updates["multi_group_id"] is not None:
        current["multi_group_id"] = _validate_qq_id(updates["multi_group_id"], "multi_group_id", allow_empty=True)

    if "multi_fallback_bot_qq" in updates and updates["multi_fallback_bot_qq"] is not None:
        current["multi_fallback_bot_qq"] = _validate_qq_id(
            updates["multi_fallback_bot_qq"], "multi_fallback_bot_qq", allow_empty=True
        )

    # Validate merged cross-field invariants (e.g., single_dm_group_map vs single_group_id)
    _validate_cross_field_conflicts(current)

    # Handle access_token lifecycle:
    # - clear_access_token=True -> clear
    # - access_token="" -> clear
    # - access_token="<non-empty>" -> encrypt with enc:v1:
    # - omitted/None -> preserve existing
    if updates.get("clear_access_token") is True:
        current["access_token_enc"] = None
    elif "access_token" in updates and updates["access_token"] is not None:
        if not isinstance(updates["access_token"], str):
            raise _invalid_config("access_token 必须为字符串", field="access_token")
        raw_token = updates["access_token"].strip()
        if raw_token == "":
            current["access_token_enc"] = None
        else:
            current["access_token_enc"] = secrets.encrypt(raw_token)

    # Guarantee plaintext access_token is never written to system_config
    current.pop("access_token", None)
    await db.set_config(QQ_BRIDGE_CONFIG_KEY, current)
    return await load_qq_bridge_config(db, secrets, include_decrypted_token=False)


async def rotate_qq_bridge_token(
    db: Database,
    secrets: SecretManager,
) -> dict[str, Any]:
    """Generate a fresh qqb_* Access Token, encrypt & persist it, and return plaintext once."""
    plaintext = f"qqb_{secrets_mod.token_urlsafe(24)}"
    raw = await db.get_config(QQ_BRIDGE_CONFIG_KEY, {})
    current = _merge_defaults(raw)
    current.pop("_legacy_plaintext_token", None)
    current.pop("access_token", None)
    current["access_token_enc"] = secrets.encrypt(plaintext)
    await db.set_config(QQ_BRIDGE_CONFIG_KEY, current)
    return {
        "access_token": plaintext,
        "has_access_token": True,
        "access_token_hint": mask_secret_tail(plaintext),
    }


def verify_access_token(expected_plaintext: str | None, provided: str | None) -> bool:
    """Fail-closed constant-time Access Token comparison."""
    if not isinstance(expected_plaintext, str) or not isinstance(provided, str):
        return False
    if not expected_plaintext.strip() or not provided.strip():
        return False
    return hmac.compare_digest(expected_plaintext.encode("utf-8"), provided.encode("utf-8"))


def select_primary_group_receiver(
    cfg: dict[str, Any],
    online_bot_qqs: list[str],
) -> str | None:
    """Deterministically pick the single primary bot responsible for receiving shared group events."""
    online = [str(q).strip() for q in (online_bot_qqs or []) if str(q).strip()]
    if not online:
        return None
    online_set = set(online)
    mode = str(cfg.get("mode") or "single_bot").strip().lower()

    if mode == "single_bot":
        single_bot_qq = str(cfg.get("single_bot_qq") or "").strip()
        if single_bot_qq:
            return single_bot_qq if single_bot_qq in online_set else None
        return online[0]

    if mode == "multi_bot":
        for entry in cfg.get("multi_bot_accounts") or []:
            if not isinstance(entry, dict) or not entry.get("enabled", True):
                continue
            bqq = str(entry.get("bot_qq") or "").strip()
            if bqq and bqq in online_set:
                return bqq
        fallback = str(cfg.get("multi_fallback_bot_qq") or "").strip()
        if fallback and fallback in online_set:
            return fallback
        return None

    logger.warning("select_primary_group_receiver encountered unknown mode=%r", mode)
    return None


def resolve_inbound_route(
    cfg: dict[str, Any],
    *,
    bot_qq: str,
    message_type: str,
    user_id: str,
    group_id: str | None,
    enabled_char_ids: list[str],
    active_single_dm_char_id: str | None = None,
) -> InboundRoute | None:
    """Map an inbound OneBot v11 message event into a Tide Town phone room route."""
    bot_qq_s = str(bot_qq or "").strip()
    user_id_s = str(user_id or "").strip()
    group_id_s = str(group_id or "").strip() if group_id is not None else ""
    msg_type = str(message_type or "").strip().lower()

    owner_qq_set = {str(q).strip() for q in (cfg.get("owner_qq_ids") or []) if str(q).strip()}
    if not user_id_s:
        logger.info("QQ inbound dropped: missing user_id (bot_qq=%s)", bot_qq_s or "-")
        return None
    if user_id_s == bot_qq_s:
        logger.debug("QQ inbound dropped: self-sent echo from bot_qq=%s", bot_qq_s)
        return None
    if user_id_s not in owner_qq_set:
        logger.info(
            "QQ inbound dropped: user_id=%s is not in owner_qq_ids whitelist (bot_qq=%s message_type=%s)",
            user_id_s,
            bot_qq_s,
            msg_type,
        )
        return None

    enabled_list = [str(c).strip() for c in (enabled_char_ids or []) if str(c).strip()]
    if not enabled_list:
        logger.info("QQ inbound dropped: no enabled characters available (bot_qq=%s)", bot_qq_s)
        return None
    enabled_set = set(enabled_list)

    mode = str(cfg.get("mode") or "single_bot").strip().lower()

    if mode == "single_bot":
        configured_bot = str(cfg.get("single_bot_qq") or "").strip()
        if configured_bot and configured_bot != bot_qq_s:
            logger.info(
                "QQ inbound dropped: bot_qq=%s does not match configured single_bot_qq=%s",
                bot_qq_s,
                configured_bot,
            )
            return None

        if msg_type == "group":
            if not group_id_s:
                logger.info("QQ inbound dropped: group message missing group_id (bot_qq=%s)", bot_qq_s)
                return None

            single_group_id = str(cfg.get("single_group_id") or "").strip()
            if single_group_id and group_id_s == single_group_id:
                return InboundRoute(
                    room_key="phone:group",
                    channel="phone",
                    visible_char_ids=list(enabled_list),
                    kind="group",
                    target_char_id=None,
                )

            dm_map = cfg.get("single_dm_group_map") or {}
            for raw_cid, raw_gid in dm_map.items():
                cid = str(raw_cid or "").strip()
                gid = str(raw_gid or "").strip()
                if gid and gid == group_id_s:
                    if cid in enabled_set:
                        return InboundRoute(
                            room_key=f"phone:dm:{cid}",
                            channel="phone",
                            visible_char_ids=[cid],
                            kind="dm",
                            target_char_id=cid,
                        )
                    logger.info(
                        "QQ inbound dropped: DM group_id=%s maps to disabled/unknown character=%s",
                        group_id_s,
                        cid,
                    )
                    return None

            logger.debug(
                "QQ inbound dropped: unbound group_id=%s in single_bot mode (bot_qq=%s)",
                group_id_s,
                bot_qq_s,
            )
            return None

        if msg_type == "private":
            active_cid = str(active_single_dm_char_id or "").strip()
            if active_cid and active_cid in enabled_set:
                return InboundRoute(
                    room_key=f"phone:dm:{active_cid}",
                    channel="phone",
                    visible_char_ids=[active_cid],
                    kind="dm",
                    target_char_id=active_cid,
                )

            default_cid = str(cfg.get("single_default_char_id") or "").strip()
            if default_cid and default_cid in enabled_set:
                return InboundRoute(
                    room_key=f"phone:dm:{default_cid}",
                    channel="phone",
                    visible_char_ids=[default_cid],
                    kind="dm",
                    target_char_id=default_cid,
                )

            fallback_cid = enabled_list[0]
            logger.info(
                "QQ single_bot private message falling back to first enabled character=%s (bot_qq=%s)",
                fallback_cid,
                bot_qq_s,
            )
            return InboundRoute(
                room_key=f"phone:dm:{fallback_cid}",
                channel="phone",
                visible_char_ids=[fallback_cid],
                kind="dm",
                target_char_id=fallback_cid,
            )

        logger.info("QQ inbound dropped: unsupported message_type=%r in single_bot mode", message_type)
        return None

    if mode == "multi_bot":
        bot_to_char: dict[str, str] = {}
        for entry in cfg.get("multi_bot_accounts") or []:
            if not isinstance(entry, dict) or not entry.get("enabled", True):
                continue
            cid = str(entry.get("character_id") or "").strip()
            bqq = str(entry.get("bot_qq") or "").strip()
            if cid and bqq:
                bot_to_char[bqq] = cid

        if msg_type == "private":
            cid = bot_to_char.get(bot_qq_s)
            if not cid:
                logger.info(
                    "QQ inbound dropped: multi_bot private message on unbound/disabled bot_qq=%s",
                    bot_qq_s,
                )
                return None
            if cid not in enabled_set:
                logger.info(
                    "QQ inbound dropped: multi_bot bot_qq=%s maps to disabled/unknown character=%s",
                    bot_qq_s,
                    cid,
                )
                return None
            return InboundRoute(
                room_key=f"phone:dm:{cid}",
                channel="phone",
                visible_char_ids=[cid],
                kind="dm",
                target_char_id=cid,
            )

        if msg_type == "group":
            multi_group_id = str(cfg.get("multi_group_id") or "").strip()
            if not group_id_s or not multi_group_id or group_id_s != multi_group_id:
                logger.debug(
                    "QQ inbound dropped: group_id=%s does not match multi_group_id=%s (bot_qq=%s)",
                    group_id_s or "-",
                    multi_group_id or "-",
                    bot_qq_s,
                )
                return None
            return InboundRoute(
                room_key="phone:group",
                channel="phone",
                visible_char_ids=list(enabled_list),
                kind="group",
                target_char_id=None,
            )

        logger.info("QQ inbound dropped: unsupported message_type=%r in multi_bot mode", message_type)
        return None

    logger.warning("QQ inbound dropped: unknown mode=%r", mode)
    return None


def resolve_outbound_target(
    cfg: dict[str, Any],
    *,
    room_key: str,
    character_id: str,
    online_bot_qqs: list[str],
    primary_owner_qq: str | None = None,
    shared_private_char_count: int | None = None,
) -> OutboundTarget | None:
    """Resolve which online QQ bot and chat target should deliver a character's phone message."""
    rk = str(room_key or "").strip()
    cid = str(character_id or "").strip()
    online = [str(q).strip() for q in (online_bot_qqs or []) if str(q).strip()]
    if not online:
        logger.debug("QQ outbound skipped: no online bots (room_key=%s char=%s)", rk, cid)
        return None
    online_set = set(online)

    owner_list = [str(q).strip() for q in (cfg.get("owner_qq_ids") or []) if str(q).strip()]
    owner_qq = (str(primary_owner_qq or "").strip()) or (owner_list[0] if owner_list else "")
    mode = str(cfg.get("mode") or "single_bot").strip().lower()

    if mode == "single_bot":
        configured_bot = str(cfg.get("single_bot_qq") or "").strip()
        if configured_bot:
            if configured_bot not in online_set:
                logger.info(
                    "QQ outbound skipped: configured single_bot_qq=%s is offline (room_key=%s char=%s)",
                    configured_bot,
                    rk,
                    cid,
                )
                return None
            bot_qq = configured_bot
        else:
            bot_qq = online[0]

        if rk == "phone:group":
            single_group_id = str(cfg.get("single_group_id") or "").strip()
            if not single_group_id:
                logger.info("QQ outbound skipped: single_group_id is empty for phone:group (char=%s)", cid)
                return None
            return OutboundTarget(
                bot_qq=bot_qq,
                target_type="group",
                target_id=single_group_id,
                add_name_prefix=bool(cfg.get("prefix_in_group", True)),
            )

        if rk.startswith("phone:dm:"):
            dm_cid = rk.removeprefix("phone:dm:").strip()
            if not dm_cid:
                logger.info("QQ outbound skipped: invalid phone:dm room_key=%r", rk)
                return None
            dm_map = cfg.get("single_dm_group_map") or {}
            bound_group_id = str(dm_map.get(dm_cid) or "").strip()
            if bound_group_id:
                return OutboundTarget(
                    bot_qq=bot_qq,
                    target_type="group",
                    target_id=bound_group_id,
                    add_name_prefix=bool(cfg.get("prefix_in_dm", False)),
                )
            if not owner_qq:
                logger.info(
                    "QQ outbound skipped: no owner_qq configured for single_bot private DM (char=%s)",
                    dm_cid,
                )
                return None
            if shared_private_char_count is not None:
                add_prefix = (
                    True
                    if shared_private_char_count >= 2
                    else bool(cfg.get("prefix_in_dm", False))
                )
            else:
                default_cid = str(cfg.get("single_default_char_id") or "").strip()
                speaker_cid = cid or dm_cid
                add_prefix = bool(cfg.get("prefix_in_dm", False)) or (default_cid != speaker_cid)
            return OutboundTarget(
                bot_qq=bot_qq,
                target_type="private",
                target_id=owner_qq,
                add_name_prefix=add_prefix,
            )

        logger.debug("QQ outbound skipped: non-phone room_key=%r", rk)
        return None

    if mode == "multi_bot":
        speaker_cid = cid or (rk.removeprefix("phone:dm:").strip() if rk.startswith("phone:dm:") else "")
        char_bot_qq = ""
        for entry in cfg.get("multi_bot_accounts") or []:
            if not isinstance(entry, dict) or not entry.get("enabled", True):
                continue
            if str(entry.get("character_id") or "").strip() == speaker_cid:
                char_bot_qq = str(entry.get("bot_qq") or "").strip()
                break

        fallback_bot_qq = str(cfg.get("multi_fallback_bot_qq") or "").strip()
        char_bot_online = bool(char_bot_qq and char_bot_qq in online_set)
        fallback_online = bool(fallback_bot_qq and fallback_bot_qq in online_set)

        if rk.startswith("phone:dm:"):
            if not owner_qq:
                logger.info(
                    "QQ outbound skipped: no owner_qq configured for multi_bot private DM (char=%s)",
                    speaker_cid,
                )
                return None
            if char_bot_online:
                return OutboundTarget(
                    bot_qq=char_bot_qq,
                    target_type="private",
                    target_id=owner_qq,
                    add_name_prefix=bool(cfg.get("prefix_in_dm", False)),
                )
            if fallback_online:
                return OutboundTarget(
                    bot_qq=fallback_bot_qq,
                    target_type="private",
                    target_id=owner_qq,
                    add_name_prefix=True,
                )
            logger.info(
                "QQ outbound skipped: multi_bot DM bot offline and no online fallback (char=%s char_bot=%s)",
                speaker_cid,
                char_bot_qq or "-",
            )
            return None

        if rk == "phone:group":
            multi_group_id = str(cfg.get("multi_group_id") or "").strip()
            if not multi_group_id:
                logger.info("QQ outbound skipped: multi_group_id is empty for phone:group (char=%s)", speaker_cid)
                return None
            if char_bot_online:
                return OutboundTarget(
                    bot_qq=char_bot_qq,
                    target_type="group",
                    target_id=multi_group_id,
                    add_name_prefix=False,
                )
            if fallback_online:
                return OutboundTarget(
                    bot_qq=fallback_bot_qq,
                    target_type="group",
                    target_id=multi_group_id,
                    add_name_prefix=True,
                )
            logger.info(
                "QQ outbound skipped: multi_bot group bot offline and no online fallback (char=%s char_bot=%s)",
                speaker_cid,
                char_bot_qq or "-",
            )
            return None

        logger.debug("QQ outbound skipped: non-phone room_key=%r", rk)
        return None

    logger.warning("QQ outbound skipped: unknown mode=%r", mode)
    return None
