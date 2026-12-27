"""QQ phone bridge (OneBot v11) core configuration, protocol, and connection exports."""

from __future__ import annotations

from app.qq_bridge.config import (
    DEFAULT_QQ_BRIDGE_CONFIG,
    ERR_INVALID_QQ_BRIDGE_CONFIG,
    QQ_BRIDGE_CONFIG_KEY,
    QQ_BRIDGE_RUNTIME_STATE_KEY,
    VALID_MODES,
    InboundRoute,
    OutboundTarget,
    load_qq_bridge_config,
    resolve_inbound_route,
    resolve_outbound_target,
    rotate_qq_bridge_token,
    save_qq_bridge_config,
    select_primary_group_receiver,
    verify_access_token,
)
from app.qq_bridge.connection import (
    ERR_INVALID_QQ_TARGET,
    ERR_QQ_API_FAILED,
    ERR_QQ_API_TIMEOUT,
    ERR_QQ_BOT_OFFLINE,
    BotSession,
    MessageIdBridge,
    OneBotConnectionHub,
)
from app.qq_bridge.protocol import (
    ParsedInboundMessage,
    build_image_segments,
    build_record_segments,
    build_text_segments,
    format_character_text,
    parse_onebot_message,
    parse_single_bot_command,
)
from app.qq_bridge.service import (
    ERR_QQ_BRIDGE_BOT_OFFLINE,
    QQ_WS_ENDPOINT_PATH,
    QqBridgeService,
)

__all__ = [
    "BotSession",
    "DEFAULT_QQ_BRIDGE_CONFIG",
    "ERR_INVALID_QQ_BRIDGE_CONFIG",
    "ERR_INVALID_QQ_TARGET",
    "ERR_QQ_API_FAILED",
    "ERR_QQ_API_TIMEOUT",
    "ERR_QQ_BOT_OFFLINE",
    "ERR_QQ_BRIDGE_BOT_OFFLINE",
    "InboundRoute",
    "MessageIdBridge",
    "OneBotConnectionHub",
    "OutboundTarget",
    "ParsedInboundMessage",
    "QQ_BRIDGE_CONFIG_KEY",
    "QQ_BRIDGE_RUNTIME_STATE_KEY",
    "QQ_WS_ENDPOINT_PATH",
    "QqBridgeService",
    "VALID_MODES",
    "build_image_segments",
    "build_record_segments",
    "build_text_segments",
    "format_character_text",
    "load_qq_bridge_config",
    "parse_onebot_message",
    "parse_single_bot_command",
    "resolve_inbound_route",
    "resolve_outbound_target",
    "rotate_qq_bridge_token",
    "save_qq_bridge_config",
    "select_primary_group_receiver",
    "verify_access_token",
]
