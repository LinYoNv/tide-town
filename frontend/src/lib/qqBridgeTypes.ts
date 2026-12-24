/**
 * Frozen frontend TypeScript contracts matching the backend QQ bridge (OneBot v11) REST API.
 */

export type QqBridgeMode = 'single_bot' | 'multi_bot';

export interface QqMultiBotAccount {
  character_id: string;
  bot_qq: string;
  enabled: boolean;
}

export interface QqBridgeConfig {
  enabled: boolean;
  mode: QqBridgeMode;
  owner_qq_ids: string[];
  has_access_token: boolean;
  access_token_hint: string | null;
  single_bot_qq: string;
  single_dm_group_map: Record<string, string>;
  single_group_id: string;
  single_default_char_id: string;
  single_allow_private_switch: boolean;
  multi_bot_accounts: QqMultiBotAccount[];
  multi_group_id: string;
  multi_fallback_bot_qq: string;
  receive_images: boolean;
  send_images: boolean;
  send_voice: boolean;
  suppress_ntfy_on_delivered: boolean;
  bypass_same_room_guard: boolean;
  require_at_in_group: boolean;
  prefix_in_group: boolean;
  prefix_in_dm: boolean;
}

export interface QqBridgeConfigUpdatePayload {
  enabled?: boolean;
  mode?: QqBridgeMode;
  owner_qq_ids?: string[];
  access_token?: string;
  clear_access_token?: boolean;
  single_bot_qq?: string;
  single_dm_group_map?: Record<string, string>;
  single_group_id?: string;
  single_default_char_id?: string;
  single_allow_private_switch?: boolean;
  multi_bot_accounts?: QqMultiBotAccount[];
  multi_group_id?: string;
  multi_fallback_bot_qq?: string;
  receive_images?: boolean;
  send_images?: boolean;
  send_voice?: boolean;
  suppress_ntfy_on_delivered?: boolean;
  bypass_same_room_guard?: boolean;
  require_at_in_group?: boolean;
  prefix_in_group?: boolean;
  prefix_in_dm?: boolean;
}

export interface QqBridgeConnectedBot {
  bot_qq: string;
  nickname: string;
  connected_at: string;
  last_heartbeat_at: string;
  remote_addr: string | null;
}

export interface QqBridgeRuntimeStats {
  inbound_messages: number;
  outbound_messages: number;
  outbound_images: number;
  outbound_voices: number;
  last_error: string | null;
  last_error_at: string | null;
}

export interface QqBridgeRuntime {
  connected_bots: QqBridgeConnectedBot[];
  active_single_dm_char_id: string;
  stats: QqBridgeRuntimeStats;
}

export interface QqBridgeConfigResponse {
  config: QqBridgeConfig;
  ws_endpoint_path: string;
  runtime: QqBridgeRuntime;
}

export interface QqBridgeRotateTokenResponse {
  access_token: string;
  access_token_hint: string | null;
  has_access_token: boolean;
}

export interface QqBridgeStatusResponse {
  enabled: boolean;
  mode: QqBridgeMode;
  ws_endpoint_path: string;
  runtime: QqBridgeRuntime;
}

export interface QqBridgeGroupItem {
  group_id: string;
  group_name: string;
  member_count: number;
}

export interface QqBridgeGroupsResponse {
  bot_qq: string;
  groups: QqBridgeGroupItem[];
}

export type QqBridgeTestSendTargetType = 'private' | 'group';

export interface QqBridgeTestSendPayload {
  target_type: QqBridgeTestSendTargetType;
  target_id: string;
  bot_qq?: string | null;
  message?: string;
}

export interface QqBridgeTestSendResponse {
  ok: boolean;
  bot_qq: string;
  qq_message_id: string | null;
}
