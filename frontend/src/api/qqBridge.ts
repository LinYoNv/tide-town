import { apiRequest } from '../lib/api';
import {
  DEFAULT_QQ_BRIDGE_CONFIG,
  DEFAULT_QQ_BRIDGE_RUNTIME,
  DEFAULT_QQ_WS_ENDPOINT_PATH,
} from '../lib/qqBridgeHelpers';
import type {
  QqBridgeConfig,
  QqBridgeConfigResponse,
  QqBridgeConfigUpdatePayload,
  QqBridgeConnectedBot,
  QqBridgeGroupItem,
  QqBridgeGroupsResponse,
  QqBridgeMode,
  QqBridgeRotateTokenResponse,
  QqBridgeRuntime,
  QqBridgeRuntimeStats,
  QqBridgeStatusResponse,
  QqBridgeTestSendPayload,
  QqBridgeTestSendResponse,
  QqMultiBotAccount,
} from '../lib/qqBridgeTypes';

function asRecord(val: unknown): Record<string, unknown> {
  return val && typeof val === 'object' && !Array.isArray(val)
    ? (val as Record<string, unknown>)
    : {};
}

function asTrimmedString(val: unknown, fallback = ''): string {
  if (typeof val === 'string') return val.trim();
  if (typeof val === 'number' && Number.isFinite(val)) return String(val);
  return fallback;
}

function asNullableString(val: unknown): string | null {
  if (typeof val !== 'string') return null;
  const trimmed = val.trim();
  return trimmed ? trimmed : null;
}

function asNonNegativeInt(val: unknown, fallback = 0): number {
  const num =
    typeof val === 'number'
      ? val
      : typeof val === 'string' && val.trim()
        ? Number(val)
        : Number.NaN;
  if (!Number.isFinite(num)) return fallback;
  return Math.max(0, Math.round(num));
}

function asBool(val: unknown, fallback: boolean): boolean {
  if (val === undefined || val === null) return fallback;
  return Boolean(val);
}

function asMode(val: unknown): QqBridgeMode {
  return val === 'multi_bot' ? 'multi_bot' : 'single_bot';
}

function normalizeStringList(raw: unknown): string[] {
  if (!Array.isArray(raw)) return [];
  const out: string[] = [];
  const seen = new Set<string>();
  for (const item of raw) {
    const cleaned = asTrimmedString(item);
    if (cleaned && !seen.has(cleaned)) {
      seen.add(cleaned);
      out.push(cleaned);
    }
  }
  return out;
}

function normalizeStringMap(raw: unknown): Record<string, string> {
  const obj = asRecord(raw);
  const out: Record<string, string> = {};
  for (const [k, v] of Object.entries(obj)) {
    const key = k.trim();
    const val = asTrimmedString(v);
    if (key && val) {
      out[key] = val;
    }
  }
  return out;
}

function normalizeMultiBotAccounts(raw: unknown): QqMultiBotAccount[] {
  if (!Array.isArray(raw)) return [];
  const out: QqMultiBotAccount[] = [];
  for (const item of raw) {
    const rec = asRecord(item);
    const characterId = asTrimmedString(rec.character_id);
    if (!characterId) continue;
    out.push({
      character_id: characterId,
      bot_qq: asTrimmedString(rec.bot_qq),
      enabled: asBool(rec.enabled, true),
    });
  }
  return out;
}

export function normalizeQqBridgeConfig(rawInput: unknown): QqBridgeConfig {
  const raw = asRecord(rawInput);
  return {
    enabled: asBool(raw.enabled, DEFAULT_QQ_BRIDGE_CONFIG.enabled),
    mode: asMode(raw.mode),
    owner_qq_ids: normalizeStringList(raw.owner_qq_ids),
    has_access_token: asBool(raw.has_access_token, false),
    access_token_hint: asNullableString(raw.access_token_hint),
    single_bot_qq: asTrimmedString(raw.single_bot_qq),
    single_dm_group_map: normalizeStringMap(raw.single_dm_group_map),
    single_group_id: asTrimmedString(raw.single_group_id),
    single_default_char_id: asTrimmedString(raw.single_default_char_id),
    single_allow_private_switch: asBool(
      raw.single_allow_private_switch,
      DEFAULT_QQ_BRIDGE_CONFIG.single_allow_private_switch,
    ),
    multi_bot_accounts: normalizeMultiBotAccounts(raw.multi_bot_accounts),
    multi_group_id: asTrimmedString(raw.multi_group_id),
    multi_fallback_bot_qq: asTrimmedString(raw.multi_fallback_bot_qq),
    receive_images: asBool(raw.receive_images, DEFAULT_QQ_BRIDGE_CONFIG.receive_images),
    send_images: asBool(raw.send_images, DEFAULT_QQ_BRIDGE_CONFIG.send_images),
    send_voice: asBool(raw.send_voice, DEFAULT_QQ_BRIDGE_CONFIG.send_voice),
    suppress_ntfy_on_delivered: asBool(
      raw.suppress_ntfy_on_delivered,
      DEFAULT_QQ_BRIDGE_CONFIG.suppress_ntfy_on_delivered,
    ),
    bypass_same_room_guard: asBool(
      raw.bypass_same_room_guard,
      DEFAULT_QQ_BRIDGE_CONFIG.bypass_same_room_guard,
    ),
    require_at_in_group: asBool(
      raw.require_at_in_group,
      DEFAULT_QQ_BRIDGE_CONFIG.require_at_in_group,
    ),
    prefix_in_group: asBool(raw.prefix_in_group, DEFAULT_QQ_BRIDGE_CONFIG.prefix_in_group),
    prefix_in_dm: asBool(raw.prefix_in_dm, DEFAULT_QQ_BRIDGE_CONFIG.prefix_in_dm),
  };
}

function normalizeConnectedBot(rawInput: unknown): QqBridgeConnectedBot | null {
  const raw = asRecord(rawInput);
  const botQq = asTrimmedString(raw.bot_qq);
  if (!botQq) return null;
  return {
    bot_qq: botQq,
    nickname: asTrimmedString(raw.nickname),
    connected_at: asTrimmedString(raw.connected_at),
    last_heartbeat_at: asTrimmedString(raw.last_heartbeat_at),
    remote_addr: asNullableString(raw.remote_addr),
  };
}

function normalizeRuntimeStats(rawInput: unknown): QqBridgeRuntimeStats {
  const raw = asRecord(rawInput);
  return {
    inbound_messages: asNonNegativeInt(raw.inbound_messages),
    outbound_messages: asNonNegativeInt(raw.outbound_messages),
    outbound_images: asNonNegativeInt(raw.outbound_images),
    outbound_voices: asNonNegativeInt(raw.outbound_voices),
    last_error: asNullableString(raw.last_error),
    last_error_at: asNullableString(raw.last_error_at),
  };
}

export function normalizeQqBridgeRuntime(rawInput: unknown): QqBridgeRuntime {
  const raw = asRecord(rawInput);
  const connectedBots = Array.isArray(raw.connected_bots)
    ? raw.connected_bots
        .map(normalizeConnectedBot)
        .filter((item): item is QqBridgeConnectedBot => item !== null)
    : [];

  return {
    connected_bots: connectedBots,
    active_single_dm_char_id: asTrimmedString(raw.active_single_dm_char_id),
    stats: raw.stats ? normalizeRuntimeStats(raw.stats) : { ...DEFAULT_QQ_BRIDGE_RUNTIME.stats },
  };
}

export function normalizeQqBridgeConfigResponse(rawInput: unknown): QqBridgeConfigResponse {
  const raw = asRecord(rawInput);
  return {
    config: normalizeQqBridgeConfig(raw.config ?? raw),
    ws_endpoint_path: asTrimmedString(raw.ws_endpoint_path, DEFAULT_QQ_WS_ENDPOINT_PATH),
    runtime: normalizeQqBridgeRuntime(raw.runtime),
  };
}

export function normalizeQqBridgeStatusResponse(rawInput: unknown): QqBridgeStatusResponse {
  const raw = asRecord(rawInput);
  return {
    enabled: asBool(raw.enabled, false),
    mode: asMode(raw.mode),
    ws_endpoint_path: asTrimmedString(raw.ws_endpoint_path, DEFAULT_QQ_WS_ENDPOINT_PATH),
    runtime: normalizeQqBridgeRuntime(raw.runtime),
  };
}

export function normalizeQqBridgeGroupsResponse(rawInput: unknown): QqBridgeGroupsResponse {
  const raw = asRecord(rawInput);
  const groups: QqBridgeGroupItem[] = Array.isArray(raw.groups)
    ? raw.groups
        .map((item) => {
          const rec = asRecord(item);
          const groupId = asTrimmedString(rec.group_id);
          if (!groupId) return null;
          return {
            group_id: groupId,
            group_name: asTrimmedString(rec.group_name) || `群 ${groupId}`,
            member_count: asNonNegativeInt(rec.member_count),
          };
        })
        .filter((item): item is QqBridgeGroupItem => item !== null)
    : [];

  return {
    bot_qq: asTrimmedString(raw.bot_qq),
    groups,
  };
}

export async function getQqBridgeConfig(): Promise<QqBridgeConfigResponse> {
  const raw = await apiRequest<unknown>('/api/qq-bridge/config');
  return normalizeQqBridgeConfigResponse(raw);
}

export async function updateQqBridgeConfig(
  payload: QqBridgeConfigUpdatePayload,
): Promise<QqBridgeConfigResponse> {
  const raw = await apiRequest<unknown>('/api/qq-bridge/config', {
    method: 'PUT',
    body: JSON.stringify(payload),
  });
  return normalizeQqBridgeConfigResponse(raw);
}

export async function rotateQqBridgeToken(): Promise<QqBridgeRotateTokenResponse> {
  const raw = await apiRequest<unknown>('/api/qq-bridge/token/rotate', {
    method: 'POST',
  });
  const rec = asRecord(raw);
  return {
    access_token: asTrimmedString(rec.access_token),
    access_token_hint: asNullableString(rec.access_token_hint),
    has_access_token: asBool(rec.has_access_token, Boolean(asTrimmedString(rec.access_token))),
  };
}

export async function getQqBridgeStatus(): Promise<QqBridgeStatusResponse> {
  const raw = await apiRequest<unknown>('/api/qq-bridge/status');
  return normalizeQqBridgeStatusResponse(raw);
}

export async function getQqBridgeGroups(botQq?: string | null): Promise<QqBridgeGroupsResponse> {
  const cleaned = botQq?.trim();
  const path = cleaned
    ? `/api/qq-bridge/groups?bot_qq=${encodeURIComponent(cleaned)}`
    : '/api/qq-bridge/groups';
  const raw = await apiRequest<unknown>(path);
  return normalizeQqBridgeGroupsResponse(raw);
}

export async function sendQqBridgeTestMessage(
  payload: QqBridgeTestSendPayload,
): Promise<QqBridgeTestSendResponse> {
  const raw = await apiRequest<unknown>('/api/qq-bridge/test-send', {
    method: 'POST',
    body: JSON.stringify(payload),
  });
  const rec = asRecord(raw);
  return {
    ok: asBool(rec.ok, false),
    bot_qq: asTrimmedString(rec.bot_qq),
    qq_message_id: asNullableString(rec.qq_message_id),
  };
}

export const qqBridgeApi = {
  getConfig: getQqBridgeConfig,
  updateConfig: updateQqBridgeConfig,
  rotateToken: rotateQqBridgeToken,
  getStatus: getQqBridgeStatus,
  getGroups: getQqBridgeGroups,
  sendTestMessage: sendQqBridgeTestMessage,
};
