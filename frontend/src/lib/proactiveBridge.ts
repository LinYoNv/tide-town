import { townWs } from './ws';
import { normalizePhoneRoomKey, useAppStore } from '../stores/appStore';

export interface ProactivePushPayload {
  character_id: string;
  character_name?: string;
  message_id: number | null;
  record_id: number | null;
  msg_id?: string;
  room_key: string;
  intent?: string;
  preview: string;
}

const parsePositiveInt = (val: unknown): number | null => {
  if (typeof val === 'number' && Number.isInteger(val) && val > 0) return val;
  if (typeof val === 'string' && /^\d+$/.test(val.trim())) {
    const n = Number.parseInt(val.trim(), 10);
    return n > 0 ? n : null;
  }
  return null;
};

const readStr = (v: unknown): string | undefined =>
  typeof v === 'string' && v.trim() ? v.trim() : undefined;

const readRecord = (v: unknown): Record<string, unknown> | null =>
  v && typeof v === 'object' && !Array.isArray(v) ? (v as Record<string, unknown>) : null;

export function extractProactivePushPayload(raw: Record<string, unknown>): ProactivePushPayload | null {
  const inner = readRecord(raw.payload) ?? raw;
  const characterId = String(raw.character_id ?? inner.character_id ?? '').trim();
  const rawRoomKey = String(raw.room_key ?? inner.room_key ?? '').trim();
  const roomKey = normalizePhoneRoomKey(rawRoomKey || (characterId ? `phone:dm:${characterId}` : ''));
  if (!characterId && !roomKey) return null;
  const rawBody = raw.body ?? inner.body ?? raw.content ?? inner.content;
  return {
    character_id: characterId,
    character_name: readStr(raw.character_name ?? inner.character_name),
    message_id: parsePositiveInt(raw.message_id ?? inner.message_id),
    record_id: parsePositiveInt(raw.record_id ?? inner.record_id),
    msg_id: readStr(raw.msg_id ?? inner.msg_id),
    room_key: roomKey,
    intent: readStr(raw.intent ?? inner.intent),
    preview: typeof rawBody === 'string' ? rawBody.trim() : '',
  };
}

export const isTestOnlyProactivePush = (parsed: ProactivePushPayload): boolean =>
  parsed.intent === 'test_push' && parsed.message_id === null;

const activePhoneRoomTokens = new Map<symbol, string>();

/** Register an active phone DM (`phone:dm:<charId>`) or group (`phone:group`) screen. */
export function registerActiveProactiveDm(roomKey: string): () => void {
  const normalized = normalizePhoneRoomKey(roomKey);
  if (!normalized) return () => {};
  const token = Symbol('active-phone-room');
  activePhoneRoomTokens.set(token, normalized);
  return () => {
    activePhoneRoomTokens.delete(token);
  };
}

/** Semantic alias for registering either a phone DM or `phone:group` active room. */
export const registerActivePhoneRoom = registerActiveProactiveDm;

function getNormalizedPathname(): string {
  if (typeof window === 'undefined') return '';
  try {
    return decodeURIComponent(window.location.pathname).replace(/\/+$/, '');
  } catch {
    return window.location.pathname.replace(/\/+$/, '');
  }
}

function isViewingPhoneRoom(roomKey: string, charId?: string): boolean {
  const normalizedTarget = normalizePhoneRoomKey(roomKey || (charId ? `phone:dm:${charId}` : ''));
  if (!normalizedTarget) return false;
  for (const activeKey of activePhoneRoomTokens.values()) {
    if (activeKey === normalizedTarget) return true;
  }
  const path = getNormalizedPathname();
  if (!path) return false;
  if (normalizedTarget === 'phone:group') {
    return path === '/phone/group';
  }
  if (normalizedTarget.startsWith('phone:dm:')) {
    const dmCharId = normalizedTarget.slice('phone:dm:'.length);
    return Boolean(dmCharId) && path === `/phone/${dmCharId}`;
  }
  return false;
}

function resolvePhoneActionRoute(roomKey: string, charId?: string): string {
  if (roomKey === 'phone:group') return '/phone/group';
  const dmCharId =
    charId ||
    (roomKey.startsWith('phone:dm:') ? roomKey.slice('phone:dm:'.length) : '');
  return dmCharId ? `/phone/${encodeURIComponent(dmCharId)}` : '/phone';
}

const GLOBAL_PROACTIVE_BRIDGE_UNSUB_KEY = '__rp_town_proactive_push_bridge_unsub__';
const SEEN_UNREAD_MESSAGE_ID_LIMIT = 64;

/**
 * Mount global WS phone unread & proactive toast bridge (idempotent):
 * - `proactive.push`: increments unread for `phone:dm:<charId>` / `phone:group` when away + shows toast
 * - `message.new`: increments unread for phone character replies received while user is on another screen
 * - `visibilitychange` (visible) & WS reconnect: refreshes authoritative server unread counts
 */
export function installGlobalProactivePushBridge(): () => void {
  if (typeof window === 'undefined') return () => {};
  const g = globalThis as Record<string, unknown>;
  if (typeof g[GLOBAL_PROACTIVE_BRIDGE_UNSUB_KEY] === 'function') {
    (g[GLOBAL_PROACTIVE_BRIDGE_UNSUB_KEY] as () => void)();
  }

  let lastToastKey = '';
  let lastToastAt = 0;
  const seenUnreadMessageIds = new Set<number>();

  const claimUnreadMessageId = (messageId: number | null): boolean => {
    if (messageId === null) return true;
    if (seenUnreadMessageIds.has(messageId)) return false;
    seenUnreadMessageIds.add(messageId);
    if (seenUnreadMessageIds.size > SEEN_UNREAD_MESSAGE_ID_LIMIT) {
      const oldest = seenUnreadMessageIds.values().next().value;
      if (oldest !== undefined) seenUnreadMessageIds.delete(oldest);
    }
    return true;
  };

  const unsubWs = townWs.subscribeTypes(['proactive.push', 'message.new'], (msg) => {
    const state = useAppStore.getState();
    if (state.authStatus !== 'authenticated') return;

    if (msg.type === 'proactive.push') {
      const parsed = extractProactivePushPayload(msg);
      if (!parsed) return;
      const testOnly = isTestOnlyProactivePush(parsed);
      if (!testOnly && isViewingPhoneRoom(parsed.room_key, parsed.character_id)) return;

      const dedupeKey =
        parsed.msg_id ??
        (parsed.message_id !== null ? `msg:${parsed.message_id}` : null) ??
        (parsed.record_id !== null ? `rec:${parsed.record_id}` : null) ??
        `${parsed.room_key}:${parsed.preview.slice(0, 48)}`;
      const now = Date.now();
      if (dedupeKey && dedupeKey === lastToastKey && now - lastToastAt < 3000) return;
      lastToastKey = dedupeKey;
      lastToastAt = now;

      if (!testOnly && parsed.room_key && claimUnreadMessageId(parsed.message_id)) {
        state.incrementPhoneUnread(parsed.room_key);
      }
      const senderLabel =
        parsed.character_name ||
        state.characters.find((c) => c.id === parsed.character_id)?.name ||
        '她';
      const snippet =
        parsed.preview.length > 36 ? `${parsed.preview.slice(0, 36)}…` : parsed.preview;
      state.pushToast({
        type: 'info',
        message: snippet
          ? `${senderLabel}发来了新消息：${snippet}`
          : `${senderLabel}发来了一条新消息`,
        actionLabel: '去查看',
        actionTo: resolvePhoneActionRoute(parsed.room_key, parsed.character_id),
      });
      return;
    }

    if (msg.type === 'message.new') {
      const inner = readRecord(msg.payload) ?? msg;
      const nestedMessage = readRecord(msg.message ?? inner.message);
      const rawRoomKey = String(
        msg.room_key ?? inner.room_key ?? nestedMessage?.room_key ?? '',
      ).trim();
      const channel = String(
        msg.channel ?? inner.channel ?? nestedMessage?.channel ?? '',
      ).trim();
      const isPhoneChannel =
        channel === 'phone' ||
        rawRoomKey === 'phone:group' ||
        rawRoomKey.startsWith('phone:dm:');
      if (!isPhoneChannel) return;

      const senderType = String(
        msg.sender_type ?? inner.sender_type ?? nestedMessage?.sender_type ?? '',
      ).trim();
      if (senderType !== 'character') return;
      if (nestedMessage?.recalled_at) return;

      const charId = String(
        msg.character_id ?? inner.character_id ?? nestedMessage?.sender_id ?? '',
      ).trim();
      const targetRoomKey = normalizePhoneRoomKey(
        rawRoomKey || (charId ? `phone:dm:${charId}` : ''),
      );
      if (!targetRoomKey) return;
      if (isViewingPhoneRoom(targetRoomKey, charId)) return;

      const messageId = parsePositiveInt(
        msg.message_id ?? inner.message_id ?? nestedMessage?.id,
      );
      if (!claimUnreadMessageId(messageId)) return;
      state.incrementPhoneUnread(targetRoomKey);
    }
  });

  const syncUnreadIfAuthenticated = () => {
    const state = useAppStore.getState();
    if (state.authStatus === 'authenticated') {
      void state.refreshPhoneUnread();
    }
  };

  const unsubReconnect = townWs.onReconnect(syncUnreadIfAuthenticated);

  const onVisibilityChange = () => {
    if (typeof document !== 'undefined' && document.visibilityState === 'visible') {
      syncUnreadIfAuthenticated();
    }
  };
  if (typeof document !== 'undefined') {
    document.addEventListener('visibilitychange', onVisibilityChange);
  }

  const cleanup = () => {
    unsubWs();
    unsubReconnect();
    if (typeof document !== 'undefined') {
      document.removeEventListener('visibilitychange', onVisibilityChange);
    }
    if (g[GLOBAL_PROACTIVE_BRIDGE_UNSUB_KEY] === cleanup) {
      delete g[GLOBAL_PROACTIVE_BRIDGE_UNSUB_KEY];
    }
  };
  g[GLOBAL_PROACTIVE_BRIDGE_UNSUB_KEY] = cleanup;
  return cleanup;
}
