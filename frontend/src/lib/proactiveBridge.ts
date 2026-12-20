import { townWs } from './ws';
import { normalizePhoneRoomKey, useAppStore, type PushToastInput } from '../stores/appStore';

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

export interface InPersonProactiveMessagePayload {
  room_id: string;
  room_key: string;
  room_name?: string;
  character_id: string;
  character_name?: string;
  message_id: number | null;
  content: string;
  tv_share_title?: string;
  tv_share_room_name?: string;
  has_tv_share: boolean;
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

const parseRecord = (v: unknown): Record<string, unknown> | null => {
  const direct = readRecord(v);
  if (direct) return direct;
  if (typeof v === 'string' && v.trim()) {
    try {
      return readRecord(JSON.parse(v));
    } catch {
      return null;
    }
  }
  return null;
};

const isTruthyFlag = (v: unknown): boolean =>
  v === true || v === 1 || v === '1' || v === 'true';

const compactToastSnippet = (raw: string, maxLen = 36): string => {
  const cleaned = raw.replace(/\s+/g, ' ').trim();
  if (!cleaned) return '';
  return cleaned.length > maxLen ? `${cleaned.slice(0, maxLen)}…` : cleaned;
};

function normalizeInPersonRoomId(raw: string): string {
  const cleaned = raw.trim();
  if (!cleaned) return '';
  return cleaned.startsWith('room:') ? cleaned.slice('room:'.length).trim() : cleaned;
}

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

export function extractInPersonProactiveMessage(
  raw: Record<string, unknown>,
): InPersonProactiveMessagePayload | null {
  const inner = readRecord(raw.payload) ?? raw;
  const nestedMessage = readRecord(raw.message ?? inner.message);
  const rawRoomKey = String(
    raw.room_key ?? inner.room_key ?? nestedMessage?.room_key ?? '',
  ).trim();
  const channel = String(
    raw.channel ?? inner.channel ?? nestedMessage?.channel ?? '',
  ).trim();

  const isPhoneChannel =
    channel === 'phone' ||
    rawRoomKey === 'phone:group' ||
    rawRoomKey.startsWith('phone:dm:');
  if (isPhoneChannel) return null;

  const isInPersonChannel = channel === 'in_person' || rawRoomKey.startsWith('room:');
  if (!isInPersonChannel) return null;

  const senderType = String(
    raw.sender_type ?? inner.sender_type ?? nestedMessage?.sender_type ?? '',
  ).trim();
  if (senderType !== 'character') return null;

  if (raw.recalled_at || inner.recalled_at || nestedMessage?.recalled_at) return null;

  const rawProactive = raw.is_proactive ?? inner.is_proactive ?? nestedMessage?.is_proactive;
  if (!isTruthyFlag(rawProactive)) return null;

  const meta = parseRecord(
    raw.metadata ?? inner.metadata ?? nestedMessage?.metadata ?? nestedMessage?.metadata_json,
  );
  const tvShare = readRecord(meta?.tv_share);
  const tvShareTitle = readStr(tvShare?.title);
  const tvShareRoomName = readStr(tvShare?.tv_room_name);
  const hasTvShare = Boolean(
    tvShare && (readStr(tvShare.source_url) || readStr(tvShare.bvid) || tvShareTitle),
  );

  const rawRoomId =
    readStr(raw.room_id ?? inner.room_id ?? nestedMessage?.room_id) ??
    (rawRoomKey.startsWith('room:') ? rawRoomKey.slice('room:'.length).trim() : undefined) ??
    readStr(tvShare?.tv_room_id) ??
    '';
  const roomId = normalizeInPersonRoomId(rawRoomId);
  if (!roomId) return null;

  const characterId = String(
    raw.character_id ?? inner.character_id ?? nestedMessage?.sender_id ?? '',
  ).trim();
  const rawContent = nestedMessage?.content ?? raw.content ?? inner.content;

  return {
    room_id: roomId,
    room_key: rawRoomKey || `room:${roomId}`,
    room_name: readStr(raw.room_name ?? inner.room_name ?? nestedMessage?.room_name),
    character_id: characterId,
    character_name: readStr(
      raw.character_name ?? inner.character_name ?? nestedMessage?.sender_name,
    ),
    message_id: parsePositiveInt(raw.message_id ?? inner.message_id ?? nestedMessage?.id),
    content: typeof rawContent === 'string' ? rawContent.trim() : '',
    tv_share_title: tvShareTitle,
    tv_share_room_name: tvShareRoomName,
    has_tv_share: hasTvShare,
  };
}

export function resolveInPersonRoomName(
  roomId: string,
  places: ReadonlyArray<{ rooms?: ReadonlyArray<{ id: string; name: string }> }>,
  characters?: ReadonlyArray<{ room_id?: string | null; room_name?: string | null }>,
  fallbackRoomName?: string,
): string {
  const normalizedId = normalizeInPersonRoomId(roomId);
  if (normalizedId) {
    for (const place of places) {
      const matched = place.rooms?.find((room) => room.id === normalizedId);
      if (matched?.name?.trim()) {
        return matched.name.trim();
      }
    }
    if (characters) {
      const charInRoom = characters.find(
        (c) => c.room_id === normalizedId && typeof c.room_name === 'string' && c.room_name.trim(),
      );
      if (charInRoom?.room_name?.trim()) {
        return charInRoom.room_name.trim();
      }
    }
  }
  const fallback = fallbackRoomName?.trim();
  return fallback || '房间里';
}

export function buildInPersonProactiveToast(
  parsed: InPersonProactiveMessagePayload,
  senderLabel: string,
  roomName: string,
): PushToastInput {
  const safeSender = senderLabel.trim() || '她';
  const safeRoom = roomName.trim() || '房间里';
  const actionTo = `/room/${encodeURIComponent(parsed.room_id)}`;

  if (parsed.has_tv_share) {
    const snippet = compactToastSnippet(parsed.tv_share_title || parsed.content);
    return {
      type: 'info',
      message: snippet
        ? `${safeSender}在${safeRoom}给你分享了视频：${snippet}`
        : `${safeSender}在${safeRoom}给你分享了一个视频`,
      actionLabel: '去一起看',
      actionTo,
    };
  }

  const snippet = compactToastSnippet(parsed.content);
  return {
    type: 'info',
    message: snippet
      ? `${safeSender}在${safeRoom}跟你打招呼：${snippet}`
      : `${safeSender}在${safeRoom}跟你打招呼`,
    actionLabel: '去聊天',
    actionTo,
  };
}

export const isTestOnlyProactivePush = (parsed: ProactivePushPayload): boolean =>
  parsed.intent === 'test_push' && parsed.message_id === null;

const activePhoneRoomTokens = new Map<symbol, string>();
const activeInPersonRoomTokens = new Map<symbol, string>();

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

/** Register an active in-person room chat screen (`/room/<roomId>`). */
export function registerActiveInPersonRoom(roomId: string): () => void {
  const normalized = normalizeInPersonRoomId(roomId);
  if (!normalized) return () => {};
  const token = Symbol('active-in-person-room');
  activeInPersonRoomTokens.set(token, normalized);
  return () => {
    activeInPersonRoomTokens.delete(token);
  };
}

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

export function isViewingInPersonRoom(roomId: string): boolean {
  const normalizedTarget = normalizeInPersonRoomId(roomId);
  if (!normalizedTarget) return false;
  for (const activeId of activeInPersonRoomTokens.values()) {
    if (activeId === normalizedTarget) return true;
  }
  const path = getNormalizedPathname();
  if (!path) return false;
  return path === `/room/${normalizedTarget}`;
}

function resolvePhoneActionRoute(roomKey: string, charId?: string): string {
  if (roomKey === 'phone:group') return '/phone/group';
  const dmCharId =
    charId ||
    (roomKey.startsWith('phone:dm:') ? roomKey.slice('phone:dm:'.length) : '');
  return dmCharId ? `/phone/${encodeURIComponent(dmCharId)}` : '/phone';
}

const GLOBAL_PROACTIVE_BRIDGE_UNSUB_KEY = '__rp_town_proactive_push_bridge_unsub__';
const OBSERVED_MESSAGE_ID_LIMIT = 256;
const UNREAD_CLAIMED_MESSAGE_ID_LIMIT = 256;
const TOASTED_MESSAGE_ID_LIMIT = 256;

function addBoundedMessageId(set: Set<number>, messageId: number, limit: number): void {
  if (set.has(messageId)) {
    set.delete(messageId);
  }
  set.add(messageId);
  while (set.size > limit) {
    const oldest = set.values().next().value;
    if (oldest === undefined) break;
    set.delete(oldest);
  }
}

/**
 * Mount global WS phone unread & proactive toast bridge (idempotent):
 * - `proactive.push`: increments unread for `phone:dm:<charId>` / `phone:group` when away + shows toast
 * - `message.new` (phone): increments unread for phone character replies received while user is on another screen
 * - `message.new` (in_person proactive): shows an in-app toast when user is not viewing that room (never touches phone unread)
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
  let lastInPersonFallbackKey = '';
  let lastInPersonFallbackAt = 0;
  const observedMessageIds = new Set<number>();
  const unreadClaimedMessageIds = new Set<number>();
  const toastedMessageIds = new Set<number>();

  const markObservedMessageId = (messageId: number | null): void => {
    if (messageId === null) return;
    addBoundedMessageId(observedMessageIds, messageId, OBSERVED_MESSAGE_ID_LIMIT);
  };

  const isObservedMessageId = (messageId: number | null): boolean =>
    messageId !== null && observedMessageIds.has(messageId);

  const claimUnreadMessageId = (messageId: number | null): boolean => {
    if (messageId === null) return true;
    if (observedMessageIds.has(messageId)) return false;
    if (unreadClaimedMessageIds.has(messageId)) return false;
    addBoundedMessageId(unreadClaimedMessageIds, messageId, UNREAD_CLAIMED_MESSAGE_ID_LIMIT);
    return true;
  };

  const claimToastedMessageId = (messageId: number | null): boolean => {
    if (messageId === null) return true;
    if (observedMessageIds.has(messageId)) return false;
    if (toastedMessageIds.has(messageId)) return false;
    addBoundedMessageId(toastedMessageIds, messageId, TOASTED_MESSAGE_ID_LIMIT);
    return true;
  };

  const buildInPersonFallbackKey = (parsed: InPersonProactiveMessagePayload): string =>
    `${parsed.room_id}:${parsed.character_id}:${parsed.has_tv_share ? 'tv' : 'hi'}:${(parsed.tv_share_title || parsed.content).slice(0, 48)}`;

  const claimInPersonToast = (parsed: InPersonProactiveMessagePayload): boolean => {
    if (parsed.message_id !== null) {
      return claimToastedMessageId(parsed.message_id);
    }
    const fallbackKey = buildInPersonFallbackKey(parsed);
    const now = Date.now();
    if (fallbackKey === lastInPersonFallbackKey && now - lastInPersonFallbackAt < 3000) {
      return false;
    }
    lastInPersonFallbackKey = fallbackKey;
    lastInPersonFallbackAt = now;
    return true;
  };

  const unsubWs = townWs.subscribeTypes(['proactive.push', 'message.new'], (msg) => {
    const state = useAppStore.getState();
    if (state.authStatus !== 'authenticated') return;

    if (msg.type === 'proactive.push') {
      const parsed = extractProactivePushPayload(msg);
      if (!parsed) return;
      const testOnly = isTestOnlyProactivePush(parsed);
      if (!testOnly) {
        if (isViewingPhoneRoom(parsed.room_key, parsed.character_id)) {
          markObservedMessageId(parsed.message_id);
          return;
        }
        if (isObservedMessageId(parsed.message_id)) {
          return;
        }
      }

      if (!testOnly && parsed.message_id !== null) {
        if (!claimToastedMessageId(parsed.message_id)) return;
      } else {
        const dedupeKey =
          parsed.msg_id ??
          (parsed.record_id !== null ? `rec:${parsed.record_id}` : null) ??
          `${parsed.room_key}:${parsed.preview.slice(0, 48)}`;
        const now = Date.now();
        if (dedupeKey && dedupeKey === lastToastKey && now - lastToastAt < 3000) return;
        lastToastKey = dedupeKey;
        lastToastAt = now;
      }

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

      if (isPhoneChannel) {
        const senderType = String(
          msg.sender_type ?? inner.sender_type ?? nestedMessage?.sender_type ?? '',
        ).trim();
        if (senderType !== 'character') return;
        if (msg.recalled_at || inner.recalled_at || nestedMessage?.recalled_at) return;

        const charId = String(
          msg.character_id ?? inner.character_id ?? nestedMessage?.sender_id ?? '',
        ).trim();
        const targetRoomKey = normalizePhoneRoomKey(
          rawRoomKey || (charId ? `phone:dm:${charId}` : ''),
        );
        if (!targetRoomKey) return;

        const messageId = parsePositiveInt(
          msg.message_id ?? inner.message_id ?? nestedMessage?.id,
        );
        if (isViewingPhoneRoom(targetRoomKey, charId)) {
          markObservedMessageId(messageId);
          return;
        }
        if (isObservedMessageId(messageId)) return;
        if (!claimUnreadMessageId(messageId)) return;
        state.incrementPhoneUnread(targetRoomKey);
        return;
      }

      const inPerson = extractInPersonProactiveMessage(msg);
      if (!inPerson) return;
      if (isViewingInPersonRoom(inPerson.room_id)) {
        if (inPerson.message_id !== null) {
          markObservedMessageId(inPerson.message_id);
        } else {
          lastInPersonFallbackKey = buildInPersonFallbackKey(inPerson);
          lastInPersonFallbackAt = Date.now();
        }
        return;
      }
      if (!claimInPersonToast(inPerson)) return;

      const senderLabel =
        inPerson.character_name ||
        state.characters.find((c) => c.id === inPerson.character_id)?.name ||
        '她';
      const roomName = resolveInPersonRoomName(
        inPerson.room_id,
        state.places,
        state.characters,
        inPerson.room_name || inPerson.tv_share_room_name,
      );
      state.pushToast(buildInPersonProactiveToast(inPerson, senderLabel, roomName));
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
