export interface PhoneContactSortEntry<T> {
  item: T;
  unreadCount: number;
  hasProactiveHint: boolean;
  sameRoom: boolean;
  lastMessageAt: string | null | undefined;
}

export type GroupSectionPlacement = 'hidden' | 'pinned_top' | 'separate_section';

export interface ResolveGroupPlacementInput {
  enabledCharacterCount: number;
  groupUnreadCount: number;
}

export interface ContactLocationInput {
  placeName?: string | null;
  roomName?: string | null;
  worldName?: string;
}

export interface BuildContactPreviewInput {
  sameRoom: boolean;
  proactivePreview?: string | null;
  summaryHasMessage: boolean;
  summarySenderType?: string | null;
  summaryExcerpt?: string | null;
  loadingSummaries: boolean;
  activityText?: string | null;
  shortBio?: string | null;
}

export interface ContactPreviewResult {
  prefix?: string;
  text: string;
  isMutedFallback: boolean;
}

const ISO_TIMESTAMP_RE =
  /^(\d{4})-(\d{2})-(\d{2})(?:[T ](\d{2}):(\d{2})(?::(\d{2})(?:\.(\d+))?)?(?:([Zz])|([+-])(\d{2}):?(\d{2}))?)?$/;

export function normalizeUnreadCount(count: unknown): number {
  if (typeof count !== 'number' || !Number.isFinite(count) || count <= 0) {
    return 0;
  }
  return Math.floor(count);
}

/**
 * Strictly parses an ISO-8601-like timestamp string into UTC epoch milliseconds.
 * Rejects empty strings, garbage values, impossible calendar dates (e.g. Feb 30),
 * and out-of-range time components.
 */
export function parsePhoneTimestampMs(raw: string | null | undefined): number | null {
  if (typeof raw !== 'string') return null;
  const trimmed = raw.trim();
  if (!trimmed) return null;

  const match = ISO_TIMESTAMP_RE.exec(trimmed);
  if (!match) return null;

  const year = Number(match[1]);
  const month = Number(match[2]);
  const day = Number(match[3]);
  if (month < 1 || month > 12 || day < 1 || day > 31) return null;

  const calendarCheck = new Date(Date.UTC(year, month - 1, day));
  if (
    calendarCheck.getUTCFullYear() !== year ||
    calendarCheck.getUTCMonth() !== month - 1 ||
    calendarCheck.getUTCDate() !== day
  ) {
    return null;
  }

  if (match[4] !== undefined) {
    const hour = Number(match[4]);
    const minute = Number(match[5]);
    const second = match[6] !== undefined ? Number(match[6]) : 0;
    if (hour > 23 || minute > 59 || second > 59) return null;
  }

  if (match[9] !== undefined) {
    const tzHour = Number(match[10]);
    const tzMinute = Number(match[11]);
    if (tzHour > 23 || tzMinute > 59) return null;
  }

  let normalized = trimmed.replace(' ', 'T').replace(/z$/, 'Z');
  if (match[9] !== undefined && !/[+-]\d{2}:\d{2}$/.test(normalized)) {
    normalized = normalized.replace(/([+-]\d{2})(\d{2})$/, '$1:$2');
  }

  const ms = Date.parse(normalized);
  return Number.isFinite(ms) ? ms : null;
}

/**
 * Returns the candidate timestamp string representing the latest valid instant,
 * or null if none of the candidates are valid timestamps.
 */
export function pickLatestPhoneTimestamp(
  ...candidates: ReadonlyArray<string | null | undefined>
): string | null {
  let bestRaw: string | null = null;
  let bestMs: number | null = null;

  for (const candidate of candidates) {
    const ms = parsePhoneTimestampMs(candidate);
    if (ms === null) continue;
    if (bestMs === null || ms > bestMs) {
      bestMs = ms;
      bestRaw = candidate!.trim();
    }
  }

  return bestRaw;
}

/**
 * Whether a contact row should be prioritized in the attention tier.
 * Unread counts always take priority (even if the character is currently in the same room,
 * so unread red badges are never buried). A live proactive hint only applies while remote.
 */
export function hasContactAttention(input: {
  unreadCount: number;
  hasProactiveHint: boolean;
  sameRoom: boolean;
}): boolean {
  if (normalizeUnreadCount(input.unreadCount) > 0) return true;
  return !input.sameRoom && Boolean(input.hasProactiveHint);
}

/**
 * Stably sorts phone contacts by:
 * 1. Attention tier first (unreadCount > 0, or active proactive hint while not in same room)
 * 2. Latest valid message timestamp descending (contacts with messages before those without)
 * 3. Original array order ascending
 */
export function sortPhoneContacts<T>(
  entries: readonly PhoneContactSortEntry<T>[],
): PhoneContactSortEntry<T>[] {
  const keyed = entries.map((entry, originalIndex) => ({
    entry,
    originalIndex,
    attention: hasContactAttention({
      unreadCount: entry.unreadCount,
      hasProactiveHint: entry.hasProactiveHint,
      sameRoom: entry.sameRoom,
    }),
    lastMessageMs: parsePhoneTimestampMs(entry.lastMessageAt),
  }));

  keyed.sort((a, b) => {
    if (a.attention !== b.attention) {
      return a.attention ? -1 : 1;
    }

    if (a.lastMessageMs !== b.lastMessageMs) {
      if (a.lastMessageMs === null) return 1;
      if (b.lastMessageMs === null) return -1;
      return b.lastMessageMs - a.lastMessageMs;
    }

    return a.originalIndex - b.originalIndex;
  });

  return keyed.map((k) => k.entry);
}

/**
 * Determines where the multi-character group chat card should be placed:
 * - hidden: fewer than 2 enabled characters
 * - pinned_top: group chat has unread messages -> pin above private contacts
 * - separate_section: 2+ characters with no group unread -> standalone group section
 */
export function resolveGroupSectionPlacement(
  input: ResolveGroupPlacementInput,
): GroupSectionPlacement {
  if (!Number.isFinite(input.enabledCharacterCount) || input.enabledCharacterCount < 2) {
    return 'hidden';
  }
  if (normalizeUnreadCount(input.groupUnreadCount) > 0) {
    return 'pinned_top';
  }
  return 'separate_section';
}

export function formatContactLocation(input: ContactLocationInput): string {
  const place = input.placeName?.trim() || '';
  const room = input.roomName?.trim() || '';
  if (place && room) {
    return place === room ? place : `${place} · ${room}`;
  }
  if (room) return room;
  if (place) return place;
  return input.worldName?.trim() || '小镇';
}

export function buildContactPreview(input: BuildContactPreviewInput): ContactPreviewResult {
  const cleanedExcerpt = input.summaryExcerpt?.trim() || '';
  const summaryLine = input.summaryHasMessage
    ? input.summarySenderType === 'user'
      ? `你：${cleanedExcerpt || '[图片]'}`
      : cleanedExcerpt || '[图片]'
    : '';

  if (input.sameRoom) {
    if (summaryLine) {
      return {
        prefix: '私聊记录',
        text: summaryLine,
        isMutedFallback: false,
      };
    }
    return {
      text: '查看私聊记录 · 当前同处一室',
      isMutedFallback: true,
    };
  }

  const proactiveLine = input.proactivePreview?.trim() || '';
  if (proactiveLine) {
    return { text: proactiveLine, isMutedFallback: false };
  }
  if (summaryLine) {
    return { text: summaryLine, isMutedFallback: false };
  }
  if (input.loadingSummaries) {
    return { text: '加载最近消息…', isMutedFallback: true };
  }

  const activity = input.activityText?.trim() || '';
  if (activity) {
    return { text: activity, isMutedFallback: true };
  }
  const bio = input.shortBio?.trim() || '';
  if (bio) {
    return { text: bio, isMutedFallback: true };
  }
  return { text: '点击开启手机私聊', isMutedFallback: true };
}
