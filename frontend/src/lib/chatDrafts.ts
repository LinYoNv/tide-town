/**
 * Pure helpers for chat room draft persistence, @-mention autocomplete detection,
 * and storybook natural-day date bookmarks.
 */

const DRAFT_STORAGE_PREFIX = 'rp_town_chat_draft:';
const PENDING_SEND_STORAGE_PREFIX = 'rp_town_chat_pending_send:';

export interface MinimalStorageLike {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
  removeItem(key: string): void;
}

export type PendingSendDraftStatus = 'inflight' | 'failed';

export interface PendingSendDraft {
  attemptId: string;
  text: string;
  status: PendingSendDraftStatus;
  errorMessage?: string;
  savedAt: number;
}

function resolveSessionStorage(storage?: MinimalStorageLike | null): MinimalStorageLike | null {
  if (storage !== undefined) return storage;
  try {
    if (typeof window !== 'undefined' && window.sessionStorage) {
      return window.sessionStorage;
    }
  } catch {
    // ignore storage access errors in restricted webviews
  }
  return null;
}

export function getChatDraftKey(roomKey: string): string {
  return `${DRAFT_STORAGE_PREFIX}${roomKey}`;
}

export function getPendingSendDraftKey(roomKey: string): string {
  return `${PENDING_SEND_STORAGE_PREFIX}${roomKey}`;
}

export function loadChatDraft(roomKey: string, storage?: MinimalStorageLike | null): string {
  if (!roomKey) return '';
  const store = resolveSessionStorage(storage);
  if (!store) return '';
  try {
    return store.getItem(getChatDraftKey(roomKey)) ?? '';
  } catch {
    return '';
  }
}

export function saveChatDraft(
  roomKey: string,
  text: string,
  storage?: MinimalStorageLike | null,
): boolean {
  if (!roomKey) return false;
  const store = resolveSessionStorage(storage);
  if (!store) return false;
  const key = getChatDraftKey(roomKey);
  try {
    if (!text) {
      store.removeItem(key);
    } else {
      // Preserve full user draft verbatim (never .trim(), never silently truncate).
      store.setItem(key, text);
    }
    return true;
  } catch (err) {
    if (storage === undefined && typeof console !== 'undefined') {
      console.warn('[chatDrafts] failed to persist chat draft in sessionStorage:', err);
    }
    return false;
  }
}

export function clearChatDraft(roomKey: string, storage?: MinimalStorageLike | null): void {
  saveChatDraft(roomKey, '', storage);
}

export function loadPendingSendDraft(
  roomKey: string,
  storage?: MinimalStorageLike | null,
): PendingSendDraft | null {
  if (!roomKey) return null;
  const store = resolveSessionStorage(storage);
  if (!store) return null;
  try {
    const raw = store.getItem(getPendingSendDraftKey(roomKey));
    if (!raw) return null;
    const parsed: unknown = JSON.parse(raw);
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
      return null;
    }
    const obj = parsed as Record<string, unknown>;
    if (
      typeof obj.attemptId !== 'string' ||
      !obj.attemptId ||
      typeof obj.text !== 'string' ||
      obj.text.length === 0 ||
      (obj.status !== 'inflight' && obj.status !== 'failed')
    ) {
      return null;
    }
    const savedAt =
      typeof obj.savedAt === 'number' && Number.isFinite(obj.savedAt) ? obj.savedAt : 0;
    const errorMessage =
      typeof obj.errorMessage === 'string' && obj.errorMessage.length > 0
        ? obj.errorMessage
        : undefined;
    return {
      attemptId: obj.attemptId,
      text: obj.text,
      status: obj.status,
      errorMessage,
      savedAt,
    };
  } catch {
    return null;
  }
}

export function savePendingSendDraft(
  roomKey: string,
  draft: PendingSendDraft,
  storage?: MinimalStorageLike | null,
): boolean {
  if (!roomKey) return false;
  const store = resolveSessionStorage(storage);
  if (!store) return false;
  const key = getPendingSendDraftKey(roomKey);
  try {
    if (!draft.text) {
      store.removeItem(key);
      return true;
    }
    // Preserve full verbatim user message until backend confirms user_saved.
    store.setItem(
      key,
      JSON.stringify({
        attemptId: draft.attemptId,
        text: draft.text,
        status: draft.status,
        ...(draft.errorMessage ? { errorMessage: draft.errorMessage } : {}),
        savedAt: draft.savedAt,
      }),
    );
    return true;
  } catch (err) {
    if (storage === undefined && typeof console !== 'undefined') {
      console.warn('[chatDrafts] failed to persist pending-send draft in sessionStorage:', err);
    }
    return false;
  }
}

export function clearPendingSendDraft(
  roomKey: string,
  expectedAttemptId?: string,
  storage?: MinimalStorageLike | null,
): boolean {
  if (!roomKey) return false;
  const store = resolveSessionStorage(storage);
  if (!store) return false;
  const key = getPendingSendDraftKey(roomKey);
  try {
    if (expectedAttemptId !== undefined) {
      const existing = loadPendingSendDraft(roomKey, store);
      if (existing && existing.attemptId !== expectedAttemptId) {
        return false;
      }
    }
    store.removeItem(key);
    return true;
  } catch (err) {
    if (storage === undefined && typeof console !== 'undefined') {
      console.warn('[chatDrafts] failed to clear pending-send draft in sessionStorage:', err);
    }
    return false;
  }
}

/**
 * Safely merges a recovered failed message with any newer draft the user already
 * started typing, preserving both strings verbatim (never .trim()).
 */
export function mergeRecoveredDraft(failedText: string, currentDraft: string): string {
  if (!failedText) return currentDraft;
  if (!currentDraft) return failedText;
  if (currentDraft === failedText) return currentDraft;
  return `${failedText}\n${currentDraft}`;
}

export interface MentionTriggerMatch {
  startIndex: number;
  endIndex: number;
  query: string;
}

/**
 * Detects an active `@query` mention token directly before the caret position.
 * Only triggers at start of input or after whitespace / CJK punctuation so
 * email addresses (`foo@bar.com`) do not falsely open the picker.
 */
export function detectActiveMention(text: string, caretIndex: number): MentionTriggerMatch | null {
  const safeCaret = Math.max(0, Math.min(caretIndex, text.length));
  const prefix = text.slice(0, safeCaret);
  const atIdx = prefix.lastIndexOf('@');
  if (atIdx < 0) return null;

  if (atIdx > 0) {
    const prevChar = prefix[atIdx - 1];
    // Reject alphanumeric / underscore immediately before '@' (e.g. email).
    if (/[A-Za-z0-9_.-]/.test(prevChar)) {
      return null;
    }
  }

  const query = prefix.slice(atIdx + 1);
  if (query.length > 24 || /[\s@]/.test(query)) {
    return null;
  }

  return {
    startIndex: atIdx,
    endIndex: safeCaret,
    query,
  };
}

export interface MentionCandidate {
  id: string;
  name: string;
  aliases?: string[];
}

export function filterMentionCandidates<T extends MentionCandidate>(
  candidates: T[],
  query: string,
): T[] {
  const q = query.trim().toLowerCase();
  if (!q) return candidates;
  return candidates.filter((c) => {
    if (c.name.toLowerCase().includes(q)) return true;
    if (Array.isArray(c.aliases)) {
      return c.aliases.some((a) => String(a).toLowerCase().includes(q));
    }
    return false;
  });
}

export function applyMentionSelection(
  text: string,
  match: MentionTriggerMatch,
  name: string,
): { nextText: string; nextCaret: number } {
  const before = text.slice(0, match.startIndex);
  const after = text.slice(match.endIndex);
  const inserted = `@${name} `;
  const cleanedAfter = after.startsWith(' ') ? after.slice(1) : after;
  return {
    nextText: `${before}${inserted}${cleanedAfter}`,
    nextCaret: before.length + inserted.length,
  };
}

const WEEKDAY_CN = ['周日', '周一', '周二', '周三', '周四', '周五', '周六'] as const;

export function getLocalDateKey(isoStr: string | null | undefined, timeZone?: string): string | null {
  if (!isoStr) return null;
  const d = new Date(isoStr);
  if (Number.isNaN(d.getTime())) return null;
  try {
    const parts = new Intl.DateTimeFormat('en-CA', {
      timeZone: timeZone || undefined,
      year: 'numeric',
      month: '2-digit',
      day: '2-digit',
    }).formatToParts(d);
    const y = parts.find((p) => p.type === 'year')?.value;
    const m = parts.find((p) => p.type === 'month')?.value;
    const day = parts.find((p) => p.type === 'day')?.value;
    if (y && m && day) return `${y}-${m}-${day}`;
  } catch {
    // fall through to local date
  }
  const y = d.getFullYear();
  const m = String(d.getMonth() + 1).padStart(2, '0');
  const day = String(d.getDate()).padStart(2, '0');
  return `${y}-${m}-${day}`;
}

/**
 * Formats a YYYY-MM-DD local date key into a warm storybook date bookmark label,
 * e.g. `今天 · 12月17日 周四`, `昨天 · 12月16日 周三`, `12月12日 · 周六`,
 * or `2025年12月12日 · 周五` if in a different year.
 */
export function formatStorybookDateBookmark(
  dateKey: string,
  nowDate: Date = new Date(),
  timeZone?: string,
): string {
  const m = /^(\d{4})-(\d{2})-(\d{2})$/.exec(dateKey);
  if (!m) return dateKey;
  const year = Number(m[1]);
  const month = Number(m[2]);
  const day = Number(m[3]);
  // Noon UTC avoids DST/timezone midnight boundary shifts when deriving weekday.
  const utcNoon = new Date(Date.UTC(year, month - 1, day, 12, 0, 0));
  const weekday = WEEKDAY_CN[utcNoon.getUTCDay()];

  const todayKey = getLocalDateKey(nowDate.toISOString(), timeZone);
  const yesterdayDate = new Date(nowDate.getTime() - 24 * 60 * 60 * 1000);
  const yesterdayKey = getLocalDateKey(yesterdayDate.toISOString(), timeZone);
  const nowYear = todayKey ? Number(todayKey.slice(0, 4)) : nowDate.getFullYear();

  const md = `${month}月${day}日`;
  if (todayKey && dateKey === todayKey) {
    return `今天 · ${md} ${weekday}`;
  }
  if (yesterdayKey && dateKey === yesterdayKey) {
    return `昨天 · ${md} ${weekday}`;
  }
  if (year !== nowYear) {
    return `${year}年${md} · ${weekday}`;
  }
  return `${md} · ${weekday}`;
}
